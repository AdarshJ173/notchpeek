//! Voice activity detection: a stateful Silero VAD v5 ONNX runner with a
//! model-optional energy fallback.
//!
//! [`VadEngine::load`] probes `<data_dir>/lenspeak/models` for
//! `silero-vad-v5.onnx` / `silero_vad_v5.onnx`. When a model file exists the
//! engine runs real ONNX inference on 32 ms / 512-sample 16 kHz frames,
//! keeping the recurrent state tensor across calls; otherwise — and when a
//! present file fails to load — it falls back to a calibrated energy gate
//! with the same hysteresis ballistics, and says so via [`VadStatus`].

use std::path::{Path, PathBuf};

use core_state::{SILERO_VAD_CANDIDATES, searched_paths};

use crate::audio::{dbfs_of_rms, rms_of};

/// VAD frame size: 32 ms at 16 kHz (Silero's native quantum).
pub const VAD_FRAME_SAMPLES: usize = 512;
/// Context prepended to every frame: Silero v5's STFT front-end needs the
/// trailing 64 samples of the previous frame ahead of each 512-sample
/// frame (snakers4/silero-vad `examples/onnx_sequence/run.py` builds
/// `frame_blocks` of 64 context + 512 new = 576 samples and reshapes to
/// `(1, 576)`; feeding bare 512-sample frames runs but scores ~0 always).
pub const VAD_CONTEXT_SAMPLES: usize = 64;
/// Model input width at 16 kHz: 64 context + 512 new samples.
pub const VAD_MODEL_INPUT_SAMPLES: usize = VAD_CONTEXT_SAMPLES + VAD_FRAME_SAMPLES;
/// Sample rate the VAD consumes (the front-end's 16 kHz lane).
pub const VAD_SAMPLE_RATE: u32 = 16_000;
/// Silero v5 recurrent state: [2, batch=1, 128].
const SILERO_STATE_DIMS: [usize; 3] = [2, 1, 128];

/// Tunable VAD ballistics.
#[derive(Debug, Clone)]
pub struct VadConfig {
    /// Frame probability that opens the speech gate.
    pub speech_threshold: f32,
    /// Frame probability below which the hangover counter starts.
    pub silence_threshold: f32,
    /// Consecutive sub-threshold frames before leaving speech (~256 ms).
    pub hangover_frames: usize,
    /// Consecutive supra-threshold frames before entering speech.
    pub min_speech_frames: usize,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            speech_threshold: 0.5,
            silence_threshold: 0.35,
            hangover_frames: 8,
            min_speech_frames: 2,
        }
    }
}

/// One gated frame decision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadDecision {
    /// Whether the gate currently counts the frame as speech.
    pub speaking: bool,
    /// Raw frame probability behind the gate (0.0..=1.0).
    pub probability: f32,
}

/// Hysteresis gate shared by the ONNX and energy paths: fast attack
/// (`min_speech_frames` hits to open), slow release (`hangover_frames`
/// misses to close). Immune to single-frame blips in both directions.
#[derive(Debug)]
struct Hysteresis {
    cfg: VadConfig,
    speaking: bool,
    low_streak: usize,
    high_streak: usize,
}

impl Hysteresis {
    fn new(cfg: VadConfig) -> Self {
        Self {
            cfg,
            speaking: false,
            low_streak: 0,
            high_streak: 0,
        }
    }

    fn update(&mut self, probability: f32) -> bool {
        let p = probability.clamp(0.0, 1.0);
        if self.speaking {
            if p < self.cfg.silence_threshold {
                self.low_streak += 1;
                if self.low_streak >= self.cfg.hangover_frames {
                    self.speaking = false;
                    self.low_streak = 0;
                    self.high_streak = 0;
                }
            } else {
                self.low_streak = 0;
            }
        } else if p >= self.cfg.speech_threshold {
            self.high_streak += 1;
            if self.high_streak >= self.cfg.min_speech_frames {
                self.speaking = true;
                self.low_streak = 0;
                self.high_streak = 0;
            }
        } else {
            self.high_streak = 0;
        }
        self.speaking
    }
}

/// Energy-gate VAD: maps frame dBFS to a pseudo-probability and runs the
/// shared hysteresis. Always available — the fallback when no Silero model
/// file is present.
#[derive(Debug)]
pub struct EnergyVad {
    hyst: Hysteresis,
    /// dBFS that maps to probability 1.0 (loud speech).
    pub on_dbfs: f32,
    /// dBFS that maps to probability 0.0 (room tone).
    pub off_dbfs: f32,
}

impl EnergyVad {
    /// -40 dBFS fully open, -50 dBFS fully closed.
    pub fn new(cfg: VadConfig) -> Self {
        Self {
            hyst: Hysteresis::new(cfg),
            on_dbfs: -40.0,
            off_dbfs: -50.0,
        }
    }

    /// Gate one 512-sample 16 kHz frame.
    pub fn process_frame(&mut self, frame: &[f32; VAD_FRAME_SAMPLES]) -> VadDecision {
        let dbfs = dbfs_of_rms(rms_of(frame));
        let probability = ((dbfs - self.off_dbfs) / (self.on_dbfs - self.off_dbfs)).clamp(0.0, 1.0);
        let speaking = self.hyst.update(probability);
        VadDecision { speaking, probability }
    }
}

/// Stateful Silero VAD runner. Owns its ort session plus the recurrent
/// `[2, 1, 128]` state carried between frames, exactly like the reference
/// Silero streaming loop.
pub struct SileroVad {
    session: ort::session::Session,
    audio_input: String,
    state_input: Option<String>,
    sr_input: Option<String>,
    state: Vec<f32>,
    /// Trailing 64 samples of the previous frame, prepended to the next
    /// frame so the model always sees its 576-sample STFT window.
    context: [f32; VAD_CONTEXT_SAMPLES],
    prob_output: String,
    state_output: Option<String>,
    hyst: Hysteresis,
}

impl std::fmt::Debug for SileroVad {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SileroVad")
            .field("audio_input", &self.audio_input)
            .field("state_input", &self.state_input)
            .field("sr_input", &self.sr_input)
            .field("state_len", &self.state.len())
            .field("prob_output", &self.prob_output)
            .field("state_output", &self.state_output)
            .finish_non_exhaustive()
    }
}

impl SileroVad {
    /// Load `model_path` and probe its input/output names. The runner adapts
    /// to Silero v4/v5 naming (`input`/`state`/`sr`, `output`/`stateN`) by
    /// substring match, falling back to positional use when names differ.
    pub fn load(model_path: &Path, cfg: VadConfig) -> Result<Self, String> {
        let (_env, session) = crate::audio::build_ort_session(model_path)?;
        let input_names: Vec<String> =
            session.inputs().iter().map(|o| o.name().to_string()).collect();
        if input_names.is_empty() {
            return Err(format!(
                "silero vad {}: model has no inputs",
                model_path.display()
            ));
        }
        let pick = |needles: &[&str]| -> Option<String> {
            input_names
                .iter()
                .find(|n| {
                    let lower = n.to_lowercase();
                    needles.iter().any(|k| lower.contains(k))
                })
                .cloned()
        };
        let audio_input = pick(&["input", "audio", "wav", "x", "samples"])
            .unwrap_or_else(|| input_names[0].clone());
        let state_input = pick(&["state", "h_", "h0", "hidden"]);
        let sr_input = pick(&["sr", "sample_rate", "sample rate"]);
        let output_names: Vec<String> =
            session.outputs().iter().map(|o| o.name().to_string()).collect();
        if output_names.is_empty() {
            return Err(format!(
                "silero vad {}: model has no outputs",
                model_path.display()
            ));
        }
        let state_output = output_names
            .iter()
            .skip(1)
            .find(|n| {
                let lower = n.to_lowercase();
                lower.contains("state") || lower.contains("h_")
            })
            .cloned();
        Ok(Self {
            session,
            audio_input,
            state_input,
            sr_input,
            state: vec![0.0f32; SILERO_STATE_DIMS.iter().product()],
            context: [0.0f32; VAD_CONTEXT_SAMPLES],
            prob_output: output_names[0].clone(),
            state_output,
            hyst: Hysteresis::new(cfg),
        })
    }

    /// Run one 512-sample frame through the model and gate the result.
    /// Each call feeds the model 64 context samples + the 512 new samples
    /// (576 total), exactly like the reference streaming loop, then rolls
    /// the context forward.
    pub fn process_frame(
        &mut self,
        frame: &[f32; VAD_FRAME_SAMPLES],
    ) -> Result<VadDecision, String> {
        use ort::session::SessionInputValue;
        use ort::value::Tensor;

        let mut model_input = [0.0f32; VAD_MODEL_INPUT_SAMPLES];
        model_input[..VAD_CONTEXT_SAMPLES].copy_from_slice(&self.context);
        model_input[VAD_CONTEXT_SAMPLES..].copy_from_slice(frame);
        self.context
            .copy_from_slice(&frame[VAD_FRAME_SAMPLES - VAD_CONTEXT_SAMPLES..]);
        let audio = Tensor::<f32>::from_array(
            ([1usize, VAD_MODEL_INPUT_SAMPLES], model_input.to_vec()),
        )
        .map_err(|e| format!("vad input tensor: {e}"))?;
        let mut inputs: Vec<(String, SessionInputValue)> =
            vec![(self.audio_input.clone(), audio.into())];
        if let Some(name) = &self.state_input {
            let state = Tensor::<f32>::from_array((
                SILERO_STATE_DIMS,
                self.state.clone(),
            ))
            .map_err(|e| format!("vad state tensor: {e}"))?;
            inputs.push((name.clone(), state.into()));
        }
        if let Some(name) = &self.sr_input {
            // Scalar int64, exactly like the reference (`np.asarray(16000)`).
            let sr = Tensor::<i64>::from_array(((), vec![VAD_SAMPLE_RATE as i64]))
                .map_err(|e| format!("vad sr tensor: {e}"))?;
            inputs.push((name.clone(), sr.into()));
        }
        let outputs = self
            .session
            .run(inputs)
            .map_err(|e| format!("vad inference: {e}"))?;
        let prob_value = outputs
            .get(&self.prob_output)
            .ok_or_else(|| format!("vad model missing output {}", self.prob_output))?;
        let (_, data) = prob_value
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("vad output decode: {e}"))?;
        let probability = data.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
        // Carry the recurrent state forward when the model echoes it.
        // (Edition-2021-safe option chain: no let-chains.)
        let echo_state: Option<&[f32]> = self
            .state_output
            .as_ref()
            .filter(|_| self.state_input.is_some())
            .and_then(|out_name| outputs.get(out_name))
            .and_then(|v| v.try_extract_tensor::<f32>().ok())
            .and_then(|(_, data)| (data.len() == self.state.len()).then_some(data));
        if let Some(next) = echo_state {
            self.state.copy_from_slice(next);
        }
        let speaking = self.hyst.update(probability);
        Ok(VadDecision { speaking, probability })
    }
}

/// Why the engine runs without ONNX.
#[derive(Debug, Clone)]
pub struct VadFallbackReason {
    /// Paths probed for a model file (for "model missing" diagnostics).
    pub searched: Vec<PathBuf>,
    /// Human-readable cause: no file, or the load error.
    pub detail: String,
}

/// VAD engine with model-optional startup.
#[derive(Debug)]
pub enum VadEngine {
    /// Silero ONNX path: real inference + hysteresis (boxed: the session
    /// plus state dwarfs the energy fallback).
    Onnx(Box<SileroVad>),
    /// Energy fallback: RMS/dBFS gate + hysteresis.
    Energy(EnergyVad, VadFallbackReason),
}

/// Engine health for the UI model drawer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VadStatus {
    /// Silero ONNX session live.
    Ready,
    /// Energy fallback with the reason attached.
    Fallback { detail: String },
}

impl VadEngine {
    /// Load from the shared model dir (`<data_dir>/lenspeak/models`).
    pub fn load() -> Self {
        Self::load_with(VadConfig::default())
    }

    /// Load with explicit ballistics.
    pub fn load_with(cfg: VadConfig) -> Self {
        match core_state::model_dir() {
            Some(dir) => Self::load_from_dir(&dir, cfg),
            None => Self::energy_fallback(
                cfg,
                searched_paths(&SILERO_VAD_CANDIDATES),
                "no OS data dir for model storage".to_string(),
            ),
        }
    }

    /// Load probing `dir` instead of the shared model dir (also the
    /// hermetic seam the tests use).
    pub fn load_from_dir(dir: &Path, cfg: VadConfig) -> Self {
        match core_state::find_model_in(dir, &SILERO_VAD_CANDIDATES) {
            Some(path) => Self::load_file(&path, cfg),
            None => Self::energy_fallback(
                cfg,
                searched_paths(&SILERO_VAD_CANDIDATES),
                format!("no Silero VAD model file in {}", dir.display()),
            ),
        }
    }

    fn load_file(path: &Path, cfg: VadConfig) -> Self {
        match SileroVad::load(path, cfg.clone()) {
            Ok(vad) => Self::Onnx(Box::new(vad)),
            Err(e) => Self::energy_fallback(
                cfg,
                searched_paths(&SILERO_VAD_CANDIDATES),
                format!("{} present but unloadable: {e}", path.display()),
            ),
        }
    }

    fn energy_fallback(cfg: VadConfig, searched: Vec<PathBuf>, detail: String) -> Self {
        Self::Energy(EnergyVad::new(cfg), VadFallbackReason { searched, detail })
    }

    /// Current engine health.
    pub fn status(&self) -> VadStatus {
        match self {
            Self::Onnx(_) => VadStatus::Ready,
            Self::Energy(_, reason) => VadStatus::Fallback {
                detail: reason.detail.clone(),
            },
        }
    }

    /// True when real ONNX inference backs the gate.
    pub fn is_onnx(&self) -> bool {
        matches!(self, Self::Onnx(_))
    }

    /// Gate one 512-sample 16 kHz frame through either path.
    pub fn process_frame(
        &mut self,
        frame: &[f32; VAD_FRAME_SAMPLES],
    ) -> Result<VadDecision, String> {
        match self {
            Self::Onnx(vad) => vad.process_frame(frame),
            Self::Energy(vad, _) => Ok(vad.process_frame(frame)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loud_frame() -> [f32; VAD_FRAME_SAMPLES] {
        // 440 Hz sine at amplitude 0.3: RMS ~0.21 -> -13.5 dBFS -> prob 1.0.
        let mut frame = [0.0f32; VAD_FRAME_SAMPLES];
        for (i, s) in frame.iter_mut().enumerate() {
            *s = (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin() * 0.3;
        }
        frame
    }

    fn silence_frame() -> [f32; VAD_FRAME_SAMPLES] {
        [0.0f32; VAD_FRAME_SAMPLES]
    }

    #[test]
    fn energy_vad_probability_tracks_level() {
        let mut vad = EnergyVad::new(VadConfig::default());
        let d = vad.process_frame(&silence_frame());
        assert_eq!(d.probability, 0.0);
        assert!(!d.speaking);
        let loud = loud_frame();
        let d = vad.process_frame(&loud);
        assert_eq!(d.probability, 1.0);
    }

    #[test]
    fn vad_hysteresis_needs_repeated_hits() {
        let mut engine = VadEngine::load_from_dir(
            Path::new("/tmp/lenspeak-test-vad-empty-zzz"),
            VadConfig::default(),
        );
        assert!(!engine.is_onnx());
        // One loud frame is a blip, not speech (min_speech_frames = 2).
        let d = engine.process_frame(&loud_frame()).unwrap();
        assert!(!d.speaking, "single frame must not open the gate");
        let d = engine.process_frame(&loud_frame()).unwrap();
        assert!(d.speaking, "second hit must open the gate");
        // A short pause rides through the hangover (8 frames).
        for _ in 0..7 {
            let d = engine.process_frame(&silence_frame()).unwrap();
            assert!(d.speaking, "hangover must hold speech");
        }
        let d = engine.process_frame(&silence_frame()).unwrap();
        assert!(!d.speaking, "hangover expiry must close the gate");
        assert_eq!(d.probability, 0.0);
    }

    #[test]
    fn missing_model_reports_fallback_cleanly() {
        let dir = std::env::temp_dir().join("lenspeak-test-vad-missing-zzz");
        std::fs::create_dir_all(&dir).unwrap();
        let engine = VadEngine::load_from_dir(&dir, VadConfig::default());
        match engine.status() {
            VadStatus::Fallback { detail } => {
                assert!(detail.contains("no Silero VAD model file"), "{detail}");
            }
            VadStatus::Ready => panic!("no model file exists; must fall back"),
        }
        match engine {
            VadEngine::Energy(_, reason) => {
                assert_eq!(reason.searched.len(), SILERO_VAD_CANDIDATES.len());
                assert!(
                    reason.searched.iter().all(|p| p
                        .file_name()
                        .is_some_and(|n| SILERO_VAD_CANDIDATES
                            .iter()
                            .any(|c| *c == n.to_string_lossy()))),
                    "searched paths must name the candidate files: {:?}",
                    reason.searched
                );
            }
            VadEngine::Onnx(_) => panic!("must be the energy fallback"),
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn unloadable_model_file_falls_back_with_cause() {
        let dir = std::env::temp_dir().join("lenspeak-test-vad-garbage-zzz");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(SILERO_VAD_CANDIDATES[0]), b"not an onnx model").unwrap();
        let engine = VadEngine::load_from_dir(&dir, VadConfig::default());
        assert!(!engine.is_onnx());
        match engine.status() {
            VadStatus::Fallback { detail } => {
                assert!(detail.contains("unloadable"), "{detail}");
                assert!(detail.contains(SILERO_VAD_CANDIDATES[0]), "{detail}");
            }
            VadStatus::Ready => panic!("garbage bytes must not load"),
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn silero_load_error_names_the_file() {
        let dir = std::env::temp_dir().join("lenspeak-test-vad-garbage2-zzz");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("fake.onnx");
        std::fs::write(&path, b"garbage").unwrap();
        let err = match SileroVad::load(&path, VadConfig::default()) {
            Ok(_) => panic!("garbage bytes must not load"),
            Err(e) => e,
        };
        assert!(err.contains("fake.onnx"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn tone_sine_is_speech_noise_is_silence() {
        // End-to-end synthetic check: realistic speech-band tone opens the
        // gate, digital silence never does — the exact contract ScrollDriver
        // relies on.
        let mut engine = VadEngine::load_from_dir(
            Path::new("/tmp/lenspeak-test-vad-empty-zzz"),
            VadConfig::default(),
        );
        for _ in 0..20 {
            assert!(!engine.process_frame(&silence_frame()).unwrap().speaking);
        }
        let mut opened = false;
        for _ in 0..4 {
            if engine.process_frame(&loud_frame()).unwrap().speaking {
                opened = true;
            }
        }
        assert!(opened, "sustained tone must open the gate");
    }

    /// Real Silero v5 ONNX against genuine speech: runs only when
    /// `LENSPEAK_TEST_MODELS_DIR` holds a Silero candidate file plus the
    /// `test_sentence_16k.wav` fixture, else skips cleanly. Proves speech
    /// frames score far above silence/noise and the hysteresis gate opens.
    #[test]
    fn silero_vad_separates_real_speech_from_silence_and_noise() {
        let dir: std::path::PathBuf = match std::env::var("LENSPEAK_TEST_MODELS_DIR") {
            Ok(d) => d.into(),
            Err(_) => {
                eprintln!("SKIP: set LENSPEAK_TEST_MODELS_DIR for the real-model VAD test");
                return;
            }
        };
        let mut engine = VadEngine::load_from_dir(&dir, VadConfig::default());
        if !engine.is_onnx() {
            eprintln!("SKIP: no Silero model file in {}", dir.display());
            return;
        }
        assert_eq!(engine.status(), VadStatus::Ready);
        // Digital silence: 20 frames, none may speak, all low probability.
        let mut silence_max = 0.0f32;
        for _ in 0..20 {
            let d = engine.process_frame(&silence_frame()).unwrap();
            silence_max = silence_max.max(d.probability);
            assert!(!d.speaking, "silence must never open the gate");
        }
        // Low white noise (~-31 dBFS RMS): must stay shut too.
        let mut noise = [0.0f32; VAD_FRAME_SAMPLES];
        let mut x: u32 = 0x12345678;
        for s in noise.iter_mut() {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            *s = ((x >> 8) as f32 / 16_777_216.0 - 0.5) * 0.1;
        }
        let mut noise_max = 0.0f32;
        for _ in 0..10 {
            let d = engine.process_frame(&noise).unwrap();
            noise_max = noise_max.max(d.probability);
            assert!(!d.speaking, "quiet noise must not open the gate");
        }
        // Real espeak-ng speech fixture: the gate must open.
        let path = dir.join("test_sentence_16k.wav");
        if !path.is_file() {
            eprintln!("SKIP: no speech fixture at {}", path.display());
            return;
        }
        let mut reader = hound::WavReader::open(&path).unwrap();
        let pcm: Vec<f32> = reader
            .samples::<i16>()
            .map(|s| s.unwrap() as f32 / 32768.0)
            .collect();
        let mut speech_max = 0.0f32;
        let mut ever_speaking = false;
        let mut frames = 0u32;
        let t0 = std::time::Instant::now();
        for chunk in pcm.as_chunks::<VAD_FRAME_SAMPLES>().0 {
            let mut frame = [0.0f32; VAD_FRAME_SAMPLES];
            frame.copy_from_slice(chunk);
            let d = engine.process_frame(&frame).unwrap();
            speech_max = speech_max.max(d.probability);
            ever_speaking |= d.speaking;
            frames += 1;
        }
        let vad_ms = t0.elapsed().as_secs_f64() * 1000.0 / frames.max(1) as f64;
        eprintln!("vad real-model: silence_max={silence_max:.4} noise_max={noise_max:.4} speech_max={speech_max:.4}");
        eprintln!("vad latency: {vad_ms:.3} ms/frame ({frames} frames)");
        assert!(silence_max < 0.30, "silence_max={silence_max}");
        assert!(noise_max < 0.30, "noise_max={noise_max}");
        assert!(speech_max > 0.50, "speech_max={speech_max}");
        assert!(
            speech_max > silence_max + 0.40,
            "no contrast: speech {speech_max:.3} vs silence {silence_max:.3}"
        );
        assert!(ever_speaking, "real speech must open the hysteresis gate");
    }
}
