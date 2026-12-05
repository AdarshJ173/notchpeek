//! Streaming ASR runner: Moonshine tiny encoder + merged KV-cache decoder
//! via ort (primary), with a single-file CTC fallback (Sherpa zipformer
//! style) when only a bare logits model is present.
//!
//! The runner loads only when model files exist in the model dir, keeps a
//! sliding window of 16 kHz mono audio on its own thread, and emits partial
//! transcripts over a bounded channel. With no model files it reports
//! [`AsrStatus::Unavailable`] cleanly — recording, VAD gating, and the
//! RMS fallback scroll path all keep working.
//!
//! Moonshine path (see `onnx-community/moonshine-tiny-ONNX`): the encoder
//! consumes raw 16 kHz waveform (`input_values` [1, samples]) and the merged
//! decoder runs a greedy autoregressive loop (`input_ids` [1,1] +
//! `encoder_hidden_states` + 24 past key/value tensors +
//! `use_cache_branch`, harvesting 24 `present.*` tensors per step) until
//! EOS or [`MOONSHINE_MAX_NEW_TOKENS`]. Detokenization is decode-only BPE
//! from the repo's `tokenizer.json` (▁ → space, `<0xNN>` byte fallback,
//! specials skipped) — no encode path is needed for transcription.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use core_state::{ASR_MODEL_CANDIDATES, searched_paths};
use parking_lot::Mutex;

use crate::audio::build_ort_session;

/// Sample rate the ASR consumes (the front-end's 16 kHz lane).
pub const ASR_SAMPLE_RATE: u32 = 16_000;
/// Sliding window cap: the last 30 s of audio are visible to inference.
pub const ASR_WINDOW_SECONDS: f32 = 30.0;
/// Inference cadence: run the model about once per second of new audio.
pub const ASR_INFER_EVERY_SAMPLES: usize = 16_000;
/// Minimum window for an inference attempt (0.5 s).
pub const ASR_MIN_WINDOW_SAMPLES: usize = 8_000;
/// Bounded audio chunk channel (chunk = up to 4096 samples).
const AUDIO_CHAN_CAP: usize = 32;
/// Bounded transcript event channel.
const EVENT_CHAN_CAP: usize = 16;

/// Moonshine file stems probed in the model dir (registry names first).
pub const MOONSHINE_ENCODER_CANDIDATES: [&str; 2] =
    ["moonshine_tiny_encoder.onnx", "moonshine-tiny-encoder.onnx"];
pub const MOONSHINE_DECODER_CANDIDATES: [&str; 2] = [
    "moonshine_tiny_decoder_merged.onnx",
    "moonshine-tiny-decoder-merged.onnx",
];
pub const MOONSHINE_TOKENIZER_CANDIDATES: [&str; 2] =
    ["moonshine_tiny_tokenizer.json", "tokenizer.json"];
/// Moonshine generation constants (`config.json`: bos 1, eos 2, vocab 32768).
pub const MOONSHINE_BOS_ID: i64 = 1;
pub const MOONSHINE_EOS_ID: i64 = 2;
pub const MOONSHINE_VOCAB_SIZE: usize = 32_768;
/// Hard stop for one window's greedy loop (far past any 8 s utterance).
pub const MOONSHINE_MAX_NEW_TOKENS: usize = 96;
/// Tail window re-transcribed on every hop (3.5 s keeps one encoder +
/// decoder pass well under the update budget on this CPU while still
/// covering ~8 words, more than the aligner advances per hop).
pub const MOONSHINE_WINDOW_SECONDS: f32 = 3.5;
/// New audio per inference hop (0.5 s): with ~150 ms per pass the pipeline
/// keeps up in real time and the first partial lands ~0.6 s after speech
/// onset.
pub const MOONSHINE_HOP_SAMPLES: usize = 8_000;
/// Trailing quiet run that marks a phrase pause for endpoint flushing.
pub const MOONSHINE_ENDPOINT_SILENCE_SAMPLES: usize = 6_400; // 400 ms
/// Lookback for the pause-drop detector (quiet end vs. speech head).
pub const MOONSHINE_ENDPOINT_CONTEXT_SAMPLES: usize = 12_800; // 800 ms
/// Minimum new audio since the last inference before an endpoint may fire
/// (300 ms: at most one flush per pause, never a refire loop).
pub const MOONSHINE_ENDPOINT_MIN_NEW_SAMPLES: usize = 4_800;
/// Energy drop (dB) from the 400 ms head to the 400 ms tail that counts as
/// a pause onset. Relative, so it works under steady background noise.
pub const MOONSHINE_ENDPOINT_DROP_DB: f32 = 8.0;
/// Partials below this mean token confidence carry no evidence (garbage /
/// noise decodes) and never reach the aligner.
pub const MOONSHINE_STABLE_MIN_CONFIDENCE: f32 = 0.30;
/// How many recent partials form the agreement window.
pub const MOONSHINE_STABLE_HISTORY_PARTIALS: usize = 6;
/// Sightings within the window that confirm a token.
pub const MOONSHINE_STABLE_MIN_SIGHTINGS: usize = 2;
/// Skip inference entirely when the tail is quieter than this (dBFS):
/// saves CPU and keeps silence/garbage tokens out of the aligner.
pub const MOONSHINE_SILENCE_DBFS: f32 = -50.0;
/// Absolute input cap for one encoder run (30 s of 16 kHz mono).
pub const MOONSHINE_MAX_SAMPLES: usize = 480_000;
/// Moonshine decoder depth (6 layers × decoder/encoder k/v = 24 tensors).
const MOONSHINE_LAYERS: usize = 6;
/// Present/past tensor kinds in layer order.
const MOONSHINE_KV_KINDS: [&str; 4] =
    ["decoder.key", "decoder.value", "encoder.key", "encoder.value"];

/// One transcript update from the worker thread.
#[derive(Debug, Clone)]
pub struct TranscriptEvent {
    /// Recognized text for the window (partial until `is_final`).
    pub text: String,
    /// Phrase-final flush: VAD-endpointed after a pause, so no revisions
    /// of this phrase are coming (consumers may flush unconfirmed tails).
    pub is_final: bool,
    /// Mean frame confidence 0.0..=1.0.
    pub confidence: f32,
}

/// Runner health for the UI model drawer.
#[derive(Debug, Clone)]
pub enum AsrStatus {
    /// Session live on the worker thread.
    Ready {
        /// Model file backing the session (encoder for Moonshine).
        model_path: PathBuf,
        /// Which inference path the worker runs.
        backend: AsrBackend,
    },
    /// No inference: recording and fallback paths continue regardless.
    Unavailable {
        /// Human-readable cause.
        reason: String,
        /// Model filenames probed (for "where do I put the file" UI).
        searched: Vec<PathBuf>,
    },
}

/// Which inference path a ready runner uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsrBackend {
    /// Moonshine tiny encoder + merged KV-cache decoder + BPE detokenizer.
    Moonshine,
    /// Single-file logits model with greedy CTC decode + vocab sidecar.
    Ctc,
}

/// The three files a Moonshine load needs, resolved in one directory.
#[derive(Debug, Clone)]
pub struct MoonshineFiles {
    pub encoder: PathBuf,
    pub decoder: PathBuf,
    pub tokenizer: PathBuf,
}

/// Streaming cadence for the Moonshine worker: how much audio each
/// inference sees and how much new audio triggers the next one.
#[derive(Debug, Clone, Copy)]
pub struct MoonshineStreamConfig {
    /// Tail window re-transcribed per inference, in seconds.
    pub tail_seconds: f32,
    /// New audio per inference hop, in samples.
    pub hop_samples: usize,
}

impl Default for MoonshineStreamConfig {
    fn default() -> Self {
        Self {
            tail_seconds: MOONSHINE_WINDOW_SECONDS,
            hop_samples: MOONSHINE_HOP_SAMPLES,
        }
    }
}

/// First candidate triple present in `dir`, or `None` when any leg is
/// missing. Pure filesystem probing — never touches the network.
pub fn find_moonshine_in(dir: &Path) -> Option<MoonshineFiles> {
    let pick = |cands: &[&str]| cands.iter().map(|c| dir.join(c)).find(|p| p.is_file());
    Some(MoonshineFiles {
        encoder: pick(&MOONSHINE_ENCODER_CANDIDATES)?,
        decoder: pick(&MOONSHINE_DECODER_CANDIDATES)?,
        tokenizer: pick(&MOONSHINE_TOKENIZER_CANDIDATES)?,
    })
}

/// Filenames probed for either backend (for "model missing" diagnostics).
fn searched_all() -> Vec<PathBuf> {
    let mut v = searched_paths(&ASR_MODEL_CANDIDATES);
    for cands in [
        MOONSHINE_ENCODER_CANDIDATES.as_slice(),
        MOONSHINE_DECODER_CANDIDATES.as_slice(),
        MOONSHINE_TOKENIZER_CANDIDATES.as_slice(),
    ] {
        for c in cands {
            v.push(core_state::model_dir().map(|d| d.join(c)).unwrap_or_else(|| PathBuf::from(c)));
        }
    }
    v
}

/// Sliding 16 kHz mono window: keeps the newest `cap` samples, drops the
/// oldest first. Pure buffer logic — the worker owns one, the tests own one.
#[derive(Debug)]
pub struct SlidingWindow {
    buf: VecDeque<f32>,
    cap: usize,
}

impl SlidingWindow {
    /// New window holding at most `cap` samples (~`cap`/16000 seconds).
    pub fn new(cap: usize) -> Self {
        Self {
            buf: VecDeque::new(),
            cap: cap.max(1),
        }
    }

    /// Append samples, evicting the oldest past the cap.
    pub fn push(&mut self, samples: &[f32]) {
        self.buf.extend(samples.iter().copied());
        let excess = self.buf.len().saturating_sub(self.cap);
        self.buf.drain(..excess);
    }

    /// Newest `n` samples contiguously (fewer when the window is short).
    pub fn tail(&self, n: usize) -> Vec<f32> {
        let n = n.min(self.buf.len());
        self.buf.range(self.buf.len() - n..).copied().collect()
    }

    /// Samples currently held.
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// True when no samples are held.
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Drop everything (utterance boundary / seek).
    pub fn clear(&mut self) {
        self.buf.clear();
    }
}

/// Greedy CTC decode of float logits: per-frame argmax, collapse repeats,
/// drop blanks. Returns `(text, mean_frame_confidence)` where confidence is
/// the mean softmax top-1 probability. Empty when nothing decodable (all
/// blanks or empty vocab mapping).
pub fn greedy_ctc_decode(
    logits: &[f32],
    frames: usize,
    vocab: usize,
    blank: usize,
    vocab_lines: &[String],
) -> (String, f32) {
    if frames == 0 || vocab == 0 || logits.len() < frames * vocab {
        return (String::new(), 0.0);
    }
    let mut ids = Vec::with_capacity(frames);
    let mut conf_sum = 0.0f32;
    for f in 0..frames {
        let row = &logits[f * vocab..(f + 1) * vocab];
        let mut best = 0usize;
        let mut best_val = row[0];
        for (i, &v) in row.iter().enumerate().skip(1) {
            if v > best_val {
                best_val = v;
                best = i;
            }
        }
        // Softmax top-1 in one pass (max-subtracted for range safety).
        let sum: f32 = row.iter().map(|v| (v - best_val).exp()).sum();
        conf_sum += 1.0 / sum.max(f32::MIN_POSITIVE);
        ids.push(best);
    }
    let mut tokens: Vec<&str> = Vec::new();
    let mut prev: Option<usize> = None;
    for id in ids {
        if id == blank || Some(id) == prev {
            prev = Some(id);
            continue;
        }
        prev = Some(id);
        if let Some(line) = vocab_lines.get(id) {
            tokens.push(line.as_str());
        }
    }
    (tokens.join(" "), conf_sum / frames as f32)
}

/// Look for a vocab/tokens sidecar next to `model_path`: `<stem>.vocab.txt`,
/// `<stem>.tokens.txt`, or a bare `tokens.txt` in the same dir.
pub fn find_vocab_for(model_path: &Path) -> Option<PathBuf> {
    let dir = model_path.parent()?;
    let stem = model_path.file_stem()?.to_string_lossy();
    [format!("{stem}.vocab.txt"), format!("{stem}.tokens.txt")]
        .iter()
        .map(|n| dir.join(n))
        .chain(std::iter::once(dir.join("tokens.txt")))
        .find(|p| p.is_file())
}

/// Streaming ASR runner: own thread, bounded channels, model-optional.
pub struct AsrRunner {
    status: AsrStatus,
    audio_tx: Option<crossbeam_channel::Sender<Vec<f32>>>,
    event_rx: Option<crossbeam_channel::Receiver<TranscriptEvent>>,
    worker: Option<std::thread::JoinHandle<()>>,
    stop: Arc<AtomicBool>,
    dropped_chunks: Arc<AtomicU64>,
    last_error: Arc<Mutex<Option<String>>>,
}

impl AsrRunner {
    /// Load from the shared model dir (`<data_dir>/lenspeak/models`).
    pub fn try_load() -> Self {
        match core_state::model_dir() {
            Some(dir) => Self::try_load_from(&dir),
            None => Self::unavailable(
                "no OS data dir for model storage".to_string(),
                searched_paths(&ASR_MODEL_CANDIDATES),
            ),
        }
    }

    /// Load probing `dir` instead of the shared model dir (also the
    /// hermetic seam the tests use). Prefers the Moonshine triple when all
    /// three files are present, else falls back to a single CTC logits
    /// model, else reports [`AsrStatus::Unavailable`].
    pub fn try_load_from(dir: &Path) -> Self {
        Self::try_load_from_with(dir, MoonshineStreamConfig::default())
    }

    /// Same as [`AsrRunner::try_load_from`] with an explicit streaming
    /// cadence (tuning harness, A/B comparisons).
    pub fn try_load_from_with(dir: &Path, cfg: MoonshineStreamConfig) -> Self {
        if let Some(files) = find_moonshine_in(dir) {
            return Self::load_moonshine_with(&files, cfg);
        }
        match core_state::find_model_in(dir, &ASR_MODEL_CANDIDATES) {
            Some(path) => Self::load_ctc_file(&path),
            None => Self::unavailable(
                format!("no ASR model file in {}", dir.display()),
                searched_all(),
            ),
        }
    }

    /// Attempt to build a session from an explicit file (used by
    /// `try_load_from` and the model drawer). When the file's directory
    /// holds a full Moonshine triple it loads that; otherwise the file
    /// itself is treated as a single CTC logits model.
    pub fn load_file(path: &Path) -> Self {
        if let Some(dir) = path.parent() {
            if let Some(files) = find_moonshine_in(dir) {
                return Self::load_moonshine(&files);
            }
        }
        Self::load_ctc_file(path)
    }

    /// Moonshine path: encoder + merged decoder + tokenizer, own worker.
    pub fn load_moonshine(files: &MoonshineFiles) -> Self {
        Self::load_moonshine_with(files, MoonshineStreamConfig::default())
    }

    /// Moonshine path with an explicit streaming cadence.
    pub fn load_moonshine_with(files: &MoonshineFiles, cfg: MoonshineStreamConfig) -> Self {
        let recognizer = match MoonshineRecognizer::load(
            &files.encoder,
            &files.decoder,
            &files.tokenizer,
        ) {
            Ok(r) => r,
            Err(e) => {
                return Self::unavailable(
                    format!("moonshine load failed: {e}"),
                    searched_all(),
                );
            }
        };
        let (audio_tx, audio_rx) = crossbeam_channel::bounded::<Vec<f32>>(AUDIO_CHAN_CAP);
        let (event_tx, event_rx) = crossbeam_channel::bounded::<TranscriptEvent>(EVENT_CHAN_CAP);
        let stop = Arc::new(AtomicBool::new(false));
        let last_error = Arc::new(Mutex::new(None::<String>));
        let worker = {
            let stop = Arc::clone(&stop);
            let last_error = Arc::clone(&last_error);
            std::thread::Builder::new()
                .name("lenspeak-asr".to_string())
                .spawn(move || {
                    moonshine_worker_loop(&stop, audio_rx, &event_tx, recognizer, cfg, &last_error);
                })
                .ok()
        };
        if worker.is_none() {
            return Self::unavailable(
                format!(
                    "moonshine model found but the ASR thread failed to spawn ({})",
                    files.encoder.display()
                ),
                searched_all(),
            );
        }
        Self {
            status: AsrStatus::Ready {
                model_path: files.encoder.clone(),
                backend: AsrBackend::Moonshine,
            },
            audio_tx: Some(audio_tx),
            event_rx: Some(event_rx),
            worker,
            stop,
            dropped_chunks: Arc::new(AtomicU64::new(0)),
            last_error,
        }
    }

    /// Single-file CTC logits path (Sherpa-zipformer style).
    pub fn load_ctc_file(path: &Path) -> Self {
        let (_env, mut session) = match build_ort_session(path) {
            Ok(pair) => pair,
            Err(e) => {
                return Self::unavailable(
                    format!("{} present but unloadable: {e}", path.display()),
                    searched_paths(&ASR_MODEL_CANDIDATES),
                );
            }
        };
        let input_names: Vec<String> =
            session.inputs().iter().map(|o| o.name().to_string()).collect();
        if input_names.is_empty() {
            return Self::unavailable(
                format!("{} has no inputs", path.display()),
                searched_paths(&ASR_MODEL_CANDIDATES),
            );
        }
        let audio_input = input_names
            .iter()
            .find(|n| {
                let lower = n.to_lowercase();
                ["input", "audio", "wav", "waveform", "x", "samples", "features"]
                    .iter()
                    .any(|k| lower.contains(k))
            })
            .cloned()
            .unwrap_or_else(|| input_names[0].clone());
        let first_output = session
            .outputs()
            .first()
            .map(|o| o.name().to_string())
            .unwrap_or_default();
        let vocab_lines = find_vocab_for(path).map(|vocab_path| {
            std::fs::read_to_string(&vocab_path)
                .unwrap_or_default()
                .lines()
                .map(|l| l.trim().to_string())
                .collect::<Vec<_>>()
        });
        let (audio_tx, audio_rx) = crossbeam_channel::bounded::<Vec<f32>>(AUDIO_CHAN_CAP);
        let (event_tx, event_rx) = crossbeam_channel::bounded::<TranscriptEvent>(EVENT_CHAN_CAP);
        let stop = Arc::new(AtomicBool::new(false));
        let last_error = Arc::new(Mutex::new(None::<String>));
        let worker = {
            let stop = Arc::clone(&stop);
            let last_error = Arc::clone(&last_error);
            let model_path = path.to_path_buf();
            std::thread::Builder::new()
                .name("lenspeak-asr".to_string())
                .spawn(move || {
                    ctc_worker_loop(
                        &stop,
                        audio_rx,
                        &event_tx,
                        &mut session,
                        &audio_input,
                        &first_output,
                        vocab_lines.as_deref(),
                        &last_error,
                        &model_path,
                    );
                })
                .ok()
        };
        if worker.is_none() {
            return Self::unavailable(
                format!("{} found but the ASR thread failed to spawn", path.display()),
                searched_paths(&ASR_MODEL_CANDIDATES),
            );
        }
        Self {
            status: AsrStatus::Ready {
                model_path: path.to_path_buf(),
                backend: AsrBackend::Ctc,
            },
            audio_tx: Some(audio_tx),
            event_rx: Some(event_rx),
            worker,
            stop,
            dropped_chunks: Arc::new(AtomicU64::new(0)),
            last_error,
        }
    }

    fn unavailable(reason: String, searched: Vec<PathBuf>) -> Self {
        Self {
            status: AsrStatus::Unavailable { reason, searched },
            audio_tx: None,
            event_rx: None,
            worker: None,
            stop: Arc::new(AtomicBool::new(false)),
            dropped_chunks: Arc::new(AtomicU64::new(0)),
            last_error: Arc::new(Mutex::new(None)),
        }
    }

    /// Current runner health.
    pub fn status(&self) -> &AsrStatus {
        &self.status
    }

    /// True when a session is live on the worker thread.
    pub fn is_ready(&self) -> bool {
        matches!(self.status, AsrStatus::Ready { .. })
    }

    /// Last worker-side failure, if any (e.g. undecodable model output).
    /// Cleared on read.
    pub fn take_last_error(&self) -> Option<String> {
        self.last_error.lock().take()
    }

    /// Chunks dropped because the bounded audio channel was full.
    pub fn dropped_chunks(&self) -> u64 {
        self.dropped_chunks.load(Ordering::Relaxed)
    }

    /// Offer 16 kHz mono samples to the worker. Returns false (counting a
    /// drop) when unavailable or the bounded channel is full — never blocks.
    pub fn push_audio(&self, samples: &[f32]) -> bool {
        match &self.audio_tx {
            Some(tx) => match tx.try_send(samples.to_vec()) {
                Ok(()) => true,
                Err(_) => {
                    self.dropped_chunks.fetch_add(1, Ordering::Relaxed);
                    false
                }
            },
            None => {
                self.dropped_chunks.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    /// Drain pending transcript events (non-blocking).
    pub fn drain_events(&self) -> Vec<TranscriptEvent> {
        match &self.event_rx {
            Some(rx) => rx.try_iter().collect(),
            None => Vec::new(),
        }
    }

    /// Stop the worker thread (consumes the runner).
    pub fn shutdown(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.worker.take() {
            handle.join().ok();
        }
    }
}

impl Drop for AsrRunner {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// Worker body for the CTC path: accumulate the sliding window, run
/// inference about once per second of new audio, greedy-decode float
/// logits, emit partials.
#[allow(clippy::too_many_arguments)]
fn ctc_worker_loop(
    stop: &AtomicBool,
    audio_rx: crossbeam_channel::Receiver<Vec<f32>>,
    event_tx: &crossbeam_channel::Sender<TranscriptEvent>,
    session: &mut ort::session::Session,
    audio_input: &str,
    first_output: &str,
    vocab_lines: Option<&[String]>,
    last_error: &Mutex<Option<String>>,
    model_path: &Path,
) {
    use ort::value::Tensor;

    let mut window = SlidingWindow::new((ASR_SAMPLE_RATE as f32 * ASR_WINDOW_SECONDS) as usize);
    let mut since_emit = 0usize;
    loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        // Block briefly for the next chunk, then drain any burst.
        match audio_rx.recv_timeout(std::time::Duration::from_millis(100)) {
            Ok(chunk) => {
                since_emit += chunk.len();
                window.push(&chunk);
            }
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
        }
        while let Ok(chunk) = audio_rx.try_recv() {
            since_emit += chunk.len();
            window.push(&chunk);
        }
        if since_emit < ASR_INFER_EVERY_SAMPLES || window.len() < ASR_MIN_WINDOW_SAMPLES {
            continue;
        }
        since_emit = 0;
        let frames = window.tail(window.len());
        let input = match Tensor::<f32>::from_array(([1usize, frames.len()], frames)) {
            Ok(t) => t,
            Err(e) => {
                *last_error.lock() = Some(format!("asr input tensor: {e}"));
                continue;
            }
        };
        let outputs = match session.run(ort::inputs![audio_input.to_string() => input]) {
            Ok(o) => o,
            Err(e) => {
                *last_error.lock() = Some(format!("asr inference: {e}"));
                continue;
            }
        };
        let Some(value) = outputs.get(first_output) else {
            *last_error.lock() =
                Some(format!("asr model {} missing output {first_output}", model_path.display()));
            continue;
        };
        let (shape, data) = match value.try_extract_tensor::<f32>() {
            Ok(t) => t,
            Err(e) => {
                *last_error.lock() = Some(format!("asr output decode: {e}"));
                continue;
            }
        };
        // Expect batch logits [1, frames, vocab]; anything else is reported,
        // not guessed at.
        let dims: Vec<i64> = shape.iter().copied().collect();
        if dims.len() != 3 || dims[0] != 1 {
            *last_error.lock() = Some(format!(
                "asr model {} returned shape {dims:?}; want [1, frames, vocab]",
                model_path.display()
            ));
            continue;
        }
        let (frames_n, vocab_n) = (dims[1].max(0) as usize, dims[2].max(0) as usize);
        let Some(vocab) = vocab_lines else {
            *last_error.lock() = Some(format!(
                "asr model {} has no vocab sidecar; skipping decode",
                model_path.display()
            ));
            continue;
        };
        let (text, confidence) = greedy_ctc_decode(data, frames_n, vocab_n, 0, vocab);
        if text.is_empty() {
            continue;
        }
        let _ = event_tx.try_send(TranscriptEvent {
            text,
            is_final: false,
            confidence,
        });
    }
}

/// Decode-only BPE vocabulary for Moonshine tiny: id → surface piece.
/// Built from the `onnx-community/moonshine-tiny-ONNX` `tokenizer.json`
/// (`model.vocab` plus `added_tokens` overlay, 32768 ids total).
#[derive(Debug, Clone)]
pub struct MoonshineVocab {
    tokens: Vec<String>,
}

impl MoonshineVocab {
    /// Parse `tokenizer.json` into an id-indexed table. Fails loudly on a
    /// missing file, bad JSON, or an empty vocab — never silently empty.
    pub fn load(path: &Path) -> Result<Self, String> {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("tokenizer {}: {e}", path.display()))?;
        Self::parse(&text).map_err(|e| format!("tokenizer {}: {e}", path.display()))
    }

    /// Parse in-memory JSON (the file-IO-free core, unit-tested directly).
    pub fn parse(text: &str) -> Result<Self, String> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("bad json: {e}"))?;
        let mut tokens = vec![String::new(); MOONSHINE_VOCAB_SIZE];
        let mut filled = 0usize;
        if let Some(map) = v.get("model").and_then(|m| m.get("vocab")).and_then(|x| x.as_object()) {
            for (piece, id) in map {
                let id = id.as_u64().ok_or_else(|| format!("non-numeric id for {piece:?}"))? as usize;
                if id < MOONSHINE_VOCAB_SIZE {
                    if tokens[id].is_empty() {
                        filled += 1;
                    }
                    tokens[id] = piece.clone();
                }
            }
        }
        if let Some(added) = v.get("added_tokens").and_then(|a| a.as_array()) {
            for entry in added {
                let (Some(id), Some(content)) = (
                    entry.get("id").and_then(|i| i.as_u64()),
                    entry.get("content").and_then(|c| c.as_str()),
                ) else {
                    continue;
                };
                let id = id as usize;
                if id < MOONSHINE_VOCAB_SIZE {
                    if tokens[id].is_empty() {
                        filled += 1;
                    }
                    tokens[id] = content.to_string();
                }
            }
        }
        if filled == 0 {
            return Err("no vocabulary entries found".to_string());
        }
        // Sanity: the base model must carry the BOS/EOS markers.
        if tokens[MOONSHINE_BOS_ID as usize] != "<s>" || tokens[MOONSHINE_EOS_ID as usize] != "</s>" {
            return Err(format!(
                "unexpected BOS/EOS pieces: {:?} / {:?}",
                tokens[MOONSHINE_BOS_ID as usize], tokens[MOONSHINE_EOS_ID as usize]
            ));
        }
        Ok(Self { tokens })
    }

    /// Number of non-empty entries (32768 for the real tokenizer).
    pub fn len_entries(&self) -> usize {
        self.tokens.iter().filter(|t| !t.is_empty()).count()
    }

    /// Detokenize greedy ids: skip specials (`<s>`, `</s>`, `<<ST_*>>`,
    /// `<unk>`), expand `<0xNN>` byte fallbacks, join, turn `▁` into a
    /// space, trim. Out-of-range ids are skipped, never panicking.
    pub fn decode(&self, ids: &[i64]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if id == MOONSHINE_BOS_ID || id == MOONSHINE_EOS_ID {
                continue;
            }
            if id < 0 || id >= MOONSHINE_VOCAB_SIZE as i64 {
                continue;
            }
            let piece = &self.tokens[id as usize];
            if piece.is_empty() || piece == "<unk>" {
                continue;
            }
            if piece.starts_with("<<") && piece.ends_with(">>") {
                continue; // task/prompt specials (<<ST_0>> …)
            }
            if piece.starts_with("<0x") && piece.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&piece[3..piece.len() - 1], 16) {
                    bytes.push(b);
                    continue;
                }
            }
            bytes.extend_from_slice(piece.as_bytes());
        }
        String::from_utf8_lossy(&bytes).replace('▁', " ").trim().to_string()
    }
}

/// One Moonshine transcription of a window.
#[derive(Debug, Clone)]
pub struct MoonshineTranscript {
    /// Detokenized text (may be empty for silence/garbage windows).
    pub text: String,
    /// Mean top-1 softmax probability over the generated tokens.
    pub confidence: f32,
    /// Encoder wall time (ms), for RTF reporting.
    pub encode_ms: f64,
    /// Decoder-loop wall time (ms), for RTF reporting.
    pub decode_ms: f64,
    /// Generated tokens excluding BOS (EOS included in the count when hit).
    pub tokens: usize,
}

/// Moonshine tiny recognizer: encoder + merged KV-cache decoder sessions
/// plus the decode-only vocab. Owns both sessions; `transcribe` needs
/// `&mut` (ort sessions are single-threaded).
pub struct MoonshineRecognizer {
    encoder: ort::session::Session,
    decoder: ort::session::Session,
    enc_in: String,
    enc_out: String,
    past_in_names: Vec<String>,
    present_out_names: Vec<String>,
    vocab: MoonshineVocab,
    max_new_tokens: usize,
}

impl std::fmt::Debug for MoonshineRecognizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MoonshineRecognizer")
            .field("enc_in", &self.enc_in)
            .field("enc_out", &self.enc_out)
            .field("past_inputs", &self.past_in_names.len())
            .field("present_outputs", &self.present_out_names.len())
            .field("vocab_entries", &self.vocab.len_entries())
            .field("max_new_tokens", &self.max_new_tokens)
            .finish_non_exhaustive()
    }
}

impl MoonshineRecognizer {
    /// Load encoder + merged decoder + tokenizer, verifying every expected
    /// tensor name up front so a mismatched export fails here — not
    /// mid-stream on the worker thread.
    pub fn load(encoder_path: &Path, decoder_path: &Path, tokenizer_path: &Path) -> Result<Self, String> {
        let (_env, encoder) = crate::audio::build_ort_session(encoder_path)?;
        let (_env, decoder) = crate::audio::build_ort_session(decoder_path)?;
        let enc_inputs: Vec<String> =
            encoder.inputs().iter().map(|o| o.name().to_string()).collect();
        if !enc_inputs.iter().any(|n| n == "input_values") {
            return Err(format!(
                "{}: missing encoder input 'input_values' (got {enc_inputs:?})",
                encoder_path.display()
            ));
        }
        let enc_outputs: Vec<String> =
            encoder.outputs().iter().map(|o| o.name().to_string()).collect();
        if !enc_outputs.iter().any(|n| n == "last_hidden_state") {
            return Err(format!(
                "{}: missing encoder output 'last_hidden_state' (got {enc_outputs:?})",
                encoder_path.display()
            ));
        }
        let dec_inputs: Vec<String> =
            decoder.inputs().iter().map(|o| o.name().to_string()).collect();
        for need in ["input_ids", "encoder_hidden_states", "use_cache_branch"] {
            if !dec_inputs.iter().any(|n| n == need) {
                return Err(format!(
                    "{}: missing decoder input {need:?} (got {dec_inputs:?})",
                    decoder_path.display()
                ));
            }
        }
        let dec_outputs: Vec<String> =
            decoder.outputs().iter().map(|o| o.name().to_string()).collect();
        if !dec_outputs.iter().any(|n| n == "logits") {
            return Err(format!(
                "{}: missing decoder output 'logits' (got {dec_outputs:?})",
                decoder_path.display()
            ));
        }
        // 6 layers × decoder/encoder k/v, in fixed order.
        let mut past_in_names = Vec::with_capacity(MOONSHINE_LAYERS * 4);
        let mut present_out_names = Vec::with_capacity(MOONSHINE_LAYERS * 4);
        for layer in 0..MOONSHINE_LAYERS {
            for kind in MOONSHINE_KV_KINDS {
                let past = format!("past_key_values.{layer}.{kind}");
                let present = format!("present.{layer}.{kind}");
                if !dec_inputs.iter().any(|n| n == &past) {
                    return Err(format!(
                        "{}: missing decoder past input {past:?}",
                        decoder_path.display()
                    ));
                }
                if !dec_outputs.iter().any(|n| n == &present) {
                    return Err(format!(
                        "{}: missing decoder present output {present:?}",
                        decoder_path.display()
                    ));
                }
                past_in_names.push(past);
                present_out_names.push(present);
            }
        }
        let vocab = MoonshineVocab::load(tokenizer_path)?;
        Ok(Self {
            encoder,
            decoder,
            enc_in: "input_values".to_string(),
            enc_out: "last_hidden_state".to_string(),
            past_in_names,
            present_out_names,
            vocab,
            max_new_tokens: MOONSHINE_MAX_NEW_TOKENS,
        })
    }

    /// Override the generation cap (tests use a small number).
    pub fn set_max_new_tokens(&mut self, n: usize) {
        self.max_new_tokens = n.max(1);
    }

    /// Transcribe one 16 kHz mono window: encoder run, then a greedy
    /// autoregressive decoder loop with KV cache. Windows shorter than
    /// [`ASR_MIN_WINDOW_SAMPLES`] yield empty text (not an error); longer
    /// than [`MOONSHINE_MAX_SAMPLES`] are tail-truncated.
    pub fn transcribe(&mut self, pcm: &[f32]) -> Result<MoonshineTranscript, String> {
        use ort::session::SessionInputValue;
        use ort::value::Tensor;

        if pcm.len() < ASR_MIN_WINDOW_SAMPLES {
            return Ok(MoonshineTranscript {
                text: String::new(),
                confidence: 0.0,
                encode_ms: 0.0,
                decode_ms: 0.0,
                tokens: 0,
            });
        }
        let pcm = if pcm.len() > MOONSHINE_MAX_SAMPLES {
            &pcm[pcm.len() - MOONSHINE_MAX_SAMPLES..]
        } else {
            pcm
        };

        let t0 = std::time::Instant::now();
        let input =
            Tensor::<f32>::from_array(([1usize, pcm.len()], pcm.to_vec()))
                .map_err(|e| format!("moonshine encoder input: {e}"))?;
        let enc_out = self
            .encoder
            .run(ort::inputs![self.enc_in.clone() => input])
            .map_err(|e| format!("moonshine encoder: {e}"))?;
        let encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (enc_shape, enc_data) = enc_out[self.enc_out.as_str()]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("moonshine encoder output: {e}"))?;
        if enc_shape.len() != 3 || enc_shape[0] != 1 || enc_shape[2] != 288 {
            return Err(format!(
                "moonshine encoder returned shape {enc_shape:?}; want [1, seq, 288]"
            ));
        }
        let enc_seq = enc_shape[1] as usize;
        let enc_vec = enc_data.to_vec();

        let t0 = std::time::Instant::now();
        // First-step dummy pasts (zero-length; the uncached branch ignores
        // them and computes fresh KVs from `encoder_hidden_states`).
        let mut pasts: Vec<(String, Vec<f32>, i64)> = self
            .past_in_names
            .iter()
            .map(|n| (n.clone(), Vec::new(), 0i64))
            .collect();
        // Encoder KVs captured from the first (uncached) step: the cached
        // branch emits empty encoder placeholders, so these pinned copies
        // are fed back on every later step instead.
        let mut pinned_encoder: Option<Vec<(String, Vec<f32>, i64)>> = None;
        let mut ids: Vec<i64> = vec![MOONSHINE_BOS_ID];
        let mut use_cache = false;
        let mut conf_sum = 0.0f32;
        let mut steps = 0usize;
        loop {
            let last = *ids.last().expect("ids never empty");
            let input_ids =
                Tensor::<i64>::from_array(([1usize, 1], vec![last]))
                    .map_err(|e| format!("moonshine input_ids: {e}"))?;
            let enc_hs =
                Tensor::<f32>::from_array(([1usize, enc_seq, 288], enc_vec.clone()))
                    .map_err(|e| format!("moonshine encoder_hidden_states: {e}"))?;
            let branch = Tensor::<bool>::from_array(([1usize], vec![use_cache]))
                .map_err(|e| format!("moonshine use_cache_branch: {e}"))?;
            let mut ort_inputs: Vec<(String, SessionInputValue)> = vec![
                ("input_ids".to_string(), input_ids.into()),
                ("encoder_hidden_states".to_string(), enc_hs.into()),
                ("use_cache_branch".to_string(), branch.into()),
            ];
            for (name, data, seq) in &pasts {
                let tensor = Tensor::<f32>::from_array(
                    ([1usize, 8, *seq as usize, 36], data.clone()),
                )
                .map_err(|e| format!("moonshine past {name}: {e}"))?;
                ort_inputs.push((name.clone(), tensor.into()));
            }
            let outs = self
                .decoder
                .run(ort_inputs)
                .map_err(|e| format!("moonshine decoder: {e}"))?;
            let (log_shape, log_data) = outs["logits"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("moonshine logits: {e}"))?;
            if log_shape.len() != 3 || log_shape[2] != MOONSHINE_VOCAB_SIZE as i64 {
                return Err(format!(
                    "moonshine logits shape {log_shape:?}; want [1, seq, 32768]"
                ));
            }
            let row = &log_data[log_data.len() - MOONSHINE_VOCAB_SIZE..];
            let mut best = 0usize;
            let mut best_val = row[0];
            for (i, &v) in row.iter().enumerate().skip(1) {
                if v > best_val {
                    best_val = v;
                    best = i;
                }
            }
            let denom: f32 = row.iter().map(|v| (v - best_val).exp()).sum();
            conf_sum += 1.0 / denom.max(f32::MIN_POSITIVE);
            ids.push(best as i64);
            steps += 1;
            let mut next_pasts = Vec::with_capacity(self.present_out_names.len());
            for (past_name, present_name) in
                self.past_in_names.iter().zip(self.present_out_names.iter())
            {
                let (pshape, pdata) = outs[present_name.as_str()]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("moonshine {present_name}: {e}"))?;
                if pshape.len() != 4 {
                    return Err(format!(
                        "moonshine {present_name} shape {pshape:?}; want rank 4"
                    ));
                }
                next_pasts.push((past_name.clone(), pdata.to_vec(), pshape[2]));
            }
            pasts = next_pasts;
            if steps == 1 {
                pinned_encoder = Some(
                    pasts
                        .iter()
                        .filter(|(n, _, _)| {
                            n.contains(".encoder.key") || n.contains(".encoder.value")
                        })
                        .cloned()
                        .collect(),
                );
            }
            if let Some(pinned) = &pinned_encoder {
                for (name, data, seq) in pasts.iter_mut() {
                    if name.contains(".encoder.key") || name.contains(".encoder.value") {
                        let src = pinned
                            .iter()
                            .find(|(n, _, _)| n == name)
                            .expect("pinned encoder covers every encoder past");
                        *data = src.1.clone();
                        *seq = src.2;
                    }
                }
            }
            use_cache = true;
            if best as i64 == MOONSHINE_EOS_ID || steps >= self.max_new_tokens {
                break;
            }
        }
        let decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
        // Repetition loops are degenerate decoder states: no evidence.
        if has_repetition_loop(&ids, 8) {
            return Ok(MoonshineTranscript {
                text: String::new(),
                confidence: 0.0,
                encode_ms,
                decode_ms,
                tokens: steps,
            });
        }
        let text = self.vocab.decode(&ids);
        Ok(MoonshineTranscript {
            confidence: if steps == 0 { 0.0 } else { conf_sum / steps as f32 },
            encode_ms,
            decode_ms,
            tokens: steps,
            text,
        })
    }
}

/// True when the tail window is digital-quiet: skip the encoder run.
pub fn tail_is_silence(tail: &[f32]) -> bool {
    crate::audio::dbfs_of_rms(crate::audio::rms_of(tail)) < MOONSHINE_SILENCE_DBFS
}

/// True when greedy ids degenerated into a repetition loop: the same token
/// `limit` times consecutively (X X X ...), or any single non-special id
/// occurring `limit`+ times in the window (BPE splits "Kriva, Kriva, ..."
/// with commas, so no consecutive run forms - the frequency catches it).
/// Real speech never decodes either way (the commonest words stay well
/// under 8 occurrences per window); callers treat it as no evidence.
pub fn has_repetition_loop(ids: &[i64], limit: usize) -> bool {
    if limit == 0 {
        return false;
    }
    use std::collections::HashMap;
    let mut counts: HashMap<i64, usize> = HashMap::new();
    let mut run = 0usize;
    let mut prev = MOONSHINE_BOS_ID.wrapping_add(1);
    for &id in ids {
        if id == prev {
            run += 1;
            if run >= limit {
                return true;
            }
        } else {
            run = 1;
            prev = id;
        }
        if id == MOONSHINE_BOS_ID || id == MOONSHINE_EOS_ID {
            continue;
        }
        let n = counts.entry(id).or_insert(0);
        *n += 1;
        if *n >= limit {
            return true;
        }
    }
    false
}

/// VAD-endpoint test on the newest 800 ms of audio: fires when the last
/// 400 ms went quiet after speech in the 400 ms before it (an energy drop
/// of [`MOONSHINE_ENDPOINT_DROP_DB`] dB or a hard cut to digital silence).
/// Relative, so steady background noise neither triggers nor masks it; long
/// pauses don't refire (head goes quiet too), and speech onsets (a rise,
/// not a drop) never fire. Requires some fresh audio since the last
/// inference so one pause flushes exactly once.
pub fn endpoint_due(recent_800ms: &[f32], since_emit: usize) -> bool {
    if since_emit < MOONSHINE_ENDPOINT_MIN_NEW_SAMPLES {
        return false;
    }
    if recent_800ms.len() < MOONSHINE_ENDPOINT_CONTEXT_SAMPLES {
        return false;
    }
    let split = recent_800ms.len() - MOONSHINE_ENDPOINT_SILENCE_SAMPLES;
    let (head, end) = recent_800ms.split_at(split);
    let head_db = crate::audio::dbfs_of_rms(crate::audio::rms_of(head));
    if !head_db.is_finite() {
        return false; // no speech in the head: mid-pause or all quiet
    }
    let end_db = crate::audio::dbfs_of_rms(crate::audio::rms_of(end));
    if !end_db.is_finite() {
        return true; // hard cut to digital silence after speech
    }
    head_db - end_db >= MOONSHINE_ENDPOINT_DROP_DB
}

/// Worker body for the Moonshine path: sliding tail, one inference per hop
/// of new audio plus VAD-endpoint flushes at phrase pauses,
/// silence-skipped, full-tail partials per hop. The aligner downstream
/// dedupes re-emitted prefixes (repeats/ad-libs hold).
fn moonshine_worker_loop(
    stop: &AtomicBool,
    audio_rx: crossbeam_channel::Receiver<Vec<f32>>,
    event_tx: &crossbeam_channel::Sender<TranscriptEvent>,
    mut recognizer: MoonshineRecognizer,
    cfg: MoonshineStreamConfig,
    last_error: &Mutex<Option<String>>,
) {
    let tail_len = ((ASR_SAMPLE_RATE as f32 * cfg.tail_seconds).max(1.0)) as usize;
    let mut window = SlidingWindow::new(tail_len.max(ASR_MIN_WINDOW_SAMPLES));
    let mut since_emit = 0usize;
    loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        match audio_rx.recv_timeout(std::time::Duration::from_millis(100)) {
            Ok(chunk) => {
                since_emit += chunk.len();
                window.push(&chunk);
            }
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
        }
        while let Ok(chunk) = audio_rx.try_recv() {
            since_emit += chunk.len();
            window.push(&chunk);
        }
        if window.len() < ASR_MIN_WINDOW_SAMPLES {
            continue;
        }
        let hop_due = since_emit >= cfg.hop_samples;
        let recent = window.tail(MOONSHINE_ENDPOINT_CONTEXT_SAMPLES);
        if hop_due || endpoint_due(&recent, since_emit) {
            let is_final = !hop_due;
            since_emit = 0;
            let tail = window.tail(tail_len);
            if tail_is_silence(&tail) {
                continue;
            }
            match recognizer.transcribe(&tail) {
                Ok(t) => {
                    if t.text.is_empty() {
                        continue;
                    }
                    let _ = event_tx.try_send(TranscriptEvent {
                        text: t.text,
                        is_final,
                        confidence: t.confidence,
                    });
                }
                Err(e) => {
                    *last_error.lock() = Some(e);
                }
            }
        }
    }
}

/// Confidence-gated agreement filter between the streaming ASR and the
/// aligner: a token is forwarded once it has been sighted twice in the last
/// six high-confidence partials (order-preserving, deduped against
/// everything already forwarded).
///
/// Rationale: mid-window partials are unstable (mid-word cuts, revision as
/// the window slides), and every script word stays inside the 3.5 s tail
/// for ~7 hops, so a token sighted twice in the last six partials is
/// confirmed by two independent decodes — one hop of latency for a large drop
/// in garbage reaching the cursor. Low-confidence partials are dropped
/// without poisoning the agreement chain.
#[derive(Debug, Default)]
pub struct StableTokenFilter {
    /// Normalized recent high-confidence partials (agreement witnesses,
    /// oldest first, capped at [`MOONSHINE_STABLE_HISTORY_PARTIALS`]).
    /// Only non-empty partials are recorded: silence carries no votes.
    history: VecDeque<Vec<String>>,
    /// Normalized tokens ever forwarded (dedup bookkeeping, in order).
    confirmed: Vec<String>,
}

impl StableTokenFilter {
    /// New filter (no history: the first partial only primes agreement).
    pub fn new() -> Self {
        Self::default()
    }

    /// Fold one partial; returns the newly-stable surface tokens to forward
    /// to the aligner (possibly empty). Comparison is on normalized forms
    /// (matching [`crate::align::Aligner`]); output keeps surface forms.
    /// `is_final` marks a VAD-endpointed phrase-final flush: no revisions
    /// of this phrase are coming, so the unconfirmed tail is flushed too
    /// (still confidence-gated; the aligner holds non-matching tokens).
    pub fn push(
        &mut self,
        tokens: &[String],
        confidence: f32,
        is_final: bool,
    ) -> Vec<String> {
        if confidence < MOONSHINE_STABLE_MIN_CONFIDENCE || tokens.is_empty() {
            return Vec::new();
        }
        let cur: Vec<(String, String)> = tokens
            .iter()
            .map(|t| (t.clone(), crate::phonetics::normalize_word(t)))
            .filter(|(_, n)| !n.is_empty())
            .collect();
        let overlap = Self::overlap(&self.confirmed, &cur);
        // Witness the partial, then forward every new-tail token with
        // enough sightings, in order. Tokens seen fewer times than the bar
        // are skipped but don't block later ones (window edges churn while
        // middles hold); already-forwarded tokens are skipped, never
        // re-emitted. The aligner absorbs the gaps.
        self.history.push_back(cur.iter().map(|(_, n)| n.clone()).collect());
        while self.history.len() > MOONSHINE_STABLE_HISTORY_PARTIALS {
            self.history.pop_front();
        }
        let mut out = Vec::new();
        for (surface, norm) in &cur[overlap..] {
            let seen_enough = self.sightings(norm) >= MOONSHINE_STABLE_MIN_SIGHTINGS;
            // Phrase-final flush: forward the unconfirmed tail too — no
            // revisions are coming, and the aligner holds non-matches.
            if !seen_enough && !is_final {
                continue;
            }
            if !self.confirmed.contains(norm) {
                self.confirmed.push(norm.clone());
                out.push(surface.clone());
            }
        }
        out
    }

    /// Sightings of `token` in distinct agreement-window partials
    /// (including current). Counts partials, not occurrences, so a word
    /// repeated inside one partial never confirms itself.
    fn sightings(&self, token: &str) -> usize {
        self.history.iter().filter(|p| p.iter().any(|t| t == token)).count()
    }

    /// Longest prefix of `cur` that continues `confirmed` (a suffix match).
    fn overlap(confirmed: &[String], cur: &[(String, String)]) -> usize {
        let max_o = cur.len().min(confirmed.len());
        for o in (0..=max_o).rev() {
            if o == 0
                || cur[..o]
                    .iter()
                    .map(|(_, n)| n)
                    .eq(confirmed[confirmed.len() - o..].iter())
            {
                return o;
            }
        }
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sliding_window_keeps_the_newest() {
        let mut w = SlidingWindow::new(10);
        assert!(w.is_empty());
        w.push(&[1.0, 2.0, 3.0]);
        assert_eq!(w.len(), 3);
        w.push(&[4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        // 3 + 9 = 12 samples, cap 10 -> oldest two evicted.
        assert_eq!(w.len(), 10);
        assert_eq!(w.tail(3), vec![10.0, 11.0, 12.0]);
        assert_eq!(w.tail(100).len(), 10);
        w.clear();
        assert!(w.is_empty());
    }

    #[test]
    fn greedy_ctc_decode_collapses_repeats_and_blanks() {
        // 4 frames, vocab {blank, hello, world} (blank id 0).
        let vocab = ["<blank>".to_string(), "hello".to_string(), "world".to_string()];
        let logits = vec![
            0.1, 5.0, 0.2, // hello
            0.1, 4.8, 0.3, // hello again -> collapsed
            6.0, 0.1, 0.1, // blank -> dropped
            0.2, 0.3, 5.5, // world
        ];
        let (text, conf) = greedy_ctc_decode(&logits, 4, 3, 0, &vocab);
        assert_eq!(text, "hello world");
        assert!(conf > 0.9, "confidence={conf}");
        // All blanks -> empty, zero confidence path stays finite.
        let blanks = vec![5.0, 0.1, 0.1, 6.0, 0.0, 0.0];
        let (text, _) = greedy_ctc_decode(&blanks, 2, 3, 0, &vocab);
        assert_eq!(text, "");
        // Short buffer -> clean empty, no panic.
        assert_eq!(greedy_ctc_decode(&[1.0], 4, 3, 0, &vocab).0, "");
    }

    #[test]
    fn missing_model_reports_unavailable_cleanly() {
        let dir = std::env::temp_dir().join("lenspeak-test-asr-missing-zzz");
        std::fs::create_dir_all(&dir).unwrap();
        let runner = AsrRunner::try_load_from(&dir);
        assert!(!runner.is_ready());
        match runner.status() {
            AsrStatus::Unavailable { reason, searched } => {
                assert!(reason.contains("no ASR model file"), "{reason}");
                // Both the CTC singles and the Moonshine triple are probed.
                assert_eq!(
                    searched.len(),
                    ASR_MODEL_CANDIDATES.len()
                        + MOONSHINE_ENCODER_CANDIDATES.len()
                        + MOONSHINE_DECODER_CANDIDATES.len()
                        + MOONSHINE_TOKENIZER_CANDIDATES.len()
                );
                for candidate in ASR_MODEL_CANDIDATES
                    .iter()
                    .chain(MOONSHINE_ENCODER_CANDIDATES.iter())
                    .chain(MOONSHINE_DECODER_CANDIDATES.iter())
                    .chain(MOONSHINE_TOKENIZER_CANDIDATES.iter())
                {
                    assert!(
                        searched.iter().any(|p| p.file_name().is_some_and(|n| n == *candidate)),
                        "searched must include {candidate}: {searched:?}"
                    );
                }
            }
            AsrStatus::Ready { .. } => panic!("no model file exists; must be unavailable"),
        }
        // Unavailable runner sinks audio (counted) and yields no events.
        assert!(!runner.push_audio(&[0.0; 512]));
        assert_eq!(runner.dropped_chunks(), 1);
        assert!(runner.drain_events().is_empty());
        assert!(runner.take_last_error().is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn unloadable_model_reports_unavailable_with_cause() {
        let dir = std::env::temp_dir().join("lenspeak-test-asr-garbage-zzz");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(ASR_MODEL_CANDIDATES[0]), b"not an onnx model").unwrap();
        let runner = AsrRunner::try_load_from(&dir);
        assert!(!runner.is_ready());
        match runner.status() {
            AsrStatus::Unavailable { reason, .. } => {
                assert!(reason.contains("unloadable"), "{reason}");
                assert!(reason.contains(ASR_MODEL_CANDIDATES[0]), "{reason}");
            }
            AsrStatus::Ready { .. } => panic!("garbage bytes must not load"),
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn vocab_sidecar_probe_prefers_model_stem() {
        let dir = std::env::temp_dir().join("lenspeak-test-asr-vocab-zzz");
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("moonshine-tiny.onnx");
        std::fs::write(&model, b"fake").unwrap();
        assert_eq!(find_vocab_for(&model), None);
        let vocab = dir.join("moonshine-tiny.vocab.txt");
        std::fs::write(&vocab, "hello\nworld\n").unwrap();
        assert_eq!(find_vocab_for(&model), Some(vocab));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Minimal synthetic tokenizer exercising the decode rules without the
    /// 3.8 MB real file.
    fn tiny_tokenizer_json() -> String {
        let mut vocab = String::from(
            r#"{"model":{"vocab":{"<s>":1,"</s>":2,"<unk>":0,"<0x20>":3,"▁hello":10,"world":11}},"added_tokens":["#,
        );
        let entries: Vec<String> = [1u32, 2, 0, 32000]
            .iter()
            .map(|id| {
                let content = match id {
                    1 => "<s>",
                    2 => "</s>",
                    0 => "<unk>",
                    _ => "<<ST_0>>",
                };
                format!(r#"{{"id":{id},"content":{content:?}}}"#)
            })
            .collect();
        vocab.push_str(&entries.join(","));
        vocab.push_str("]}");
        vocab
    }

    #[test]
    fn moonshine_vocab_parses_and_decodes() {
        let vocab = MoonshineVocab::parse(&tiny_tokenizer_json()).unwrap();
        // hello + byte-fallback space + world; specials skipped.
        assert_eq!(vocab.decode(&[1, 10, 3, 11, 2]), "hello world");
        assert_eq!(vocab.decode(&[1]), "");
        assert_eq!(vocab.decode(&[32000, 10]), "hello");
        assert_eq!(vocab.decode(&[0, 10]), "hello");
        assert_eq!(vocab.decode(&[99999, 10]), "hello");
        assert_eq!(vocab.decode(&[]), "");
    }

    #[test]
    fn moonshine_vocab_rejects_garbage() {
        assert!(MoonshineVocab::parse("not json").is_err());
        assert!(MoonshineVocab::parse(r#"{"model":{"vocab":{}}}"#).is_err());
        // Right shape, wrong markers: must not silently mis-decode.
        assert!(MoonshineVocab::parse(
            r#"{"model":{"vocab":{"<s>":5,"</s>":6}},"added_tokens":[]}"#
        )
        .is_err());
    }

    #[test]
    fn moonshine_triple_discovery_needs_all_three_legs() {
        let dir = std::env::temp_dir().join("lenspeak-test-asr-triple-zzz");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(find_moonshine_in(&dir).is_none());
        std::fs::write(dir.join(MOONSHINE_ENCODER_CANDIDATES[0]), b"e").unwrap();
        assert!(find_moonshine_in(&dir).is_none());
        std::fs::write(dir.join(MOONSHINE_DECODER_CANDIDATES[0]), b"d").unwrap();
        assert!(find_moonshine_in(&dir).is_none(), "tokenizer still missing");
        std::fs::write(dir.join(MOONSHINE_TOKENIZER_CANDIDATES[0]), b"{}").unwrap();
        let found = find_moonshine_in(&dir).expect("complete triple");
        assert_eq!(found.encoder, dir.join(MOONSHINE_ENCODER_CANDIDATES[0]));
        assert_eq!(found.decoder, dir.join(MOONSHINE_DECODER_CANDIDATES[0]));
        // Garbage triple must not go Ready: load fails with a cause.
        let runner = AsrRunner::try_load_from(&dir);
        assert!(!runner.is_ready());
        match runner.status() {
            AsrStatus::Unavailable { reason, .. } => {
                assert!(reason.contains("moonshine load failed"), "{reason}");
            }
            AsrStatus::Ready { .. } => panic!("garbage triple must not load"),
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn tail_silence_gate_tracks_level() {
        assert!(tail_is_silence(&[0.0; 16000]));
        assert!(tail_is_silence(&vec![0.001; 16000]));
        // Loud 440 Hz tone at 0.3 amplitude: ~-13 dBFS, clearly speech.
        let tone: Vec<f32> = (0..16000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin() * 0.3)
            .collect();
        assert!(!tail_is_silence(&tone));
    }

    fn loud_tone(n: usize) -> Vec<f32> {
        // 0.3-amplitude 440 Hz tone (~-13 dBFS): synthetic "speech band".
        (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin() * 0.3)
            .collect()
    }

    #[test]
    fn endpoint_fires_on_pause_not_on_speech_or_silence() {
        // Continuous speech: no drop, never fires (whatever the cadence).
        let cont = loud_tone(MOONSHINE_ENDPOINT_CONTEXT_SAMPLES);
        assert!(!endpoint_due(&cont, 0), "too soon anyway");
        assert!(!endpoint_due(&cont, 999_999), "no pause in speech");
        // Speech cut to digital silence: fires once cadence allows.
        let mut cut = loud_tone(MOONSHINE_ENDPOINT_SILENCE_SAMPLES);
        cut.extend(vec![0.0; MOONSHINE_ENDPOINT_SILENCE_SAMPLES]);
        assert!(!endpoint_due(&cut, 0), "cadence gate");
        assert!(!endpoint_due(&cut, MOONSHINE_ENDPOINT_MIN_NEW_SAMPLES - 1));
        assert!(endpoint_due(&cut, MOONSHINE_ENDPOINT_MIN_NEW_SAMPLES));
        // Speech fading to room tone (-63 dBFS): relative drop still fires.
        let mut fade = loud_tone(MOONSHINE_ENDPOINT_SILENCE_SAMPLES);
        fade.extend(vec![0.001; MOONSHINE_ENDPOINT_SILENCE_SAMPLES]);
        assert!(endpoint_due(&fade, 99_999));
        // Long pause (quiet head, quieter tail): no refire.
        let mut pause = vec![0.001; MOONSHINE_ENDPOINT_SILENCE_SAMPLES];
        pause.extend(vec![0.0005; MOONSHINE_ENDPOINT_SILENCE_SAMPLES]);
        assert!(!endpoint_due(&pause, 99_999));
        // Speech onset (a rise, not a drop): never an endpoint.
        let mut onset = vec![0.001; MOONSHINE_ENDPOINT_SILENCE_SAMPLES];
        onset.extend(loud_tone(MOONSHINE_ENDPOINT_SILENCE_SAMPLES));
        assert!(!endpoint_due(&onset, 99_999));
        // Short buffers can't endpoint.
        assert!(!endpoint_due(&loud_tone(100), 99_999));
        assert!(!endpoint_due(&[], 99_999));
    }

    fn toks(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn repetition_loops_detected() {
        assert!(!has_repetition_loop(&[], 8));
        assert!(!has_repetition_loop(&[1, 450, 4996, 17354, 2], 8));
        assert!(!has_repetition_loop(&[5; 7], 8));
        assert!(has_repetition_loop(&[5; 8], 8));
        assert!(has_repetition_loop(&[1, 7, 7, 7, 7, 7, 7, 7, 7, 2], 8));
        assert!(!has_repetition_loop(&[1, 7, 7, 7, 7, 7, 7, 7, 7, 2], 9));
        // Word cycle with separators: no consecutive run, but one id
        // dominates the window.
        assert!(has_repetition_loop(&[1, 9, 3, 9, 3, 9, 3, 9, 3, 9, 3, 9, 3, 9, 3, 9, 3, 2], 8));
        assert!(!has_repetition_loop(&[1, 2], 0));
    }

    #[test]
    fn stable_filter_forwards_tokens_seen_twice_in_order() {
        let mut f = StableTokenFilter::new();
        // First partial only primes: nothing is stable yet.
        assert!(f.push(&toks(&["the", "quick"]), 0.9, false).is_empty());
        // Second partial confirms the shared prefix; "brown" waits a hop.
        assert_eq!(f.push(&toks(&["The", "quick", "brown"]), 0.9, false), toks(&["The", "quick"]));
        // Window slides ("The" falls out): still extends, in order.
        assert_eq!(f.push(&toks(&["quick", "brown", "fox"]), 0.9, false), toks(&["brown"]));
        assert_eq!(f.push(&toks(&["brown", "fox", "jumped"]), 0.9, false), toks(&["fox"]));
        // Low confidence: dropped without poisoning the chain.
        assert!(f.push(&toks(&["zzz"]), 0.1, false).is_empty());
        assert_eq!(
            f.push(&toks(&["brown", "fox", "jumped", "over"]), 0.9, false),
            toks(&["jumped"])
        );
        // Garbled revision: only already-confirmed tokens plus genuinely
        // re-evidenced ones ("over") flow; the unseen RED never does.
        assert_eq!(
            f.push(&toks(&["quick", "RED", "fox", "jumped", "over"]), 0.9, false),
            toks(&["over"])
        );
        // Recovery forwards genuinely new twice-sighted tokens (deduped).
        assert_eq!(
            f.push(&toks(&["brown", "fox", "jumped", "over", "the"]), 0.9, false),
            toks(&["over"])
        );
        assert!(f
            .push(&toks(&["the", "quick", "brown", "fox", "jumped", "over", "the", "lazy"]), 0.9, false)
            .is_empty());
        assert_eq!(
            f.push(&toks(&["the", "quick", "brown", "fox", "jumped", "over", "the", "lazy", "dog"]), 0.9, false),
            toks(&["lazy"])
        );
    }

    #[test]
    fn final_flush_forwards_the_unconfirmed_tail() {
        let mut f = StableTokenFilter::new();
        assert!(f.push(&toks(&["the", "quick"]), 0.9, false).is_empty());
        // Phrase-final (VAD-endpointed): no revisions are coming, so the
        // unconfirmed tail flushes instead of starving.
        assert_eq!(
            f.push(&toks(&["the", "quick", "brown", "fox"]), 0.9, true),
            toks(&["the", "quick", "brown", "fox"])
        );
    }

    #[test]
    fn stable_filter_ignores_empty_and_low_confidence() {
        let mut f = StableTokenFilter::new();
        assert!(f.push(&[], 0.95, false).is_empty());
        assert!(f.push(&toks(&["hello"]), 0.0, false).is_empty());
        assert!(f.push(&toks(&["hello"]), MOONSHINE_STABLE_MIN_CONFIDENCE - 0.01, false).is_empty());
        // Chain unpoisoned: agreement still works after the junk.
        assert!(f.push(&toks(&["hello", "world"]), 0.9, false).is_empty());
        assert_eq!(
            f.push(&toks(&["hello", "world", "again"]), 0.9, false),
            toks(&["hello", "world"])
        );
        assert_eq!(
            f.push(&toks(&["hello", "world", "again", "now"]), 0.9, false),
            toks(&["again"])
        );
    }

    /// Real-model tests below run only when `LENSPEAK_TEST_MODELS_DIR`
    /// points at a directory holding the Moonshine triple
    /// (`moonshine_tiny_encoder.onnx`, `moonshine_tiny_decoder_merged.onnx`,
    /// `moonshine_tiny_tokenizer.json`) plus the `test_sentence_16k.wav`
    /// fixture. Otherwise they skip cleanly — CI without models stays
    /// green, and local runs prove the full path.
    fn real_models_dir() -> Option<std::path::PathBuf> {
        let dir: std::path::PathBuf = std::env::var("LENSPEAK_TEST_MODELS_DIR").ok()?.into();
        if find_moonshine_in(&dir).is_some() && dir.join("test_sentence_16k.wav").is_file() {
            Some(dir)
        } else {
            None
        }
    }

    fn read_fixture_wav(dir: &std::path::Path) -> Vec<f32> {
        let path = dir.join("test_sentence_16k.wav");
        let mut reader = hound::WavReader::open(&path).unwrap();
        let spec = reader.spec();
        assert_eq!((spec.sample_rate, spec.channels), (16_000, 1), "{spec:?}");
        reader.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect()
    }

    /// Word error rate of `hyp` against `reference` (both already
    /// lowercase, punctuation-stripped, whitespace-split here).
    fn wer(reference: &str, hyp: &str) -> f32 {
        let r: Vec<&str> = reference.split_whitespace().collect();
        let h: Vec<&str> = hyp.split_whitespace().collect();
        if r.is_empty() {
            return if h.is_empty() { 0.0 } else { 1.0 };
        }
        let (mut prev, mut cur) = (
            (0..=h.len()).map(|x| x as u32).collect::<Vec<_>>(),
            vec![0u32; h.len() + 1],
        );
        for (i, rw) in r.iter().enumerate() {
            cur[0] = i as u32 + 1;
            for (j, hw) in h.iter().enumerate() {
                cur[j + 1] = (prev[j] + u32::from(rw != hw)).min(prev[j + 1] + 1).min(cur[j] + 1);
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        prev[h.len()] as f32 / r.len() as f32
    }

    const KNOWN_SENTENCE: &str =
        "the quick brown fox jumped over the lazy dog near the quiet river bank";

    fn normalize_transcript(text: &str) -> String {
        text.to_lowercase()
            .chars()
            .map(|c| if c.is_alphanumeric() || c == ' ' { c } else { ' ' })
            .collect::<String>()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[test]
    fn moonshine_transcribes_speech_fixture() {
        let Some(dir) = real_models_dir() else {
            eprintln!("SKIP: set LENSPEAK_TEST_MODELS_DIR for the real-model ASR test");
            return;
        };
        let files = find_moonshine_in(&dir).unwrap();
        let mut rec = MoonshineRecognizer::load(&files.encoder, &files.decoder, &files.tokenizer)
            .expect("real triple must load");
        let pcm = read_fixture_wav(&dir);
        assert!(pcm.len() > 16_000, "fixture must hold seconds of audio");
        let t0 = std::time::Instant::now();
        let t = rec.transcribe(&pcm).expect("real transcribe must succeed");
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "moonshine: {:?} (enc {:.0} ms + dec {:.0} ms, {} tokens, conf {:.3})",
            t.text, t.encode_ms, t.decode_ms, t.tokens, t.confidence
        );
        assert!(!t.text.is_empty(), "speech must decode to words");
        assert!(t.confidence > 0.3, "confidence={}", t.confidence);
        let hyp = normalize_transcript(&t.text);
        assert!(
            hyp.contains("quick brown fox"),
            "key phrase missing: {hyp:?}"
        );
        let rate = wer(KNOWN_SENTENCE, &hyp);
        assert!(rate < 0.30, "WER {rate:.3} too high: {hyp:?}");
        // Real-time factor: 5.7 s of audio must transcribe far faster than
        // real time even on this CPU (debug or release).
        let audio_ms = pcm.len() as f64 / 16.0;
        assert!(
            wall_ms < audio_ms,
            "slower than real time: {wall_ms:.0} ms for {audio_ms:.0} ms of audio"
        );
        eprintln!("RTF: {:.3}x", audio_ms / wall_ms);
    }

    #[test]
    fn moonshine_runner_emits_transcript_event() {
        let Some(dir) = real_models_dir() else {
            eprintln!("SKIP: set LENSPEAK_TEST_MODELS_DIR for the runner test");
            return;
        };
        let runner = AsrRunner::try_load_from(&dir);
        match runner.status() {
            AsrStatus::Ready { backend, .. } => assert_eq!(*backend, AsrBackend::Moonshine),
            AsrStatus::Unavailable { reason, .. } => panic!("triple present: {reason}"),
        }
        let pcm = read_fixture_wav(&dir);
        // One pass of speech followed by trailing silence (no looping:
        // wraps create fake boundaries real speech never has), paced at
        // real time so hops and the sliding window see the audio the way a
        // microphone delivers it. Hops fire during the feed, the endpoint
        // flushes at the speech→silence edge. The full consumer chain —
        // stable filter into the hybrid driver — must converge the CONFIRMED
        // cursor onto the sentence end (the product contract; intermediate
        // stable text may carry revision warts the aligner absorbs).
        let mut feed: Vec<f32> = pcm.clone();
        feed.extend(vec![0.0f32; 16_000]); // 1 s trailing silence
        let body = "the quick brown fox jumped over the lazy dog near the quiet river bank\nsecond line about the studio lights";
        let mut driver = crate::scroll::ScrollDriver::new(
            crate::align::Script::from_text(body, 24.0),
            core_state::config::ScrollEngine::VoiceLockedAsr,
            145.0,
        );
        let mut stable = StableTokenFilter::new();
        let frame_dt = std::time::Duration::from_secs_f32(512.0 / 16_000.0);
        let mut max_lead = 0usize;
        for (frames, chunk) in feed.chunks(512).enumerate() {
            if chunk.len() < 512 {
                break;
            }
            let tick = std::time::Instant::now();
            let _ = runner.push_audio(chunk);
            let mut fresh: Vec<String> = Vec::new();
            for ev in runner.drain_events() {
                let toks: Vec<String> =
                    ev.text.split_whitespace().map(|s| s.to_string()).collect();
                let stable_toks = stable.push(&toks, ev.confidence, ev.is_final);
                eprintln!("  raw={:?} final={} stable={stable_toks:?}", ev.text, ev.is_final);
                fresh.extend(stable_toks);
            }
            // Speaking while the fixture plays, silent through the tail.
            let speaking = frames as f32 * 512.0 < pcm.len() as f32;
            driver.update(512.0 / 16_000.0, 0.9, speaking, &fresh);
            let confirmed = driver.confirmed_cursor();
            max_lead = max_lead.max(driver.word_index().saturating_sub(confirmed));
            assert!(
                confirmed <= 15,
                "confirmed cursor must never run past the spoken line, got {confirmed}"
            );
            let spent = tick.elapsed();
            if spent < frame_dt {
                std::thread::sleep(frame_dt - spent);
            }
        }
        // Flush: the worker may still hold a final hop.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while driver.confirmed_cursor() != 14 && std::time::Instant::now() < deadline {
            let mut fresh: Vec<String> = Vec::new();
            for ev in runner.drain_events() {
                let toks: Vec<String> =
                    ev.text.split_whitespace().map(|s| s.to_string()).collect();
                let stable_toks = stable.push(&toks, ev.confidence, ev.is_final);
                fresh.extend(stable_toks);
            }
            driver.update(512.0 / 16_000.0, 0.0, false, &fresh);
            max_lead = max_lead.max(driver.word_index().saturating_sub(driver.confirmed_cursor()));
            std::thread::sleep(frame_dt);
        }
        eprintln!("pipeline: confirmed={} max_lead={max_lead}", driver.confirmed_cursor());
        assert_eq!(driver.confirmed_cursor(), 14, "stable stream must converge the cursor");
        assert!(max_lead <= 8, "predictive lead must stay bounded, got {max_lead}");
        // No worker errors along the way.
        assert!(runner.take_last_error().is_none());
    }
}
