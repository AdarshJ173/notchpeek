//! Streaming ASR runner: Moonshine tiny / Sherpa zipformer via ort.
//!
//! The runner loads only when a model file exists in the model dir, keeps a
//! sliding window of 16 kHz mono audio on its own thread, and emits partial
//! transcripts over a bounded channel. With no model file it reports
//! [`AsrStatus::Unavailable`] cleanly — recording, VAD gating, and the
//! RMS fallback scroll path all keep working.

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

/// One transcript update from the worker thread.
#[derive(Debug, Clone)]
pub struct TranscriptEvent {
    /// Recognized text for the window (partial until `is_final`).
    pub text: String,
    /// Finalized utterance (worker only emits partials today).
    pub is_final: bool,
    /// Mean frame confidence 0.0..=1.0.
    pub confidence: f32,
}

/// Runner health for the UI model drawer.
#[derive(Debug, Clone)]
pub enum AsrStatus {
    /// Session live on the worker thread.
    Ready {
        /// Model file backing the session.
        model_path: PathBuf,
    },
    /// No inference: recording and fallback paths continue regardless.
    Unavailable {
        /// Human-readable cause.
        reason: String,
        /// Model filenames probed (for "where do I put the file" UI).
        searched: Vec<PathBuf>,
    },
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
    /// hermetic seam the tests use).
    pub fn try_load_from(dir: &Path) -> Self {
        match core_state::find_model_in(dir, &ASR_MODEL_CANDIDATES) {
            Some(path) => Self::load_file(&path),
            None => Self::unavailable(
                format!("no ASR model file in {}", dir.display()),
                searched_paths(&ASR_MODEL_CANDIDATES),
            ),
        }
    }

    /// Attempt to build a session from an explicit file (used by
    /// `try_load_from` and the model drawer).
    pub fn load_file(path: &Path) -> Self {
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
                    worker_loop(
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
            status: AsrStatus::Ready { model_path: path.to_path_buf() },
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

/// Worker body: accumulate the sliding window, run inference about once per
/// second of new audio, greedy-decode float logits, emit partials.
#[allow(clippy::too_many_arguments)]
fn worker_loop(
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
                assert_eq!(searched.len(), ASR_MODEL_CANDIDATES.len());
                for candidate in ASR_MODEL_CANDIDATES {
                    assert!(
                        searched.iter().any(|p| p.file_name().is_some_and(|n| n == candidate)),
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
}
