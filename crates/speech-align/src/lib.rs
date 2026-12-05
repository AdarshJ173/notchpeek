//! Streaming voice alignment foundation: text normalization, phonetic keys,
//! similarity scoring, audio capture enumeration, SPSC fan-out, resampling,
//! WAV writing, and the ONNX Runtime handle.
//!
//! Owned by M2 (Silero VAD, Moonshine/zipformer ASR, Smith-Waterman cursor).
//! M1 provides the real building blocks below, all unit-tested, with a tiny
//! compiled use of each dependency (cpal, ringbuf, rubato, ort, hound).

pub mod align;
pub mod asr;
pub mod audio;
pub mod phonetics;
pub mod scroll;
pub mod vad;

pub use align::{
    ADVANCE_CONFIDENCE, MAX_HYPOTHESIS_TOKENS, SNAPBACK_CONFIDENCE, WINDOW_AHEAD,
    WINDOW_BACK, AlignDecision, AlignKind, Aligner, Script, ScriptWord,
};
pub use asr::{
    ASR_INFER_EVERY_SAMPLES, ASR_MIN_WINDOW_SAMPLES, ASR_SAMPLE_RATE, ASR_WINDOW_SECONDS,
    AsrRunner, AsrStatus, SlidingWindow, TranscriptEvent, find_vocab_for,
    greedy_ctc_decode,
};
pub use audio::{
    AudioCapture, CaptureConfig, FrontEnd, LiveLevels, VoiceEnvelope, dbfs_of_rms,
    default_input_name, default_output_name, energy_of_dbfs, init_ort_environment,
    list_input_names, make_resampler, open_ring, ort_api_minor_version, resample_chunk,
    rms_of, run_dispatch, start_capture, wav_spec_48k_mono,
};
pub use phonetics::{double_metaphone, double_metaphone_primary, levenshtein, normalize_word, similarity, soundex, token_score, token_score_normalized, token_score_with_keys};
pub use scroll::{ScrollCommand, ScrollDriver};
pub use vad::{
    EnergyVad, SileroVad, VAD_FRAME_SAMPLES, VAD_SAMPLE_RATE, VadConfig, VadDecision,
    VadEngine, VadFallbackReason, VadStatus,
};
