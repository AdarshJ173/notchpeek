//! Streaming voice alignment foundation: text normalization, phonetic keys,
//! similarity scoring, audio capture enumeration, SPSC fan-out, resampling,
//! WAV writing, and the ONNX Runtime handle.
//!
//! Owned by M2 (Silero VAD, Moonshine/zipformer ASR, Smith-Waterman cursor).
//! M1 provides the real building blocks below, all unit-tested, with a tiny
//! compiled use of each dependency (cpal, ringbuf, rubato, ort, hound).

pub mod audio;
pub mod phonetics;

pub use audio::{default_input_name, default_output_name, init_ort_environment, list_input_names, make_resampler, open_ring, ort_api_minor_version, resample_chunk, wav_spec_48k_mono};
pub use phonetics::{levenshtein, normalize_word, similarity, soundex};
