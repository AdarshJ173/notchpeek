//! Cinema mastering: VRAM-safe sequential pipeline (temporal denoise, bokeh,
//! super-resolution, face recovery, film finish), film-grade audio mastering
//! to −14 LUFS, a verified model registry with resumable downloads, and a
//! naga-validated + headless-GPU-tested WGSL stage set.
//!
//! Every AI stage degrades gracefully when its model is missing (see
//! [`pipeline`]): the crate works fully out of the box with zero models.

pub mod audio;
pub mod df3;
pub mod gpu;
pub mod providers;
pub mod registry;
pub mod wgsl;

pub use audio::{
    MasterOptions, MasteredAudio, SoftKneeCompressor, db_to_linear, denoise_silence_frame,
    highpass_80hz, integrated_lufs_stereo, master_audio, meter_48k_stereo, nn_denoise_channel,
    peaking_eq, rms_dbfs, spectral_gate, synthetic_noisy_speech_secs, true_peak_db,
};
pub use gpu::{headless, mean_luma_rgba8, residual_variance, run_compute_rgba8};
pub use providers::{
    build_session, describe_inputs, describe_outputs, ort_env, preferred_provider_order,
    select_provider,
};
pub use registry::{ModelEntry, ModelRegistry};
pub use wgsl::{
    FILM_FINISH_WGSL, OPTICAL_BOKEH_WGSL, TEMPORAL_DENOISE_WGSL, parse_wgsl, validate_wgsl,
};
