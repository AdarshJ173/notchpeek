//! Cinema mastering foundation: model registry + download pipeline, audio
//! mastering primitives (biquad HPF, EBU R128 meter, nnnoiseless denoiser),
//! and naga-validated WGSL staging.
//!
//! Owned by M5 (temporal denoise, RVM/DCreativeDepth bokeh, SPAN/Real-ESRGAN,
//! face restore, film finish, DeepFilterNet3, final mux). M1 provides the
//! registry shape with safe defaults (no URL is trusted until M5 verifies
//! it), real audio primitives, and a WGSL validation test harness.

pub mod audio;
pub mod registry;
pub mod wgsl;

pub use audio::{denoise_silence_frame, highpass_80hz, meter_48k_stereo, rms_dbfs};
pub use registry::{ModelEntry, ModelRegistry};
pub use wgsl::validate_wgsl;
