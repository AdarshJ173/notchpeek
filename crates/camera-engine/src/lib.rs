//! Camera engine foundation: `.cube` LUT parsing, device enumeration,
//! Linux V4L2 UVC control helpers, and shared wgpu preview types.
//!
//! Owned by M4 (format negotiation, YUV→RGB + bilateral + LUT grade WGSL,
//! GPU upload, supervised ffmpeg recorder). M1 provides the real LUT parser
//! (used by the LUT-file test below and by M4/M5 grading) plus compiled
//! device-enumeration paths for nokhwa (all platforms) and v4l (Linux).

pub mod capture;
pub mod controls;
pub mod decode;
pub mod devices;
pub mod formats;
pub mod lut;
pub mod preview;
pub mod recorder;

/// Serializes hardware-mutating tests: UVC controls are device-global, so a
/// control test flipping exposure mid-stream would corrupt a concurrent
/// capture test (observed as all-black transition frames). Read-only
/// enumeration stays lock-free.
#[cfg(test)]
pub(crate) static HW_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

pub use controls::{
    CID_AUTO_WHITE_BALANCE, CID_EXPOSURE_ABSOLUTE, CID_EXPOSURE_AUTO,
    CID_EXPOSURE_DYNAMIC_FRAMERATE, CID_GAIN, CID_SHARPNESS,
    CID_WHITE_BALANCE_TEMPERATURE, ControlCaps, EXPOSURE_AUTO, EXPOSURE_MANUAL,
    ExposureClamp, UvcSettings, apply_spec_defaults, apply_uvc_settings,
    clamp_manual_exposure, disable_dynamic_framerate, query_control_caps,
};
pub use capture::{
    CameraHandle, CameraStats, CaptureConfig, FALLBACK_FPS_THRESHOLD, FALLBACK_WARMUP_FRAMES,
    FRAME_CHANNEL_DEPTH, VideoFrame, pick_720p_fallback, start_capture,
};
pub use decode::{PixelLayout, decode_mjpg, nv12_to_rgb24, yuyv_to_rgb24};
pub use devices::{camera_count, list_cameras, open_v4l_device, preview_texture_format, preview_texture_usage};
pub use formats::{CaptureFormat, MIN_RAW_FPS, MJPG_FOURCC, RAW_FOURCCS, enumerate_device_formats, negotiate};
pub use lut::{Lut, f32_to_f16_bits, max_abs_diff_from_identity, parse_cube_lut, upload_lut_3d};
pub use preview::{
    GradeParams, InputLayout, PREVIEW_GRADE_WGSL, PreviewRenderer, validate_preview_shader,
};
pub use recorder::{
    AUDIO_QUEUE_DEPTH, AudioParams, CfrDecision, CfrScheduler, EncoderChoice, EncoderKind,
    FINALIZE_TIMEOUT, PUSH_TIMEOUT, RecordingStats, RunningRecorder, VIDEO_QUEUE_DEPTH,
    build_ffmpeg_args, ffmpeg_path, probe_encoders, render_devices, select_encoder, start_recording,
    test_encode,
};
