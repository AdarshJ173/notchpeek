//! Camera engine foundation: `.cube` LUT parsing, device enumeration,
//! Linux V4L2 UVC control helpers, and shared wgpu preview types.
//!
//! Owned by M4 (format negotiation, YUV→RGB + bilateral + LUT grade WGSL,
//! GPU upload, supervised ffmpeg recorder). M1 provides the real LUT parser
//! (used by the LUT-file test below and by M4/M5 grading) plus compiled
//! device-enumeration paths for nokhwa (all platforms) and v4l (Linux).

pub mod decode;
pub mod devices;
pub mod formats;
pub mod lut;

pub use decode::{PixelLayout, decode_mjpg, nv12_to_rgb24, yuyv_to_rgb24};
pub use devices::{camera_count, list_cameras, open_v4l_device, preview_texture_format, preview_texture_usage};
pub use formats::{CaptureFormat, MIN_RAW_FPS, MJPG_FOURCC, RAW_FOURCCS, enumerate_device_formats, negotiate};
pub use lut::{max_abs_diff_from_identity, parse_cube_lut, Lut};
