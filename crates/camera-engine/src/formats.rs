//! Capture format enumeration and negotiation.
//!
//! The policy implements the spec's "highest res, NV12/YUY2/MJPG" rule with
//! one measured refinement: on this hardware YUYV tops out at 5 fps at
//! 1080p while MJPG does 1080p@30, so raw formats are only preferred when
//! they sustain at least [`MIN_RAW_FPS`] fps at the winning resolution.
//! Everything below is pure and unit-tested; the only hardware touchpoint is
//! [`enumerate_device_formats`] (Linux/v4l).

/// Raw (uncompressed) formats the pipeline can ingest without a JPEG decoder.
pub const RAW_FOURCCS: [&str; 2] = ["YUYV", "NV12"];

/// JPEG-compressed capture; decoded with zune-jpeg (SIMD).
pub const MJPG_FOURCC: &str = "MJPG";

/// Raw formats must sustain at least this fps to beat MJPG at the same size.
pub const MIN_RAW_FPS: u32 = 20;

/// One concrete `(fourcc, size, fps)` combination a camera offers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaptureFormat {
    /// FourCC as raw bytes (e.g. `b"YUYV"`, `b"MJPG"`).
    pub fourcc: [u8; 4],
    pub width: u32,
    pub height: u32,
    /// Discrete frame rate, frames per second.
    pub fps: u32,
}

impl CaptureFormat {
    pub fn fourcc_str(&self) -> String {
        String::from_utf8_lossy(&self.fourcc).into_owned()
    }

    pub fn is_raw(&self) -> bool {
        let s = self.fourcc_str();
        RAW_FOURCCS.iter().any(|raw| *raw == s)
    }

    pub fn is_mjpg(&self) -> bool {
        self.fourcc_str() == MJPG_FOURCC
    }

    /// True when this pipeline knows how to ingest the format at all.
    pub fn is_supported(&self) -> bool {
        self.is_raw() || self.is_mjpg()
    }

    pub fn area(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }
}

/// Pick the capture format from a device's enumerated list.
///
/// 1. Drop formats the pipeline cannot ingest.
/// 2. Take the largest resolution area offered.
/// 3. At that area, prefer a raw (NV12/YUYV) mode that sustains
///    [`MIN_RAW_FPS`] fps; otherwise take the highest-fps MJPG mode.
///
/// Returns `None` when nothing ingestible is offered.
pub fn negotiate(formats: &[CaptureFormat]) -> Option<CaptureFormat> {
    let mut supported: Vec<CaptureFormat> =
        formats.iter().copied().filter(CaptureFormat::is_supported).collect();
    if supported.is_empty() {
        return None;
    }
    let max_area = supported.iter().map(CaptureFormat::area).max()?;
    supported.retain(|f| f.area() == max_area);
    // Raw at acceptable fps wins; among raws take the fastest.
    let mut raws: Vec<CaptureFormat> = supported
        .iter()
        .copied()
        .filter(|f| f.is_raw() && f.fps >= MIN_RAW_FPS)
        .collect();
    if !raws.is_empty() {
        raws.sort_by_key(|f| (f.fps, f.fourcc));
        return raws.into_iter().last();
    }
    // Otherwise fastest MJPG at this resolution (ties: deterministic order).
    let mut jpg: Vec<CaptureFormat> =
        supported.iter().copied().filter(CaptureFormat::is_mjpg).collect();
    if jpg.is_empty() {
        // Only slow raw modes exist: still usable, take the fastest.
        supported.sort_by_key(|f| (f.fps, f.fourcc));
        return supported.into_iter().last();
    }
    jpg.sort_by_key(|f| (f.fps, f.fourcc));
    jpg.into_iter().last()
}

/// Enumerate every `(fourcc, size, fps)` tuple a Linux V4L2 device offers.
///
/// Non-Linux builds return a graceful error; the Windows capture path lives
/// behind `cfg(target_os = "windows")` in [`crate::capture`].
#[cfg(target_os = "linux")]
pub fn enumerate_device_formats(index: usize) -> Result<Vec<CaptureFormat>, String> {
    use v4l::video::Capture as _;

    let dev = v4l::Device::new(index).map_err(|e| format!("v4l open {index}: {e}"))?;
    let mut out = Vec::new();
    let descriptions = dev
        .enum_formats()
        .map_err(|e| format!("v4l enum_formats {index}: {e}"))?;
    for desc in descriptions {
        let sizes = match dev.enum_framesizes(desc.fourcc) {
            Ok(s) => s,
            Err(_) => continue, // device refused this fourcc: skip, don't fail
        };
        for size in sizes {
            let (w, h) = match size.size {
                v4l::framesize::FrameSizeEnum::Discrete(d) => (d.width, d.height),
                // Stepwise ranges: probe the max (negotiation wants the
                // largest resolvable size).
                v4l::framesize::FrameSizeEnum::Stepwise(s) => (s.max_width, s.max_height),
            };
            let intervals = dev.enum_frameintervals(desc.fourcc, w, h).unwrap_or_default();
            if intervals.is_empty() {
                continue;
            }
            for interval in intervals {
                let fps = match interval.interval {
                    v4l::frameinterval::FrameIntervalEnum::Discrete(f) => {
                        fps_of_fraction(f.numerator, f.denominator)
                    }
                    v4l::frameinterval::FrameIntervalEnum::Stepwise(s) => {
                        fps_of_fraction(s.min.numerator, s.min.denominator).max(1)
                    }
                };
                if fps == 0 {
                    continue;
                }
                out.push(CaptureFormat {
                    fourcc: desc.fourcc.repr,
                    width: w,
                    height: h,
                    fps,
                });
            }
        }
    }
    Ok(out)
}

/// Convert a V4L2 frame-interval fraction to whole fps (rounds to nearest).
fn fps_of_fraction(numerator: u32, denominator: u32) -> u32 {
    if numerator == 0 {
        return 0;
    }
    ((u64::from(denominator) + u64::from(numerator) / 2) / u64::from(numerator)) as u32
}

#[cfg(not(target_os = "linux"))]
pub fn enumerate_device_formats(index: usize) -> Result<Vec<CaptureFormat>, String> {
    let _ = index;
    Err("format enumeration via v4l is Linux-only; Windows uses nokhwa".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fmt(fourcc: &str, w: u32, h: u32, fps: u32) -> CaptureFormat {
        let mut f = [0u8; 4];
        f.copy_from_slice(&fourcc.as_bytes()[..4]);
        CaptureFormat {
            fourcc: f,
            width: w,
            height: h,
            fps,
        }
    }

    /// Mirrors the real ASUS FHD webcam (`v4l2-ctl --list-formats-ext`):
    /// MJPG 1080p@30, YUYV 1080p@5.
    fn asus_like() -> Vec<CaptureFormat> {
        vec![
            fmt("MJPG", 1920, 1080, 30),
            fmt("MJPG", 1280, 720, 30),
            fmt("MJPG", 640, 480, 30),
            fmt("YUYV", 1920, 1080, 5),
            fmt("YUYV", 1280, 720, 10),
            fmt("YUYV", 640, 480, 30),
        ]
    }

    #[test]
    fn prefers_mjpg_1080p30_over_slow_yuyv() {
        let got = negotiate(&asus_like()).expect("must pick something");
        assert_eq!(got.fourcc_str(), "MJPG");
        assert_eq!((got.width, got.height, got.fps), (1920, 1080, 30));
    }

    #[test]
    fn prefers_fast_raw_when_available() {
        let formats = vec![
            fmt("MJPG", 1920, 1080, 30),
            fmt("YUYV", 1920, 1080, 30),
            fmt("NV12", 1920, 1080, 25),
        ];
        let got = negotiate(&formats).expect("must pick something");
        // Both raws are fast; NV12 sorts after YUYV and both are max fps...
        // fastest wins: YUYV@30.
        assert_eq!(got.fourcc_str(), "YUYV");
        assert_eq!(got.fps, 30);
    }

    #[test]
    fn falls_back_to_slow_raw_when_no_mjpg() {
        let formats = vec![fmt("YUYV", 640, 480, 10)];
        let got = negotiate(&formats).expect("slow raw still usable");
        assert_eq!(got.fourcc_str(), "YUYV");
    }

    #[test]
    fn rejects_unknown_fourccs() {
        let formats = vec![fmt("H264", 1920, 1080, 30)];
        assert!(negotiate(&formats).is_none());
        assert!(negotiate(&[]).is_none());
    }

    #[test]
    fn highest_area_wins_regardless_of_fps() {
        let formats = vec![fmt("MJPG", 640, 480, 60), fmt("MJPG", 1920, 1080, 15)];
        let got = negotiate(&formats).expect("must pick something");
        assert_eq!((got.width, got.height), (1920, 1080));
    }

    #[test]
    fn fps_fraction_math() {
        assert_eq!(fps_of_fraction(1, 30), 30);
        assert_eq!(fps_of_fraction(1, 5), 5);
        assert_eq!(fps_of_fraction(0, 30), 0);
    }

    /// Live probe of the real ASUS webcam. Skips gracefully without hardware.
    #[test]
    fn live_enumeration_lists_mjpg_modes() {
        let formats = match enumerate_device_formats(0) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("SKIP live_enumeration_lists_mjpg_modes: {e}");
                return;
            }
        };
        assert!(!formats.is_empty(), "device 0 offered no formats");
        assert!(
            formats.iter().any(CaptureFormat::is_mjpg),
            "expected at least one MJPG mode, got: {formats:?}"
        );
        let negotiated = negotiate(&formats).expect("negotiation failed on real hardware");
        eprintln!(
            "negotiated: {} {}x{}@{}",
            negotiated.fourcc_str(),
            negotiated.width,
            negotiated.height,
            negotiated.fps
        );
        // This host's ASUS cam must land on MJPG 1080p@30.
        assert_eq!(negotiated.fourcc_str(), "MJPG");
        assert_eq!((negotiated.width, negotiated.height), (1920, 1080));
    }
}
