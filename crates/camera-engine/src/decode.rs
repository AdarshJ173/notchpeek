//! Raw frame decoding: MJPG via zune-jpeg (SIMD), YUYV/NV12 via BT.601.
//!
//! The capture thread delivers one of these pixel layouts; everything
//! downstream (preview upload, ffmpeg rawvideo) consumes RGB24. All
//! converters are pure and unit-tested, including a real JPEG round-trip
//! through zune-jpeg.

use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

/// Pixel layout of a captured frame, as negotiated by [`crate::formats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelLayout {
    /// Packed 4:2:2, 2 bytes/pixel (`Y0 U Y1 V` per macropixel).
    Yuyv,
    /// Planar 4:2:0, 1.5 bytes/pixel (Y plane then interleaved UV plane).
    Nv12,
    /// JPEG-compressed; decoded with zune-jpeg.
    Mjpg,
    /// Already-decoded 3 bytes/pixel RGB.
    Rgb,
}

impl PixelLayout {
    /// Bytes a correctly-sized frame buffer must hold.
    pub fn buffer_len(&self, width: u32, height: u32) -> Option<usize> {
        let (w, h) = (usize::try_from(width).ok()?, usize::try_from(height).ok()?);
        match self {
            PixelLayout::Yuyv => w.checked_mul(h)?.checked_mul(2),
            PixelLayout::Nv12 => Some(w.checked_mul(h)?.checked_mul(3)? / 2),
            PixelLayout::Mjpg => None, // compressed: size varies
            PixelLayout::Rgb => w.checked_mul(h)?.checked_mul(3),
        }
    }
}

/// Decode one MJPG frame to RGB24 with zune-jpeg (SIMD path).
///
/// Returns `(rgb, width, height)`. Errors are strings naming the failure.
pub fn decode_mjpg(jpeg: &[u8]) -> Result<(Vec<u8>, u32, u32), String> {
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(std::io::Cursor::new(jpeg), options);
    decoder
        .decode_headers()
        .map_err(|e| format!("mjpg headers: {e:?}"))?;
    let info = decoder
        .info()
        .ok_or_else(|| "mjpg headers decoded but no image info".to_string())?;
    let rgb = decoder.decode().map_err(|e| format!("mjpg decode: {e:?}"))?;
    let (w, h) = (u32::from(info.width), u32::from(info.height));
    if rgb.len() != w as usize * h as usize * 3 {
        return Err(format!(
            "mjpg size mismatch: got {} bytes for {w}x{h} RGB",
            rgb.len()
        ));
    }
    Ok((rgb, w, h))
}

/// Convert packed YUYV (`Y0 U Y1 V` macropixels) to RGB24 (BT.601, full-range).
pub fn yuyv_to_rgb24(yuyv: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let expect = PixelLayout::Yuyv
        .buffer_len(width, height)
        .ok_or_else(|| "bad dimensions".to_string())?;
    if yuyv.len() < expect {
        return Err(format!(
            "yuyv short: got {} bytes, need {expect} for {width}x{height}",
            yuyv.len()
        ));
    }
    if !width.is_multiple_of(2) {
        return Err("yuyv width must be even".to_string());
    }
    let mut rgb = vec![0u8; width as usize * height as usize * 3];
    let (macros, _) = yuyv.as_chunks::<4>();
    let (outs, _) = rgb.as_chunks_mut::<6>();
    for (macro_px, out) in macros.iter().zip(outs.iter_mut()) {
        let (y0, u, y1, v) = (macro_px[0], macro_px[1], macro_px[2], macro_px[3]);
        let (r0, g0, b0) = yuv_to_rgb(y0, u, v);
        let (r1, g1, b1) = yuv_to_rgb(y1, u, v);
        out[0..3].copy_from_slice(&[r0, g0, b0]);
        out[3..6].copy_from_slice(&[r1, g1, b1]);
    }
    Ok(rgb)
}

/// Convert planar NV12 (Y plane + interleaved UV plane) to RGB24.
pub fn nv12_to_rgb24(nv12: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let expect = PixelLayout::Nv12
        .buffer_len(width, height)
        .ok_or_else(|| "bad dimensions".to_string())?;
    if nv12.len() < expect {
        return Err(format!(
            "nv12 short: got {} bytes, need {expect} for {width}x{height}",
            nv12.len()
        ));
    }
    if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err("nv12 dimensions must be even".to_string());
    }
    let (w, h) = (width as usize, height as usize);
    let (y_plane, uv_plane) = nv12.split_at(w * h);
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let yy = y_plane[y * w + x];
            let uv_idx = (y / 2) * w + (x & !1);
            let (u, v) = (uv_plane[uv_idx], uv_plane[uv_idx + 1]);
            let (r, g, b) = yuv_to_rgb(yy, u, v);
            let o = (y * w + x) * 3;
            rgb[o..o + 3].copy_from_slice(&[r, g, b]);
        }
    }
    Ok(rgb)
}

/// BT.601 full-range YUV→RGB for one pixel.
fn yuv_to_rgb(y: u8, u: u8, v: u8) -> (u8, u8, u8) {
    let y = f32::from(y);
    let u = f32::from(u) - 128.0;
    let v = f32::from(v) - 128.0;
    let r = y + 1.402 * v;
    let g = y - 0.344136 * u - 0.714136 * v;
    let b = y + 1.772 * u;
    (
        r.clamp(0.0, 255.0) as u8,
        g.clamp(0.0, 255.0) as u8,
        b.clamp(0.0, 255.0) as u8,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grey_macropixel_stays_grey() {
        // Y=128 neutral grey, U=V=128 (no chroma).
        let yuyv = vec![128u8, 128, 128, 128];
        let rgb = yuyv_to_rgb24(&yuyv, 2, 1).unwrap();
        assert_eq!(rgb.len(), 6);
        for px in rgb.chunks(3) {
            for c in px {
                assert!((i16::from(*c) - 128).abs() <= 2, "px={px:?}");
            }
        }
    }

    #[test]
    fn yuyv_primary_red_is_red() {
        // Full-range BT.601 red: Y≈76, U≈85, V≈255.
        let yuyv = vec![76u8, 85, 76, 255];
        let rgb = yuyv_to_rgb24(&yuyv, 2, 1).unwrap();
        assert!(rgb[0] > 200, "R too low: {:?}", &rgb[0..3]);
        assert!(rgb[1] < 60, "G too high: {:?}", &rgb[0..3]);
        assert!(rgb[2] < 60, "B too high: {:?}", &rgb[0..3]);
    }

    #[test]
    fn yuyv_rejects_short_and_odd() {
        assert!(yuyv_to_rgb24(&[0u8; 3], 2, 1).is_err());
        assert!(yuyv_to_rgb24(&[0u8; 6], 3, 1).is_err());
    }

    #[test]
    fn nv12_grey_and_red() {
        // 2x2: Y plane all 128, UV plane (128,128) -> grey.
        let grey = vec![128u8; 4 + 2];
        let rgb = nv12_to_rgb24(&grey, 2, 2).unwrap();
        assert_eq!(rgb.len(), 12);
        for px in rgb.chunks(3) {
            assert!(px.iter().all(|c| (i16::from(*c) - 128).abs() <= 2));
        }
        // Red: Y=76, U=85, V=255.
        let mut red = vec![76u8; 4];
        red.extend_from_slice(&[85, 255]);
        let rgb = nv12_to_rgb24(&red, 2, 2).unwrap();
        assert!(rgb[0] > 200 && rgb[1] < 60 && rgb[2] < 60);
    }

    #[test]
    fn nv12_rejects_short_and_odd() {
        assert!(nv12_to_rgb24(&[0u8; 5], 2, 2).is_err());
        assert!(nv12_to_rgb24(&[0u8; 9], 3, 2).is_err());
    }

    #[test]
    fn yuyv_and_nv12_agree_on_grey() {
        let yuyv = yuyv_to_rgb24(&[200u8, 128, 200, 128], 2, 1).unwrap();
        let nv12 = nv12_to_rgb24(&[200u8, 200, 200, 200, 128, 128], 2, 2).unwrap();
        for c in 0..3 {
            assert!((i16::from(yuyv[c]) - i16::from(nv12[c])).abs() <= 2);
        }
    }

    #[test]
    fn mjpg_round_trip_through_zune() {
        // Build a tiny JPEG with zune-jpeg's own encoder path? No encoder
        // in this crate — instead decode a real camera-style JPEG produced
        // by ffmpeg (present on this host), proving the SIMD path on real
        // MJPG bytes. Skips gracefully when ffmpeg is missing.
        let dir = std::env::var("LENSPEAK_SCRATCH")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir());
        let path = dir.join("lenspeak_m4_zune_probe.jpg");
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=64x48:rate=1",
                "-frames:v",
                "1",
            ])
            .arg(&path)
            .status();
        let Ok(status) = status else {
            eprintln!("SKIP mjpg_round_trip: no ffmpeg");
            return;
        };
        assert!(status.success(), "ffmpeg jpeg probe failed");
        let bytes = std::fs::read(&path).expect("probe jpeg missing");
        std::fs::remove_file(&path).ok();
        let (rgb, w, h) = decode_mjpg(&bytes).expect("zune-jpeg failed on ffmpeg MJPG");
        assert_eq!((w, h), (64, 48));
        assert_eq!(rgb.len(), 64 * 48 * 3);
        // testsrc is colourful: variance must be well above zero.
        let mean = rgb.iter().map(|v| f32::from(*v)).sum::<f32>() / rgb.len() as f32;
        let var = rgb
            .iter()
            .map(|v| {
                let d = f32::from(*v) - mean;
                d * d
            })
            .sum::<f32>()
            / rgb.len() as f32;
        assert!(var > 100.0, "decoded frame suspiciously flat: var={var}");
    }

    #[test]
    fn mjpg_rejects_garbage() {
        assert!(decode_mjpg(&[0u8; 64]).is_err());
        assert!(decode_mjpg(&[]).is_err());
    }

    #[test]
    fn buffer_len_math() {
        assert_eq!(PixelLayout::Yuyv.buffer_len(640, 480), Some(640 * 480 * 2));
        assert_eq!(
            PixelLayout::Nv12.buffer_len(640, 480),
            Some(640 * 480 * 3 / 2)
        );
        assert_eq!(PixelLayout::Rgb.buffer_len(64, 48), Some(64 * 48 * 3));
        assert_eq!(PixelLayout::Mjpg.buffer_len(64, 48), None);
    }
}
