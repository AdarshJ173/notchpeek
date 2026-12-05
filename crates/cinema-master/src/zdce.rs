//! Zero-DCE++ low-light enhancement for P1.
//!
//! Provenance: `Hawkynt/photomanager-models` `zero-dce-pp.onnx` (51 927 B,
//! single-file graph, dynamic H/W; upstream code is
//! Li-Chongyi/Zero-DCE_extension, marked research-only/CC BY-NC 4.0 —
//! runtime download only, never bundled). I/O verified locally with
//! ort 2.0.0-rc.15 (see `tests/models_real.rs`): input `input [1,3,H,W]`
//! RGB 0..1, output `enhanced [1,3,H,W]` — the export already applies the
//! 8 LE-curve iterations, so the output IS the enhanced image (a dark
//! 0.05 frame came back at mean 0.31, range exactly [0,1]).

use std::path::Path;

use crate::providers::build_session;
use crate::registry::ModelRegistry;

/// Mean-luma gate (Rec.709): Zero-DCE++ runs only below this, matching the
/// existing low-light temporal-boost gate in the pipeline.
pub const ZDCE_LUMA_GATE: f32 = 0.35;

/// Long-side cap for the enhancement pass: 320x180 measured 24 ms on this
/// host's CPU; 480p ≈ 55 ms. The result is upsampled back to frame size
/// before the WGSL temporal denoise, which cleans up resampling softness.
pub const ZDCE_MAX_SIDE: u32 = 480;

/// Working resolution: aspect preserved, long side capped, dims even.
pub fn working_res(w: u32, h: u32) -> (u32, u32) {
    let long = w.max(h);
    if long <= ZDCE_MAX_SIDE {
        return (w.max(2) & !1, h.max(2) & !1);
    }
    let k = ZDCE_MAX_SIDE as f32 / long as f32;
    (
        ((w as f32 * k) as u32).max(2) & !1,
        ((h as f32 * k) as u32).max(2) & !1,
    )
}

/// Persistent Zero-DCE++ session, built once per run and dropped after
/// (VRAM-safe sequential execution like every other AI stage).
pub struct Zdce {
    session: ort::session::Session,
}

impl Zdce {
    /// Open the registry's `zero_dce_pp` model. Fails cleanly when the
    /// file is absent or corrupt (caller keeps the WGSL-only path).
    pub fn open() -> Result<Self, String> {
        let path = ModelRegistry::model_path("zero_dce_pp")?;
        let session = build_session(Path::new(&path))?;
        Ok(Self { session })
    }

    /// Enhance one frame (`rgb` is HWC f32 0..1, `w×h`). Returns HWC f32
    /// clamped to 0..1 at full frame size. Shape-gated: any output whose
    /// dims don't match the (capped) input dims is an `Err`, never silent
    /// garbage.
    pub fn enhance(&mut self, rgb: &[f32], w: u32, h: u32) -> Result<Vec<f32>, String> {
        let (tw, th) = working_res(w, h);
        let small = crate::tiling::upscale_lanczos3(rgb, w, h, tw, th);
        let mut chw = vec![0.0f32; (3 * tw * th) as usize];
        for y in 0..th {
            for x in 0..tw {
                for c in 0..3 {
                    chw[(c * th * tw + y * tw + x) as usize] =
                        small[((y * tw + x) * 3 + c) as usize];
                }
            }
        }
        let t = ort::value::Tensor::from_array(([1usize, 3, th as usize, tw as usize], chw))
            .map_err(|e| format!("zdce tensor: {e}"))?;
        let outs = self
            .session
            .run(ort::inputs![t])
            .map_err(|e| format!("zdce run: {e}"))?;
        let (shape, data) = outs["enhanced"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("zdce enhanced: {e}"))?;
        if *shape != ort::value::Shape::from(vec![1i64, 3, th as i64, tw as i64]) {
            return Err(format!("zdce: unexpected output shape {shape:?}"));
        }
        let data: Vec<f32> = data.to_vec();
        drop(outs);
        if data.len() != (3 * tw * th) as usize {
            return Err("zdce: output length mismatch".to_string());
        }
        if !data.iter().all(|v| v.is_finite()) {
            return Err("zdce: non-finite output".to_string());
        }
        // Back to HWC, clamp (the export saturates at [0,1] on real
        // frames; the clamp is belt-and-braces), upsample to frame size.
        let mut hwc = vec![0.0f32; (3 * tw * th) as usize];
        for y in 0..th {
            for x in 0..tw {
                for c in 0..3 {
                    hwc[((y * tw + x) * 3 + c) as usize] =
                        data[(c * th * tw + y * tw + x) as usize].clamp(0.0, 1.0);
                }
            }
        }
        if tw == w && th == h {
            Ok(hwc)
        } else {
            Ok(crate::tiling::upscale_lanczos3(&hwc, tw, th, w, h))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::ModelRegistry;

    #[test]
    fn working_res_caps_and_stays_even() {
        assert_eq!(working_res(1280, 720), (480, 270));
        assert_eq!(working_res(320, 180), (320, 180));
        let (w, h) = working_res(1920, 1080);
        assert_eq!(w % 2, 0);
        assert_eq!(h % 2, 0);
        assert!(w.max(h) <= ZDCE_MAX_SIDE);
    }

    /// Runs the REAL Zero-DCE++ model when `LENSPEAK_ZDCE` points at it;
    /// skips otherwise. Dark frame must brighten strongly; output dims and
    /// range are gated.
    #[test]
    fn zdce_real_brightens_dark_frame() {
        let path = match std::env::var("LENSPEAK_ZDCE") {
            Ok(s) => s,
            Err(_) => return,
        };
        let dest = ModelRegistry::model_path("zero_dce_pp").expect("model path");
        if !dest.exists() {
            std::fs::copy(&path, &dest).expect("install zdce model");
        }
        let mut z = Zdce::open().expect("zdce must open the verified model");
        let (w, h) = (160u32, 120u32);
        let dark = vec![0.05f32; (w * h * 3) as usize];
        let out = z.enhance(&dark, w, h).expect("zdce must run");
        assert_eq!(out.len(), (w * h * 3) as usize);
        assert!(out.iter().all(|v| (0.0..=1.0).contains(v)));
        let mean = out.iter().sum::<f32>() / out.len() as f32;
        assert!(
            mean > 0.15,
            "dark 0.05 frame should brighten well above input (got {mean})"
        );
        // Pure black stays (near-)black: the curve has nothing to scale.
        let black = vec![0.0f32; (w * h * 3) as usize];
        let out_b = z.enhance(&black, w, h).expect("zdce black must run");
        let mean_b = out_b.iter().sum::<f32>() / out_b.len() as f32;
        assert!(mean_b < 0.05, "black frame must stay dark (got {mean_b})");
    }
}
