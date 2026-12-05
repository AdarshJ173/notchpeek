//! Robust Video Matting (MobileNetV3 fp32) person matte for P2 bokeh.
//!
//! Provenance: the official `PeterL1n/RobustVideoMatting` v1.0.0 release
//! asset `rvm_mobilenetv3_fp32.onnx` (opset 12, 14 975 696 B, GPL-3.0 —
//! runtime download only, never bundled). I/O was verified locally with
//! ort 2.0.0-rc.15 (see `tests/models_real.rs`):
//! inputs `src [1,3,H,W] f32`, `r1i..r4i` recurrent states, scalar
//! `downsample_ratio [1] f32`; outputs `fgr [1,3,H,W]`, `pha [1,1,H,W]`
//! (clamped 0..1 by the model), `r1o..r4o` with channels 16/20/40/64.
//!
//! Recurrent geometry (read off `model/decoder.py` + confirmed by probing
//! ORT shape errors): states live at the *downsampled* scale
//! `Hd=ceil(H*d)`, `Wd=ceil(W*d)` with `AvgPool(ceil_mode=True)` halvings:
//! `r1 [1,16,Hd/2,Wd/2]`, `r2 [1,20,Hd/4,Wd/4]`, `r3 [1,40,Hd/8,Wd/8]`,
//! `r4 [1,64,Hd/16,Wd/16]` (all ceiled). Outputs feed back verbatim as the
//! next frame's inputs. A pure-black frame yields an all-zero `pha`
//! (null-gate verified); a real CC0 portrait yields a centered subject
//! matte (center mean 0.89 vs border 0.49 after warm-up).

use std::path::Path;

use crate::providers::build_session;
use crate::registry::ModelRegistry;

/// Downsample ratio used for the matte pass (matches the upstream default
/// for near-720p inputs; the matte is upsampled back to frame size).
pub const RVM_DOWNSAMPLE: f32 = 0.25;

/// Long-side cap for the RVM working resolution: bounds the CPU cost to
/// ~15–20 ms/frame (measured 320x480 → 17 ms on this host) while the
/// upsampled matte stays smooth enough for a bokeh mask.
pub const RVM_MAX_SIDE: u32 = 480;

/// Recurrent state shapes `[B,C,H,W]` for an `H×W` input at downsample `d`,
/// in `r1..r4` order. All spatial dims are ceiled to match the model's
/// `ceil_mode` pooling.
pub fn rec_shapes(in_h: u32, in_w: u32, d: f32) -> [[usize; 4]; 4] {
    let hd = (in_h as f32 * d).ceil() as usize;
    let wd = (in_w as f32 * d).ceil() as usize;
    let half = |v: usize| v.div_ceil(2);
    let q = |v: usize| v.div_ceil(4);
    let o = |v: usize| v.div_ceil(8);
    let s = |v: usize| v.div_ceil(16);
    [
        [1, 16, half(hd), half(wd)],
        [1, 20, q(hd), q(wd)],
        [1, 40, o(hd), o(wd)],
        [1, 64, s(hd), s(wd)],
    ]
}

/// Working resolution for an input frame: whole-frame aspect preserved,
/// long side capped at [`RVM_MAX_SIDE`], both dims even (the model
/// downsamples internally; odd dims risk off-by-one rec mismatches).
pub fn working_res(w: u32, h: u32) -> (u32, u32) {
    let long = w.max(h);
    if long <= RVM_MAX_SIDE {
        return (w & !1, h & !1);
    }
    let k = RVM_MAX_SIDE as f32 / long as f32;
    (
        ((w as f32 * k) as u32).max(2) & !1,
        ((h as f32 * k) as u32).max(2) & !1,
    )
}

/// Persistent RVM session + recurrent state across frames of one stream.
/// Built once per run (not per frame); dropped after the run (VRAM-safe).
pub struct RvmMatte {
    session: ort::session::Session,
    rec: Vec<(Vec<i64>, Vec<f32>)>,
    rw: u32,
    rh: u32,
}

impl RvmMatte {
    /// Open the registry's `rvm_mobilenetv3` model. Fails cleanly when the
    /// file is absent or corrupt (caller degrades to depth-only bokeh).
    pub fn open() -> Result<Self, String> {
        let path = ModelRegistry::model_path("rvm_mobilenetv3")?;
        let session = build_session(Path::new(&path))?;
        Ok(Self {
            session,
            rec: Vec::new(),
            rw: 0,
            rh: 0,
        })
    }

    /// Person alpha in 0..1 at the *frame's* `w×h` (`rgb` is HWC f32 0..1).
    /// Runs at the capped working resolution and upsamples the matte.
    /// The recurrent state carries across calls; a resolution change
    /// re-initializes it to zeros.
    pub fn alpha(&mut self, rgb: &[f32], w: u32, h: u32) -> Result<Vec<f32>, String> {
        let (tw, th) = working_res(w, h);
        if tw == 0 || th == 0 {
            return Err("rvm: degenerate frame size".to_string());
        }
        if self.rec.is_empty() || self.rw != tw || self.rh != th {
            // (Re-)initialize: zeros at the working resolution.
            self.rw = tw;
            self.rh = th;
            self.rec = rec_shapes(th, tw, RVM_DOWNSAMPLE)
                .iter()
                .map(|sh| {
                    let n: usize = sh.iter().product();
                    (
                        sh.iter().map(|v| *v as i64).collect(),
                        vec![0.0f32; n],
                    )
                })
                .collect();
        }
        let chw = chw0(rgb, w, h, tw, th);
        self.run_chw(th, tw, chw, w, h)
    }

    fn run_chw(
        &mut self,
        th: u32,
        tw: u32,
        chw: Vec<f32>,
        w: u32,
        h: u32,
    ) -> Result<Vec<f32>, String> {
        let src = ort::value::Tensor::from_array(([1usize, 3, th as usize, tw as usize], chw))
            .map_err(|e| format!("rvm src tensor: {e}"))?;
        let mk = |sh: &[i64], dd: &[f32]| {
            ort::value::Tensor::from_array((
                [sh[0] as usize, sh[1] as usize, sh[2] as usize, sh[3] as usize],
                dd.to_vec(),
            ))
        };
        let r0 = mk(&self.rec[0].0, &self.rec[0].1).map_err(|e| format!("rvm r1i: {e}"))?;
        let r1 = mk(&self.rec[1].0, &self.rec[1].1).map_err(|e| format!("rvm r2i: {e}"))?;
        let r2 = mk(&self.rec[2].0, &self.rec[2].1).map_err(|e| format!("rvm r3i: {e}"))?;
        let r3 = mk(&self.rec[3].0, &self.rec[3].1).map_err(|e| format!("rvm r4i: {e}"))?;
        let dr = ort::value::Tensor::from_array(([1usize], vec![RVM_DOWNSAMPLE]))
            .map_err(|e| format!("rvm d tensor: {e}"))?;
        let outs = self
            .session
            .run(ort::inputs![
                "src" => src,
                "r1i" => r0,
                "r2i" => r1,
                "r3i" => r2,
                "r4i" => r3,
                "downsample_ratio" => dr,
            ])
            .map_err(|e| format!("rvm run: {e}"))?;
        // Shape-gate every output before trusting it.
        let (pha_shape, pha) = outs["pha"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("rvm pha: {e}"))?;
        if *pha_shape != ort::value::Shape::from(vec![1i64, 1, th as i64, tw as i64]) {
            return Err(format!("rvm: unexpected pha shape {pha_shape:?}"));
        }
        let flat: Vec<f32> = pha.to_vec();
        if flat.len() != (tw * th) as usize {
            return Err(format!("rvm: pha len {} != {tw}x{th}", flat.len()));
        }
        for (i, name) in ["r1o", "r2o", "r3o", "r4o"].iter().enumerate() {
            let (sh, dd) = outs[*name]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("rvm {name}: {e}"))?;
            let want = ort::value::Shape::from(self.rec[i].0.clone());
            if *sh != want {
                return Err(format!("rvm: {name} shape {sh:?} != rec {want:?}"));
            }
            self.rec[i] = (sh.to_vec(), dd.to_vec());
        }
        drop(outs);
        // Upsample the matte to frame size (soft edges are fine for bokeh).
        let gray3: Vec<f32> = flat.iter().flat_map(|v| [*v, *v, *v]).collect();
        let big = crate::tiling::upscale_lanczos3(&gray3, tw, th, w, h);
        Ok(big.as_chunks::<3>().0.iter().map(|px| px[0].clamp(0.0, 1.0)).collect())
    }
}

/// Build a CHW 0..1 tensor input from an HWC frame resized to `tw×th`.
fn chw0(rgb: &[f32], w: u32, h: u32, tw: u32, th: u32) -> Vec<f32> {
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
    chw
}

/// Combine a depth map (`depth`, far = bright 0..255) with an RVM person
/// alpha (`alpha`, person = 1): the subject is pulled to the `focus` plane
/// so bokeh keeps people sharp even when depth is uncertain. Pure function,
/// unit-tested.
pub fn combine_depth_with_alpha(depth: &[u8], alpha: &[f32], focus: f32) -> Vec<u8> {
    assert_eq!(depth.len(), alpha.len());
    let f = focus.clamp(0.0, 1.0) * 255.0;
    depth
        .iter()
        .zip(alpha.iter())
        .map(|(d, a)| {
            let a = a.clamp(0.0, 1.0);
            ((f32::from(*d) * (1.0 - a) + f * a).round().clamp(0.0, 255.0)) as u8
        })
        .collect()
}

/// Depth map from RVM alpha alone (no depth model): background far (255),
/// subject at the `focus` plane.
pub fn depth_from_alpha(alpha: &[f32], focus: f32) -> Vec<u8> {
    let f = (focus.clamp(0.0, 1.0) * 255.0) as u8;
    alpha
        .iter()
        .map(|a| {
            if *a >= 0.5 {
                f
            } else {
                255
            }
        })
        .collect()
}

/// Expand a grayscale depth map (`w*h` bytes) to RGBA8 (`w*h*4`): depth
/// replicated into RGB, opaque alpha. The bokeh shader binds RGBA8
/// storage textures, so every P2 path must go through this before
/// `PreparedPass::run` (passing the grayscale buffer panics on the byte
/// length assert).
pub fn depth_to_rgba(depth: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; depth.len() * 4];
    for (dst, src) in out.as_chunks_mut::<4>().0.iter_mut().zip(depth.iter()) {
        dst[0] = *src;
        dst[1] = *src;
        dst[2] = *src;
        dst[3] = 255;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rec_shapes_match_probed_export() {
        // 320x480 input at d=0.25: Hd=120, Wd=80.
        assert_eq!(
            rec_shapes(480, 320, 0.25),
            [
                [1, 16, 60, 40],
                [1, 20, 30, 20],
                [1, 40, 15, 10],
                [1, 64, 8, 5],
            ]
        );
        // 720p at d=0.25: Hd=180, Wd=320.
        assert_eq!(
            rec_shapes(720, 1280, 0.25),
            [
                [1, 16, 90, 160],
                [1, 20, 45, 80],
                [1, 40, 23, 40],
                [1, 64, 12, 20],
            ]
        );
    }

    #[test]
    fn working_res_caps_long_side_and_stays_even() {
        assert_eq!(working_res(1280, 720), (480, 270));
        assert_eq!(working_res(500, 750), (320, 480));
        assert_eq!(working_res(320, 240), (320, 240));
        let (w, h) = working_res(1920, 1080);
        assert_eq!(w % 2, 0);
        assert_eq!(h % 2, 0);
        assert!(w.max(h) <= RVM_MAX_SIDE);
    }

    #[test]
    fn combine_pulls_subject_to_focus() {
        // Far background (255) + full alpha -> focus plane.
        let out = combine_depth_with_alpha(&[255, 255], &[1.0, 0.0], 0.35);
        assert_eq!(out[0], (0.35f32 * 255.0).round() as u8);
        assert_eq!(out[1], 255);
        // Half alpha blends halfway.
        let out = combine_depth_with_alpha(&[200], &[0.5], 0.0);
        assert_eq!(out[0], 100);
    }

    #[test]
    fn depth_from_alpha_thresholds_at_half() {
        let out = depth_from_alpha(&[0.0, 0.49, 0.5, 1.0], 0.35);
        assert_eq!(out, vec![255, 255, (0.35f32 * 255.0).round() as u8, (0.35f32 * 255.0).round() as u8]);
    }

    #[test]
    fn depth_to_rgba_matches_shader_input_contract() {
        // The bokeh pass binds RGBA8 storage textures: w*h*4 bytes, depth
        // in RGB, opaque. (Regression: the RVM alpha-only path once passed
        // the w*h grayscale buffer and panicked in PreparedPass::run.)
        let rgba = depth_to_rgba(&[0, 128, 255]);
        assert_eq!(rgba.len(), 12);
        assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);
        assert_eq!(&rgba[4..8], &[128, 128, 128, 255]);
        assert_eq!(&rgba[8..12], &[255, 255, 255, 255]);
    }

    /// Runs the REAL RVM model when `LENSPEAK_RVM` points at it; skips
    /// otherwise. Feeds the same frame 5x (recurrence warm-up) and asserts
    /// the matte contract: pha shape, 0..1 range, black-frame null gate.
    #[test]
    fn rvm_real_matte_when_model_present() {
        let path = match std::env::var("LENSPEAK_RVM") {
            Ok(s) => s,
            Err(_) => return,
        };
        let dest = ModelRegistry::model_path("rvm_mobilenetv3").expect("model path");
        if !dest.exists() {
            std::fs::copy(&path, &dest).expect("install rvm model");
        }
        let mut m = RvmMatte::open().expect("rvm must open the verified model");
        // Flat mid-gray frame: pha must be finite, in range, and stable.
        let (w, h) = (320u32, 240u32);
        let rgb = vec![0.4f32; (w * h * 3) as usize];
        let mut last = vec![];
        for _ in 0..5 {
            last = m.alpha(&rgb, w, h).expect("rvm must run");
        }
        assert_eq!(last.len(), (w * h) as usize);
        assert!(last.iter().all(|v| (0.0..=1.0).contains(v)));
        // Pure black: null gate (model outputs all-zero pha).
        let black = vec![0.0f32; (w * h * 3) as usize];
        let mut m2 = RvmMatte::open().expect("reopen");
        let mut a = vec![];
        for _ in 0..3 {
            a = m2.alpha(&black, w, h).expect("rvm black must run");
        }
        let mean = a.iter().sum::<f32>() / a.len() as f32;
        assert!(mean < 0.05, "black-frame pha mean {mean}");
    }
}
