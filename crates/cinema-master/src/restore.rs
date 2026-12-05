//! Face restoration (CodeFormer / GFPGAN) for P4.
//!
//! Provenance (both verified locally with ort 2.0.0-rc.15, RGB [-1,1]
//! convention proven by channel-order preservation on a real CC0 portrait
//! — see `tests/models_real.rs`):
//! * CodeFormer — `bluefoxcreation/Codeformer-ONNX` (`codeformer.onnx`,
//!   376 821 950 B). Inputs: `x [B,3,512,512]` RGB in [-1,1] (the aligned
//!   face crop), `w` scalar f64 fidelity weight (spec default 0.8: higher
//!   means closer to the input). Outputs: `y [B,3,512,512]` RGB ≈
//!   [-1.2,1.6] (clamped to [-1,1] here), `logits`, `style_feat`
//!   (both ignored — no classifier guidance is used).
//! * GFPGAN v1.4 — `HowToSD/GFPGAN-ONNX` (`GFPGANv1.4.onnx`, 340 357 025 B,
//!   Apache-2.0). Single input `input [B,3,512,512]` RGB in [-1,1],
//!   single output `output [1,3,512,512]` RGB ≈ [-1.2,1.2] (clamped).
//!
//! The crop contract: P4 aligns the EMA box to a 512x512 RGB crop,
//! restores it, resizes back onto a full-frame buffer, and blends through
//! the existing elliptical feathered mask with the hard ≤0.35 clamp
//! ([`crate::face::apply_face_blend`]). The restorer runs only on a fresh
//! track, on large box motion, or every [`RESTORE_EVERY_N`] frames; other
//! frames reuse the cached restoration (a 1–2.3 s CPU run per frame would
//! otherwise make the stage unusable).

use std::path::Path;

use crate::face::FaceBox;
use crate::providers::build_session;
use crate::registry::ModelRegistry;

/// Aligned crop size both restorers demand.
pub const FACE_SIZE: u32 = 512;

/// CodeFormer fidelity weight (spec §P4): 0.8 keeps identity close to the
/// input while still cleaning artifacts.
pub const CODEFORMER_W: f64 = 0.8;

/// Re-run the restorer at most this often for a stable track (plus on
/// track start and on large motion). Bounds the amortized CPU cost.
pub const RESTORE_EVERY_N: u32 = 30;

/// Re-run when the EMA box drifts below this IoU vs the restored box.
pub const RESTORE_IOU_MIN: f32 = 0.85;

/// Which restorer P4 uses (decided per run from model readiness).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestorerKind {
    CodeFormer,
    Gfpgan,
}

/// Pure preference logic (unit-testable without touching disk):
/// CodeFormer first (fidelity weight control), then GFPGAN.
pub fn pick_restorer_from(codeformer_ready: bool, gfpgan_ready: bool) -> Option<RestorerKind> {
    if codeformer_ready {
        Some(RestorerKind::CodeFormer)
    } else if gfpgan_ready {
        Some(RestorerKind::Gfpgan)
    } else {
        None
    }
}

/// Registry-backed form of [`pick_restorer_from`].
pub fn pick_restorer(registry: &ModelRegistry) -> Option<RestorerKind> {
    pick_restorer_from(
        registry.is_ready("codeformer"),
        registry.is_ready("gfpgan_v14"),
    )
}

fn model_name(kind: RestorerKind) -> &'static str {
    match kind {
        RestorerKind::CodeFormer => "codeformer",
        RestorerKind::Gfpgan => "gfpgan_v14",
    }
}

/// Persistent restorer session for one run.
pub struct FaceRestorer {
    session: ort::session::Session,
    kind: RestorerKind,
}

impl FaceRestorer {
    pub fn open(kind: RestorerKind) -> Result<Self, String> {
        let path = ModelRegistry::model_path(model_name(kind))?;
        let session = build_session(Path::new(&path))?;
        Ok(Self { session, kind })
    }

    pub fn kind(&self) -> RestorerKind {
        self.kind
    }

    /// Restore one aligned 512x512 RGB crop (`rgb01`, HWC f32 0..1).
    /// Returns HWC f32 0..1. Shape- and finite-gated; any anomaly is an
    /// `Err` so the caller falls back to the detail-enhance standby.
    pub fn restore(&mut self, rgb01: &[f32]) -> Result<Vec<f32>, String> {
        check_crop(rgb01)?;
        let mut chw = vec![0.0f32; (3 * FACE_SIZE * FACE_SIZE) as usize];
        for y in 0..FACE_SIZE {
            for x in 0..FACE_SIZE {
                for c in 0..3 {
                    chw[(c * FACE_SIZE * FACE_SIZE + y * FACE_SIZE + x) as usize] =
                        (rgb01[((y * FACE_SIZE + x) * 3 + c) as usize] * 2.0 - 1.0).clamp(-1.0, 1.0);
                }
            }
        }
        let x = ort::value::Tensor::from_array((
            [1usize, 3, FACE_SIZE as usize, FACE_SIZE as usize],
            chw,
        ))
        .map_err(|e| format!("restorer tensor: {e}"))?;
        let (shape, data): (ort::value::Shape, Vec<f32>) = match self.kind {
            RestorerKind::CodeFormer => {
                let scalar: [usize; 0] = [];
                let w = ort::value::Tensor::from_array((scalar, vec![CODEFORMER_W]))
                    .map_err(|e| format!("codeformer w: {e}"))?;
                let outs = self
                    .session
                    .run(ort::inputs!["x" => x, "w" => w])
                    .map_err(|e| format!("codeformer run: {e}"))?;
                let (shape, data) = outs["y"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("codeformer y: {e}"))?;
                (shape.clone(), data.to_vec())
            }
            RestorerKind::Gfpgan => {
                let outs = self
                    .session
                    .run(ort::inputs![x])
                    .map_err(|e| format!("gfpgan run: {e}"))?;
                let (shape, data) = outs["output"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("gfpgan output: {e}"))?;
                (shape.clone(), data.to_vec())
            }
        };
        if shape
            != ort::value::Shape::from(vec![
                1i64,
                3,
                FACE_SIZE as i64,
                FACE_SIZE as i64,
            ])
        {
            return Err(format!("restorer: unexpected output shape {shape:?}"));
        }
        if !data.iter().all(|v| v.is_finite()) {
            return Err("restorer: non-finite output".to_string());
        }
        // Denormalize [-1,1] -> [0,1] (clamp: the exports overshoot ±1
        // slightly on real faces, measured [-1.18,1.55]).
        let mut hwc = vec![0.0f32; (FACE_SIZE * FACE_SIZE * 3) as usize];
        for y in 0..FACE_SIZE {
            for x in 0..FACE_SIZE {
                for c in 0..3 {
                    hwc[((y * FACE_SIZE + x) * 3 + c) as usize] =
                        ((data[(c * FACE_SIZE * FACE_SIZE + y * FACE_SIZE + x) as usize]
                            .clamp(-1.0, 1.0)
                            + 1.0)
                            / 2.0)
                            .clamp(0.0, 1.0);
                }
            }
        }
        Ok(hwc)
    }
}

/// Size gate for restorer inputs (pure, unit-tested): exactly one
/// 512x512 RGB f32 triplet buffer.
pub fn check_crop(rgb01: &[f32]) -> Result<(), String> {
    if rgb01.len() != (FACE_SIZE * FACE_SIZE * 3) as usize {
        return Err(format!("restorer: want 512x512x3, got {}", rgb01.len()));
    }
    Ok(())
}

/// Square crop rectangle (side `size` at `(x, y)`) covering `face`,
/// expanded 1.4x and clamped inside the `w×h` frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CropRect {
    pub x: u32,
    pub y: u32,
    pub size: u32,
}

pub fn face_crop_rect(w: u32, h: u32, face: FaceBox) -> CropRect {
    let side = ((face.w * w as f32).max(face.h * h as f32) * 1.4).max(64.0);
    let side = side.min(w.min(h) as f32) as u32;
    let cx = (face.cx * w as f32) as i64;
    let cy = (face.cy * h as f32) as i64;
    let mut x = cx - side as i64 / 2;
    let mut y = cy - side as i64 / 2;
    x = x.clamp(0, (w - side.min(w)) as i64);
    y = y.clamp(0, (h - side.min(h)) as i64);
    CropRect {
        x: x as u32,
        y: y as u32,
        size: side.min(w).min(h).max(1),
    }
}

/// Crop + resize an HWC 0..1 frame to the aligned 512x512 restorer input.
pub fn crop_512(rgb01: &[f32], w: u32, h: u32, rect: CropRect) -> Vec<f32> {
    assert!((rect.x + rect.size) <= w && (rect.y + rect.size) <= h, "crop rect out of frame");
    let mut tile = vec![0.0f32; (rect.size * rect.size * 3) as usize];
    for y in 0..rect.size {
        for x in 0..rect.size {
            for c in 0..3 {
                tile[((y * rect.size + x) * 3 + c) as usize] =
                    rgb01[(((rect.y + y) * w + rect.x + x) * 3 + c) as usize];
            }
        }
    }
    crate::tiling::upscale_lanczos3(&tile, rect.size, rect.size, FACE_SIZE, FACE_SIZE)
}

/// Paste a 512x512 restoration back onto a full-frame RGBA8 buffer at
/// `rect` (resized to the rect). Only pixels inside the rect change.
pub fn paste_crop(base_rgba: &mut [u8], restored512: &[f32], frame_w: u32, rect: CropRect) {
    assert_eq!(restored512.len(), (FACE_SIZE * FACE_SIZE * 3) as usize);
    let small = crate::tiling::upscale_lanczos3(restored512, FACE_SIZE, FACE_SIZE, rect.size, rect.size);
    for y in 0..rect.size {
        for x in 0..rect.size {
            let dx = rect.x + x;
            let dy = rect.y + y;
            let o = ((dy * frame_w + dx) * 4) as usize;
            let s = ((y * rect.size + x) * 3) as usize;
            base_rgba[o] = (small[s].clamp(0.0, 1.0) * 255.0) as u8;
            base_rgba[o + 1] = (small[s + 1].clamp(0.0, 1.0) * 255.0) as u8;
            base_rgba[o + 2] = (small[s + 2].clamp(0.0, 1.0) * 255.0) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restorer_prefers_codeformer() {
        assert_eq!(
            pick_restorer_from(true, true),
            Some(RestorerKind::CodeFormer)
        );
        assert_eq!(pick_restorer_from(true, false), Some(RestorerKind::CodeFormer));
        assert_eq!(pick_restorer_from(false, true), Some(RestorerKind::Gfpgan));
        assert_eq!(pick_restorer_from(false, false), None);
    }

    #[test]
    fn crop_rect_covers_box_and_stays_in_frame() {
        let face = FaceBox { cx: 0.5, cy: 0.4, w: 0.2, h: 0.25 };
        let r = face_crop_rect(1280, 720, face);
        assert!(r.x + r.size <= 1280 && r.y + r.size <= 720);
        // Box center inside the crop.
        assert!(r.x as f32 <= 0.5 * 1280.0 && (r.x + r.size) as f32 >= 0.5 * 1280.0);
        // Edge box clamps in-frame.
        let edge = FaceBox { cx: 0.02, cy: 0.02, w: 0.1, h: 0.1 };
        let re = face_crop_rect(640, 480, edge);
        assert_eq!((re.x, re.y), (0, 0));
    }

    #[test]
    fn paste_crop_only_touches_the_rect() {
        let (w, h) = (64u32, 48u32);
        let mut base = vec![10u8; (w * h * 4) as usize];
        let rest = vec![0.9f32; (FACE_SIZE * FACE_SIZE * 3) as usize];
        let rect = CropRect { x: 8, y: 8, size: 16 };
        paste_crop(&mut base, &rest, w, rect);
        for y in 0..h {
            for x in 0..w {
                let o = ((y * w + x) * 4) as usize;
                let inside = (8..24).contains(&x) && (8..24).contains(&y);
                if inside {
                    assert!(base[o] > 200, "restored pixel not pasted ({},{})", x, y);
                } else {
                    assert_eq!(&base[o..o + 4], &[10, 10, 10, 10]);
                }
            }
        }
    }

    #[test]
    fn crop_gate_rejects_wrong_size() {
        assert!(check_crop(&[0.0f32; 512 * 512 * 3]).is_ok());
        assert!(check_crop(&[0.0f32; 10]).is_err());
        assert!(check_crop(&[0.0f32; 512 * 512 * 4]).is_err());
    }

    /// Runs the REAL restorers when `LENSPEAK_CODEFORMER` / `LENSPEAK_GFPGAN`
    /// point at the model files; skips otherwise. Asserts the I/O contract:
    /// 512 in -> 512 out, finite, 0..1, and — on a flat mid-gray crop — the
    /// output stays close to the input (a restorer must not invent content
    /// on a degenerate input).
    #[test]
    fn restorers_run_when_models_present() {
        for (env, kind, name) in [
            ("LENSPEAK_CODEFORMER", RestorerKind::CodeFormer, "codeformer"),
            ("LENSPEAK_GFPGAN", RestorerKind::Gfpgan, "gfpgan_v14"),
        ] {
            let path = match std::env::var(env) {
                Ok(s) => s,
                Err(_) => continue,
            };
            let dest = ModelRegistry::model_path(name).expect("model path");
            if !dest.exists() {
                std::fs::copy(&path, &dest).expect("install restorer model");
            }
            let mut r = FaceRestorer::open(kind).expect("restorer must open");
            let t0 = std::time::Instant::now();
            let gray = vec![0.5f32; (FACE_SIZE * FACE_SIZE * 3) as usize];
            let out = r.restore(&gray).expect("restorer must run");
            eprintln!("{name} 512x512 gray took {:?}", t0.elapsed());
            assert_eq!(out.len(), gray.len());
            assert!(out.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
            let mean = out.iter().sum::<f32>() / out.len() as f32;
            assert!(
                (0.2..=0.8).contains(&mean),
                "{name} gray-in mean drifted to {mean}"
            );
        }
    }
}
