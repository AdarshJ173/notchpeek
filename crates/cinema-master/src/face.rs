//! Face-recovery blending: hard-clamped blend strength (≤ 0.35, per spec),
//! EMA box smoothing across frames, and an elliptical feathered mask so the
//! restored face melts into the frame with no visible edge.

/// Hard ceiling for the face-restore blend (spec: 0–35%).
pub const MAX_FACE_BLEND: f32 = 0.35;

/// Clamp a requested blend strength into the allowed `0..=0.35` range.
pub fn clamp_blend(requested: f32) -> f32 {
    requested.clamp(0.0, MAX_FACE_BLEND)
}

/// Normalized face box (cx, cy, w, h in 0..1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceBox {
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
}

/// Intersection-over-union of two center-form boxes (0..1). Used by P4 to
/// decide when a tracked face moved enough to re-run the restorer.
pub fn iou(a: FaceBox, b: FaceBox) -> f32 {
    let ax0 = a.cx - a.w / 2.0;
    let ay0 = a.cy - a.h / 2.0;
    let ax1 = a.cx + a.w / 2.0;
    let ay1 = a.cy + a.h / 2.0;
    let bx0 = b.cx - b.w / 2.0;
    let by0 = b.cy - b.h / 2.0;
    let bx1 = b.cx + b.w / 2.0;
    let by1 = b.cy + b.h / 2.0;
    let inter = (ax1.min(bx1) - ax0.max(bx0)).max(0.0) * (ay1.min(by1) - ay0.max(by0)).max(0.0);
    let union = a.w * a.h + b.w * b.h - inter;
    if union <= 0.0 {
        0.0
    } else {
        (inter / union).clamp(0.0, 1.0)
    }
}

/// Exponential moving average over face boxes: suppresses per-frame
/// detector jitter. `alpha` is the update rate (0.35 tracks a moving head
/// without lagging; lower is stickier).
#[derive(Debug, Clone)]
pub struct EmaBox {
    alpha: f32,
    current: Option<FaceBox>,
    missed: u32,
}

impl EmaBox {
    pub fn new(alpha: f32) -> Self {
        assert!((0.0..=1.0).contains(&alpha), "alpha must be 0..1");
        Self {
            alpha,
            current: None,
            missed: 0,
        }
    }

    /// Fuse a new detection (`None` when the detector found no face).
    /// A missing detection holds the last box and counts up `missed`.
    pub fn update(&mut self,_detected: Option<FaceBox>) {
        match (self.current, _detected) {
            (_, Some(d)) => {
                self.current = Some(match self.current {
                    Some(c) => FaceBox {
                        cx: c.cx + self.alpha * (d.cx - c.cx),
                        cy: c.cy + self.alpha * (d.cy - c.cy),
                        w: c.w + self.alpha * (d.w - c.w),
                        h: c.h + self.alpha * (d.h - c.h),
                    },
                    None => d,
                });
                self.missed = 0;
            }
            (Some(_), None) => {
                self.missed += 1;
            }
            (None, None) => {}
        }
    }

    pub fn current(&self) -> Option<FaceBox> {
        self.current
    }

    /// Frames since the last detection (for dropout gating upstream).
    pub fn missed(&self) -> u32 {
        self.missed
    }
}

/// Elliptical feathered mask for `face` over a `w×h` frame: 1.0 inside the
/// ellipse, cosine-falloff to 0.0 across `feather_px` outside it.
pub fn feathered_ellipse_mask(
    w: u32,
    h: u32,
    face: FaceBox,
    feather_px: f32,
) -> Vec<f32> {
    let mut mask = vec![0.0f32; (w * h) as usize];
    let cx = face.cx * w as f32;
    let cy = face.cy * h as f32;
    let rx = (face.w * w as f32 / 2.0).max(1.0);
    let ry = (face.h * h as f32 / 2.0).max(1.0);
    let feather = feather_px.max(1.0);
    for y in 0..h {
        for x in 0..w {
            let dx = (x as f32 - cx) / rx;
            let dy = (y as f32 - cy) / ry;
            // Elliptical distance in pixels (approx: scale by mean radius).
            let r = (dx * dx + dy * dy).sqrt();
            let dist_px = (r - 1.0).max(0.0) * (rx + ry) / 2.0;
            let m = if r <= 1.0 {
                1.0
            } else if dist_px >= feather {
                0.0
            } else {
                0.5 + 0.5 * (std::f32::consts::PI * dist_px / feather).cos()
            };
            mask[(y * w + x) as usize] = m;
        }
    }
    mask
}

/// Composite the restored face over the base frame (both RGBA8, same size)
/// through `mask`, with `strength` hard-clamped to [`MAX_FACE_BLEND`].
/// Returns the maximum effective blend used (for tests/logging).
pub fn apply_face_blend(
    base: &mut [u8],
    restored: &[u8],
    mask: &[f32],
    strength: f32,
) -> f32 {
    assert_eq!(base.len(), restored.len());
    assert_eq!(mask.len(), base.len() / 4);
    let s = clamp_blend(strength);
    for ((px, rs), m) in base
        .as_chunks_mut::<4>().0.iter_mut()
        .zip(restored.as_chunks::<4>().0.iter())
        .zip(mask.iter())
    {
        let k = (m.clamp(0.0, 1.0) * s).min(MAX_FACE_BLEND);
        for (d, r) in px.iter_mut().zip(rs.iter()).take(3) {
            *d = ((1.0 - k) * f32::from(*d) + k * f32::from(*r)).round() as u8;
        }
    }
    s
}


use std::path::Path;

use crate::providers::build_session;
use crate::registry::ModelRegistry;
use crate::tiling::upscale_lanczos3;

/// UltraFace RFB-640 priors: the exact anchor schedule from the upstream
/// detector (`fd_config.define_img_size(640)` + `generate_priors`):
/// feature maps [80,40,20,10]×[60,30,15,8] with min-boxes
/// [[10,16,24],[32,48],[64,96],[128,192,256]], clamped to 0..1.
/// Count: (4800·3 + 1200·2 + 300·2 + 80·3) = 17640, matching the export.
pub fn ultraface_priors() -> Vec<[f32; 4]> {
    let fm_w = [80u32, 40, 20, 10];
    let fm_h = [60u32, 30, 15, 8];
    let min_boxes: [&[f32]; 4] = [
        &[10.0, 16.0, 24.0],
        &[32.0, 48.0],
        &[64.0, 96.0],
        &[128.0, 192.0, 256.0],
    ];
    let mut priors = Vec::with_capacity(17640);
    for l in 0..4 {
        let scale_w = 640.0 / fm_w[l] as f32;
        let scale_h = 480.0 / fm_h[l] as f32;
        for j in 0..fm_h[l] {
            for i in 0..fm_w[l] {
                let cx = (i as f32 + 0.5) / scale_w;
                let cy = (j as f32 + 0.5) / scale_h;
                for &s in min_boxes[l] {
                    priors.push([
                        cx.clamp(0.0, 1.0),
                        cy.clamp(0.0, 1.0),
                        (s / 640.0).clamp(0.0, 1.0),
                        (s / 480.0).clamp(0.0, 1.0),
                    ]);
                }
            }
        }
    }
    priors
}

/// Greedy NMS over center-form boxes (IoU > 0.4 suppressed).
pub fn nms(mut boxes: Vec<(FaceBox, f32)>) -> Vec<(FaceBox, f32)> {
    use FaceBox;
    fn corners(b: &FaceBox) -> (f32, f32, f32, f32) {
        (b.cx - b.w / 2.0, b.cy - b.h / 2.0, b.cx + b.w / 2.0, b.cy + b.h / 2.0)
    }
    boxes.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let mut kept: Vec<(FaceBox, f32)> = Vec::new();
    'outer: for (b, s) in boxes {
        let (x0, y0, x1, y1) = corners(&b);
        for kb in kept.iter() {
            let (kx0, ky0, kx1, ky1) = corners(&kb.0);
            let inter = (x1.min(kx1) - x0.max(kx0)).max(0.0)
                * (y1.min(ky1) - y0.max(ky0)).max(0.0);
            let union = b.w * b.h + kb.0.w * kb.0.h - inter;
            if union > 0.0 && inter / union > 0.4 {
                continue 'outer;
            }
        }
        kept.push((b, s));
    }
    kept
}

/// Run UltraFace when its file is ready. `rgb` is RGB triplets
/// (`w*h*3` bytes, NOT RGBA). Returns normalized boxes.
/// Shape-gated: scores `[1,N,2]`, boxes `[1,N,4]` with N >= 1.
pub fn ultraface_detect(rgb: &[u8], w: u32, h: u32) -> Result<Vec<FaceBox>, String> {
    use FaceBox;
    let path = ModelRegistry::model_path("ultraface_rfb640")?;
    let mut session = build_session(Path::new(&path))?;
    // Upstream preprocessing: resize to 640x480, then (x − 127) / 128.
    let rgb_f: Vec<f32> = rgb.iter().map(|b| f32::from(*b) / 255.0).collect();
    let small = upscale_lanczos3(&rgb_f, w, h, 640, 480);
    let mut chw = vec![0.0f32; 3 * 480 * 640];
    for y in 0..480 {
        for x in 0..640 {
            for c in 0..3 {
                let v = small[(y * 640 + x) * 3 + c];
                chw[(c * 480 + y) * 640 + x] = (v * 255.0 - 127.0) / 128.0;
            }
        }
    }
    let out_names: Vec<String> = session
        .outputs()
        .iter()
        .map(|o| o.name().to_string())
        .collect();
    let tensor = ort::value::Tensor::from_array(([1usize, 3, 480, 640], chw))
        .map_err(|e| format!("ultraface tensor: {e}"))?;
    let outs = session
        .run(ort::inputs![tensor])
        .map_err(|e| format!("ultraface run: {e}"))?;
    // Find score/box outputs by rank (robust to export renames).
    let mut scores: Option<Vec<f32>> = None;
    let mut n_boxes = 0usize;
    let mut boxes_raw: Option<Vec<f32>> = None;
    for name in &out_names {
        let (shape, data) = outs[name.as_str()]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("ultraface out {name}: {e}"))?;
        let dims = shape.to_vec();
        if dims.len() == 3 && dims[2] == 2 {
            scores = Some(data.to_vec());
            n_boxes = dims[1] as usize;
        } else if dims.len() == 3 && dims[2] == 4 {
            boxes_raw = Some(data.to_vec());
            n_boxes = n_boxes.max(dims[1] as usize);
        }
    }
    drop(outs);
    drop(session);
    let (scores, boxes_raw) = match (scores, boxes_raw) {
        (Some(s), Some(b)) => (s, b),
        _ => return Err("ultraface: scores/boxes not found".to_string()),
    };
    let priors = ultraface_priors();
    let n = n_boxes.min(priors.len()).min(scores.len() / 2);
    let mut dets = Vec::new();
    for i in 0..n {
        let face_score = scores[i * 2 + 1];
        if face_score < 0.7 {
            continue;
        }
        let p = priors[i];
        // Center-form decode, variances 0.1 / 0.2 (upstream convention).
        // Returns center-form boxes (cx, cy = center).
        let cx = p[0] + boxes_raw[i * 4] * 0.1 * p[2];
        let cy = p[1] + boxes_raw[i * 4 + 1] * 0.1 * p[3];
        let bw = (boxes_raw[i * 4 + 2] * 0.2).exp() * p[2];
        let bh = (boxes_raw[i * 4 + 3] * 0.2).exp() * p[3];
        dets.push((FaceBox { cx, cy, w: bw, h: bh }, face_score));
    }
    Ok(nms(dets).into_iter().map(|(b, _)| b).collect())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blend_is_hard_clamped_to_point_35() {
        assert_eq!(clamp_blend(1.0), 0.35);
        assert_eq!(clamp_blend(10.0), 0.35);
        assert_eq!(clamp_blend(0.2), 0.2);
        assert_eq!(clamp_blend(-1.0), 0.0);
    }

    #[test]
    fn ema_tracks_without_teleporting() {
        let mut ema = EmaBox::new(0.35);
        assert_eq!(ema.current(), None);
        ema.update(Some(FaceBox { cx: 0.5, cy: 0.5, w: 0.2, h: 0.3 }));
        assert_eq!(
            ema.current(),
            Some(FaceBox { cx: 0.5, cy: 0.5, w: 0.2, h: 0.3 })
        );
        // A jumpy detection moves the EMA only partway.
        ema.update(Some(FaceBox { cx: 0.9, cy: 0.5, w: 0.2, h: 0.3 }));
        let c = ema.current().unwrap();
        assert!((c.cx - (0.5 + 0.35 * 0.4)).abs() < 1e-6, "cx={}", c.cx);
        assert_eq!(c.cy, 0.5);
        // Missed frames hold the box and count up.
        ema.update(None);
        assert_eq!(ema.current(), Some(c));
        assert_eq!(ema.missed(), 1);
    }

    #[test]
    fn ellipse_mask_is_one_inside_zero_outside() {
        let face = FaceBox { cx: 0.5, cy: 0.5, w: 0.4, h: 0.4 };
        let m = feathered_ellipse_mask(100, 100, face, 8.0);
        assert_eq!(m.len(), 100 * 100);
        // Center: fully inside.
        assert_eq!(m[50 * 100 + 50], 1.0);
        // Corner: far outside.
        assert_eq!(m[0], 0.0);
        // Mask edge transition is smooth (no hard step > 0.35 per px).
        let mut max_step = 0.0f32;
        for y in 0..100 {
            for x in 0..99 {
                max_step = max_step.max((m[y * 100 + x] - m[y * 100 + x + 1]).abs());
            }
        }
        assert!(max_step < 0.35, "hard mask edge: {max_step}");
        assert!(m.iter().all(|v| (0.0..=1.0).contains(v)));
    }

    #[test]
    fn face_blend_never_exceeds_the_cap() {
        let mut base = vec![0u8; 8 * 8 * 4];
        let restored = vec![255u8; 8 * 8 * 4];
        let mask = vec![1.0f32; 8 * 8];
        let used = apply_face_blend(&mut base, &restored, &mask, 1.0);
        assert_eq!(used, 0.35);
        // Full mask + full strength request == exactly 35% composite.
        assert!(base.as_chunks::<4>().0.iter().all(|px| px[0] == (255.0f32 * 0.35).round() as u8));
        // Half mask halves the effect.
        let mut base = vec![0u8; 8 * 8 * 4];
        let mask = vec![0.5f32; 8 * 8];
        apply_face_blend(&mut base, &restored, &mask, 1.0);
        assert!(base.as_chunks::<4>().0.iter().all(|px| px[0] == (255.0f32 * 0.175).round() as u8));
    }
    #[test]
    fn ultraface_priors_match_export() {
        let p = super::ultraface_priors();
        // (4800·3 + 1200·2 + 300·2 + 80·3) anchors, matching the
        // version-RFB-640 export's 17640 [1,N,2]/[1,N,4] outputs.
        assert_eq!(p.len(), 17640);
        assert!(p.iter().all(|b| b.iter().all(|v| (0.0..=1.0).contains(v))));
    }

    #[test]
    fn nms_keeps_best_of_overlapping_pair() {
        // Center-form: a and b overlap heavily, c is far away.
        let a = FaceBox { cx: 0.25, cy: 0.25, w: 0.3, h: 0.3 };
        let b = FaceBox { cx: 0.27, cy: 0.25, w: 0.3, h: 0.3 };
        let c = FaceBox { cx: 0.8, cy: 0.8, w: 0.2, h: 0.2 };
        let kept = nms(vec![(a, 0.9), (b, 0.8), (c, 0.95)]);
        assert_eq!(kept.len(), 2);
        assert!(kept.iter().any(|(k, _)| *k == c));
        assert!(kept.iter().any(|(k, _)| *k == a));
    }
}
