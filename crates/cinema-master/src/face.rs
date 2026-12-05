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
}
