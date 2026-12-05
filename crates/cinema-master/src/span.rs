//! SPAN x2 (and shared tiled-SR runner) for P3 super-resolution.
//!
//! Provenance: `notaneimu/onnx-image-models` `2x-spanx2-ch48.onnx`
//! (1 659 067 B — same SHA-256 as the `huggingworld` duplicate; author
//! weights Apache-2.0). I/O verified locally with ort 2.0.0-rc.15 (see
//! `tests/models_real.rs`): single input `image [1,3,H,W]` (batch fixed 1)
//! RGB 0..1, single output `output [1,3,2H,2W]` RGB 0..1. A gray 0.5 tile
//! round-trips at 0.5; on a real face tile the net output differs from
//! Lanczos-2x by MAD ≈ 0.008 (it runs, deterministically) at ~60–80 ms
//! per 128px tile on this host's CPU.

use std::path::Path;

use crate::providers::build_session;
use crate::registry::ModelRegistry;
use crate::tiling::{TILE_OVERLAP, accumulate_tile, normalize_acc, plan_tiles, tile_size_for};

/// Which neural upscaler P3 uses (decided per run from model readiness).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SrBackend {
    Span,
    Esrgan,
}

/// Pick the P3 backend: SPAN first (1.6 MB, ~3x faster than ESRGAN on CPU),
/// then Real-ESRGAN, else `None` (the caller falls back to Lanczos-2x +
/// detail enhancement). Pure function of readiness so it is unit-testable
/// without touching disk.
pub fn pick_backend_from(span_ready: bool, esrgan_ready: bool) -> Option<SrBackend> {
    if span_ready {
        Some(SrBackend::Span)
    } else if esrgan_ready {
        Some(SrBackend::Esrgan)
    } else {
        None
    }
}

/// Registry-backed form of [`pick_backend_from`].
pub fn pick_backend(registry: &ModelRegistry) -> Option<SrBackend> {
    pick_backend_from(
        registry.is_ready("span_x2"),
        registry.is_ready("real_esrgan_x2"),
    )
}

fn model_name(backend: SrBackend) -> &'static str {
    match backend {
        SrBackend::Span => "span_x2",
        SrBackend::Esrgan => "real_esrgan_x2",
    }
}

/// Persistent SR session for one run (tiles of every frame share it).
pub struct NeuralSr {
    session: ort::session::Session,
    backend: SrBackend,
}

impl NeuralSr {
    pub fn open(backend: SrBackend) -> Result<Self, String> {
        let path = ModelRegistry::model_path(model_name(backend))?;
        let session = build_session(Path::new(&path))?;
        Ok(Self { session, backend })
    }

    pub fn backend(&self) -> SrBackend {
        self.backend
    }

    /// Tiled 2x upscale of an RGB f32 frame (0..1). Tiles of
    /// [`tile_size_for`] with 16 px feather overlap; output is clamped to
    /// 0..1. Shape-gated per tile: channel count must stay 3 and the
    /// spatial scale must be exactly 2x.
    pub fn upscale2(&mut self, rgb: &[f32], w: u32, h: u32) -> Result<(Vec<f32>, u32, u32), String> {
        let tile = tile_size_for(w, h);
        let tiles = plan_tiles(w, h, tile, TILE_OVERLAP);
        let (ow, oh) = (w * 2, h * 2);
        let mut acc = vec![0.0f32; (ow * oh * 3) as usize];
        let mut weight = vec![0.0f32; (ow * oh) as usize];
        for t in &tiles {
            let mut chw = vec![0.0f32; (3 * t.w * t.h) as usize];
            for y in 0..t.h {
                for x in 0..t.w {
                    for c in 0..3 {
                        let gi = (((t.y + y) * w + t.x + x) * 3 + c) as usize;
                        chw[(c * t.h * t.w + y * t.w + x) as usize] = rgb[gi];
                    }
                }
            }
            let tensor = ort::value::Tensor::from_array((
                [1usize, 3, t.h as usize, t.w as usize],
                chw,
            ))
            .map_err(|e| format!("sr tensor: {e}"))?;
            let out_name: String = match self.backend {
                SrBackend::Span => "output".to_string(),
                SrBackend::Esrgan => self.session.outputs()[0].name().to_string(),
            };
            let outs = match self.backend {
                SrBackend::Span => self
                    .session
                    .run(ort::inputs!["image" => tensor])
                    .map_err(|e| format!("span run: {e}"))?,
                SrBackend::Esrgan => self
                    .session
                    .run(ort::inputs![tensor])
                    .map_err(|e| format!("esrgan run: {e}"))?,
            };
            let (shape, data) = outs[out_name.as_str()]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("sr output: {e}"))?;
            if shape.len() != 4 || shape[0] != 1 || shape[1] != 3 {
                return Err(format!("sr: unexpected output {shape:?}"));
            }
            let (oh_t, ow_t) = (shape[2] as u32, shape[3] as u32);
            if ow_t != t.w * 2 || oh_t != t.h * 2 {
                return Err(format!(
                    "sr: tile {}x{} came back {}x{} (want 2x)",
                    t.w, t.h, ow_t, oh_t
                ));
            }
            let data: Vec<f32> = data.to_vec();
            if !data.iter().all(|v| v.is_finite()) {
                return Err("sr: non-finite tile output".to_string());
            }
            let mut region = vec![0.0f32; (ow_t * oh_t * 3) as usize];
            for y in 0..oh_t {
                for x in 0..ow_t {
                    for c in 0..3 {
                        region[((y * ow_t + x) * 3 + c) as usize] =
                            data[(c * oh_t * ow_t + y * ow_t + x) as usize].clamp(0.0, 1.0);
                    }
                }
            }
            drop(data);
            let scaled = crate::tiling::Tile {
                x: t.x * 2,
                y: t.y * 2,
                w: ow_t,
                h: oh_t,
            };
            accumulate_tile(&mut acc, &mut weight, ow, oh, scaled, &region);
            drop(outs);
        }
        normalize_acc(&mut acc, &weight, ow, oh);
        Ok((acc, ow, oh))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_prefers_span_then_esrgan() {
        assert_eq!(pick_backend_from(true, true), Some(SrBackend::Span));
        assert_eq!(pick_backend_from(true, false), Some(SrBackend::Span));
        assert_eq!(pick_backend_from(false, true), Some(SrBackend::Esrgan));
        assert_eq!(pick_backend_from(false, false), None);
    }

    /// Runs the REAL SPAN model when `LENSPEAK_SPAN` points at it; skips
    /// otherwise. 64x64 gradient tile -> 128x128, finite, in range, 2x
    /// shape, deterministic, and different from Lanczos (proves the net
    /// ran rather than passing input through).
    #[test]
    fn span_real_upscales_when_model_present() {
        let src = match std::env::var("LENSPEAK_SPAN") {
            Ok(s) => s,
            Err(_) => return,
        };
        let dest = ModelRegistry::model_path("span_x2").expect("model path");
        if !dest.exists() {
            std::fs::copy(&src, &dest).expect("install span model");
        }
        let (w, h) = (64u32, 64u32);
        // High-frequency pattern (hard edge + stripes): an SR net must
        // differ measurably from Lanczos here; a smooth gradient would
        // not discriminate (both reproduce it almost exactly).
        let mut rgb = vec![0.0f32; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 3) as usize;
                let edge = if x < 32 { 0.15 } else { 0.85 };
                let stripe = 0.1 * ((x as f32 * 1.7 + y as f32 * 0.6).sin() * 0.5 + 0.5);
                rgb[i] = (edge + stripe).clamp(0.0, 1.0);
                rgb[i + 1] = (1.0 - edge + stripe * 0.5).clamp(0.0, 1.0);
                rgb[i + 2] = 0.5;
            }
        }
        let mut sr = NeuralSr::open(SrBackend::Span).expect("span must open");
        let t0 = std::time::Instant::now();
        let (up, uw, uh) = sr.upscale2(&rgb, w, h).expect("span must run");
        eprintln!("span 64x64 tile took {:?}", t0.elapsed());
        assert_eq!((uw, uh), (128, 128));
        assert!(up.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        let (up2, _, _) = sr.upscale2(&rgb, w, h).expect("rerun");
        assert_eq!(up, up2, "same input must give bit-identical output");
        let lanc = crate::tiling::upscale_lanczos3(&rgb, w, h, 128, 128);
        let mad = up
            .iter()
            .zip(lanc.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / up.len() as f32;
        assert!(mad > 0.002, "span output suspiciously close to lanczos ({mad})");
    }
}
