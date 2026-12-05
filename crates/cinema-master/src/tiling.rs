//! Tiled super-resolution helpers: tile planning, Lanczos-3 resampling (the
//! graceful fallback when no SR model is ready), and linear-feather blending
//! (16 px overlap) that makes tile seams disappear.

/// One tile of a larger image, in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tile {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// Tile size choice: 384 px when the short side is at least 720 (fewer
/// sessions per frame on big images), else 256.
pub fn tile_size_for(img_w: u32, img_h: u32) -> u32 {
    if img_w.min(img_h) >= 720 { 384 } else { 256 }
}

/// Overlap between adjacent tiles (spec: 16 px).
pub const TILE_OVERLAP: u32 = 16;

/// Plan tiles covering the whole image. Tiles are clamped to the image
/// bounds; the last row/column may be narrower than `tile`.
pub fn plan_tiles(img_w: u32, img_h: u32, tile: u32, overlap: u32) -> Vec<Tile> {
    assert!(img_w > 0 && img_h > 0 && tile > 2 * overlap);
    let step = tile - overlap;
    let mut out = Vec::new();
    let mut y = 0;
    loop {
        let h = (tile).min(img_h - y);
        let mut x = 0;
        loop {
            let w = (tile).min(img_w - x);
            out.push(Tile { x, y, w, h });
            if x + w >= img_w {
                break;
            }
            x += step;
        }
        if y + h >= img_h {
            break;
        }
        y += step;
    }
    out
}

/// 1D linear feather weight for position `p` inside the tile
/// `[tile_start, tile_start+len)`, ramping over `overlap` px at edges that
/// have a neighboring tile. Edges coinciding with the image border
/// (`tile_start == 0` / `tile_end == img_end`) stay at full weight — there
/// is no neighbor to blend with, so fading there would punch holes.
fn edge_weight(p: u32, tile_start: u32, len: u32, img_end: u32, overlap: u32) -> f32 {
    let tile_end = tile_start + len;
    let o = overlap.max(1) as f32;
    let left = if tile_start == 0 {
        1.0
    } else {
        (p.saturating_sub(tile_start)) as f32 / o
    };
    let right = if tile_end >= img_end {
        1.0
    } else {
        (tile_end.saturating_sub(p).saturating_sub(1)) as f32 / o
    };
    left.min(right).clamp(0.0, 1.0)
}

/// Blend one processed tile (`tile_rgb`, RGB f32, same size as `tile`)
/// into the full-resolution accumulator using linear feather weights.
/// `acc`/`weight` are full-image buffers; call once per tile, then divide.
pub fn accumulate_tile(
    acc: &mut [f32],
    weight: &mut [f32],
    img_w: u32,
    img_h: u32,
    tile: Tile,
    tile_rgb: &[f32],
) {
    assert_eq!(tile_rgb.len(), (tile.w * tile.h * 3) as usize);
    assert_eq!(acc.len(), (img_w * img_h * 3) as usize);
    assert_eq!(weight.len(), (img_w * img_h) as usize);
    for ty in 0..tile.h {
        for tx in 0..tile.w {
            let gx = tile.x + tx;
            let gy = tile.y + ty;
            let w = edge_weight(gx, tile.x, tile.w, img_w, TILE_OVERLAP)
                * edge_weight(gy, tile.y, tile.h, img_h, TILE_OVERLAP);
            if w <= 0.0 {
                continue;
            }
            let gi = ((gy * img_w + gx) * 3) as usize;
            let ti = ((ty * tile.w + tx) * 3) as usize;
            for c in 0..3 {
                acc[gi + c] += tile_rgb[ti + c] * w;
            }
            weight[(gy * img_w + gx) as usize] += w;
        }
    }
    let _ = img_h;
}

/// Normalize an accumulator built by [`accumulate_tile`].
pub fn normalize_acc(acc: &mut [f32], weight: &[f32], img_w: u32, img_h: u32) {
    for (px, w) in acc.as_chunks_mut::<3>().0.iter_mut().zip(weight.iter()) {
        let w = w.max(1e-6);
        for c in px.iter_mut() {
            *c /= w;
        }
    }
    assert_eq!(acc.len(), (img_w * img_h * 3) as usize);
}

fn sinc(x: f32) -> f32 {
    if x.abs() < 1e-6 {
        1.0
    } else {
        (std::f32::consts::PI * x).sin() / (std::f32::consts::PI * x)
    }
}

fn lanczos3(x: f32) -> f32 {
    if x.abs() >= 3.0 {
        0.0
    } else {
        sinc(x) * sinc(x / 3.0)
    }
}

/// Lanczos-3 resample of an RGB f32 image (values 0..1, clamped on output).
pub fn upscale_lanczos3(src: &[f32], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<f32> {
    assert_eq!(src.len(), (sw * sh * 3) as usize);
    let mut dst = vec![0.0f32; (dw * dh * 3) as usize];
    let sx = sw as f32 / dw as f32;
    let sy = sh as f32 / dh as f32;
    for dy in 0..dh {
        for dx in 0..dw {
            let cx = (dx as f32 + 0.5) * sx - 0.5;
            let cy = (dy as f32 + 0.5) * sy - 0.5;
            let x0 = (cx - 2.0).ceil() as i64;
            let x1 = (cx + 2.0).floor() as i64;
            let y0 = (cy - 2.0).ceil() as i64;
            let y1 = (cy + 2.0).floor() as i64;
            let mut acc = [0.0f32; 3];
            let mut wsum = 0.0f32;
            for yy in y0..=y1 {
                let wy = lanczos3(cy - yy as f32);
                if wy == 0.0 {
                    continue;
                }
                let sy = yy.clamp(0, sh as i64 - 1) as u32;
                for xx in x0..=x1 {
                    let wx = lanczos3(cx - xx as f32);
                    if wx == 0.0 {
                        continue;
                    }
                    let sx = xx.clamp(0, sw as i64 - 1) as u32;
                    let w = wx * wy;
                    let si = ((sy * sw + sx) * 3) as usize;
                    for c in 0..3 {
                        acc[c] += src[si + c] * w;
                    }
                    wsum += w;
                }
            }
            let di = ((dy * dw + dx) * 3) as usize;
            for c in 0..3 {
                dst[di + c] = (acc[c] / wsum.max(1e-9)).clamp(0.0, 1.0);
            }
        }
    }
    dst
}

/// Cheap unsharp-mask detail enhancement (the "detail" half of the
/// Lanczos + detail fallback when no SR model is ready): `out = clamp(x +
/// amount·(x − blur3(x)))`.
pub fn detail_enhance(rgb: &mut [f32], w: u32, h: u32, amount: f32) {
    assert_eq!(rgb.len(), (w * h * 3) as usize);
    let src = rgb.to_vec();
    for y in 0..h {
        for x in 0..w {
            let mut blur = [0.0f32; 3];
            let mut n = 0u32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let sx = (x as i64 + dx).clamp(0, w as i64 - 1) as u32;
                    let sy = (y as i64 + dy).clamp(0, h as i64 - 1) as u32;
                    let si = ((sy * w + sx) * 3) as usize;
                    for c in 0..3 {
                        blur[c] += src[si + c];
                    }
                    n += 1;
                }
            }
            let di = ((y * w + x) * 3) as usize;
            for c in 0..3 {
                rgb[di + c] = (rgb[di + c] + amount * (rgb[di + c] - blur[c] / n as f32))
                    .clamp(0.0, 1.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_cover_every_pixel_exactly_with_overlap() {
        for (w, h, t) in [(640, 480, 256), (1280, 720, 384), (100, 100, 256), (300, 200, 256)] {
            let tiles = plan_tiles(w, h, t, TILE_OVERLAP);
            assert!(!tiles.is_empty());
            let mut covered = vec![false; (w * h) as usize];
            for tile in &tiles {
                assert!(tile.x + tile.w <= w && tile.y + tile.h <= h);
                for y in tile.y..tile.y + tile.h {
                    for x in tile.x..tile.x + tile.w {
                        covered[(y * w + x) as usize] = true;
                    }
                }
            }
            assert!(covered.iter().all(|c| *c), "{w}x{h} has holes");
        }
    }

    #[test]
    fn feather_weights_are_one_interior_zero_at_shared_edges() {
        // Interior of a tile: full weight.
        assert!((edge_weight(100, 0, 256, 1024, 16) - 1.0).abs() < 1e-6);
        // Image borders never fade (no neighbor there).
        assert_eq!(edge_weight(0, 0, 256, 1024, 16), 1.0);
        assert_eq!(edge_weight(1023, 768, 256, 1024, 16), 1.0);
        // Shared interior edges fade to zero with a linear ramp.
        assert_eq!(edge_weight(256, 256, 256, 1024, 16), 0.0);
        assert!((edge_weight(264, 256, 256, 1024, 16) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn tiled_identity_is_seamless() {
        // Gradient + noise image through an identity "model" in tiles:
        // feather blending must reproduce the input with no seams.
        let (w, h) = (300u32, 200u32);
        let mut img = vec![0.0f32; (w * h * 3) as usize];
        let mut rng = 0x71E5u64;
        for (i, v) in img.iter_mut().enumerate() {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let px = i / 3;
            let grad = (px % w as usize) as f32 / w as f32;
            *v = (grad + (((rng >> 33) as f32) / (u32::MAX as f32) - 0.5) * 0.2)
                .clamp(0.0, 1.0);
        }
        let tiles = plan_tiles(w, h, 256, TILE_OVERLAP);
        assert!(tiles.len() > 1, "test needs multiple tiles");
        let mut acc = vec![0.0f32; img.len()];
        let mut weight = vec![0.0f32; (w * h) as usize];
        for tile in tiles {
            // Identity "model": copy the tile region.
            let mut region = vec![0.0f32; (tile.w * tile.h * 3) as usize];
            for ty in 0..tile.h {
                for tx in 0..tile.w {
                    let gi = (((tile.y + ty) * w + tile.x + tx) * 3) as usize;
                    let ti = ((ty * tile.w + tx) * 3) as usize;
                    region[ti..ti + 3].copy_from_slice(&img[gi..gi + 3]);
                }
            }
            accumulate_tile(&mut acc, &mut weight, w, h, tile, &region);
        }
        normalize_acc(&mut acc, &weight, w, h);
        let mut max_err = 0.0f32;
        for (a, b) in acc.iter().zip(img.iter()) {
            max_err = max_err.max((a - b).abs());
        }
        assert!(max_err < 1e-4, "tile seams visible: max err {max_err}");
    }

    #[test]
    fn lanczos_upscale_basics() {
        // Constant image stays constant at 2x.
        let src = vec![0.4f32; 32 * 32 * 3];
        let big = upscale_lanczos3(&src, 32, 32, 64, 64);
        assert_eq!(big.len(), 64 * 64 * 3);
        assert!(big.iter().all(|v| (v - 0.4).abs() < 1e-4));
        // 1:1 is (near-)identity.
        let mut rng = 9u64;
        let src: Vec<f32> = (0..16 * 16 * 3)
            .map(|_| {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((rng >> 33) as f32) / (u32::MAX as f32)
            })
            .collect();
        let same = upscale_lanczos3(&src, 16, 16, 16, 16);
        let err: f32 = same
            .iter()
            .zip(src.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(err < 0.02, "1:1 err {err}");
    }

    #[test]
    fn detail_enhance_sharpens_edges_without_clipping() {
        let (w, h) = (32u32, 8u32);
        let mut img = vec![0.0f32; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let v = if x < 16 { 0.3 } else { 0.7 };
                let i = ((y * w + x) * 3) as usize;
                img[i] = v;
                img[i + 1] = v;
                img[i + 2] = v;
            }
        }
        detail_enhance(&mut img, w, h, 0.5);
        assert!(img.iter().all(|v| (0.0..=1.0).contains(v)));
        // Edge overshoot: just right of the step must exceed the flat 0.7.
        let edge = img[((4 * w + 16) * 3) as usize];
        assert!(edge > 0.7, "no sharpening overshoot: {edge}");
        // Far field untouched.
        assert!((img[((4 * w + 30) * 3) as usize] - 0.7).abs() < 1e-5);
    }
}
