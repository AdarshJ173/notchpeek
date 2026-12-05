//! Adobe `.cube` LUT parser (LUT_3D_SIZE, DOMAIN_MIN/MAX, TITLE, comments).
//!
//! Only the 0..1 domain is supported — exactly what our generated looks use.
//! Data order is R-fastest, then G, then B, per spec.

/// Parsed 3D LUT: `size^3` RGB triplets in R-fastest order.
#[derive(Debug, Clone)]
pub struct Lut {
    pub size: usize,
    pub data: Vec<[f32; 3]>,
}

impl Lut {
    /// Trilinear sample at normalized `rgb`. Used by M4 CPU fallback and by
    /// tests; the GPU path uploads the same table to `preview_grade.wgsl`.
    pub fn sample(&self, rgb: [f32; 3]) -> [f32; 3] {
        debug_assert!(self.size >= 2);
        let n = self.size - 1;
        let mut idx = [0usize; 3];
        let mut frac = [0.0f32; 3];
        for (c, slot) in idx.iter_mut().enumerate() {
            let p = rgb[c].clamp(0.0, 1.0) * n as f32;
            // i0 in 0..n so that i0+1 is always a valid index; t is exact
            // (0 or 1) at the domain corners.
            let i0 = (p.floor() as usize).min(n - 1);
            *slot = i0;
            frac[c] = (p - i0 as f32).clamp(0.0, 1.0);
        }
        let at = |r: usize, g: usize, b: usize| -> [f32; 3] {
            self.data[(b * self.size + g) * self.size + r]
        };
        let corners = [
            at(idx[0], idx[1], idx[2]),
            at(idx[0] + 1, idx[1], idx[2]),
            at(idx[0], idx[1] + 1, idx[2]),
            at(idx[0] + 1, idx[1] + 1, idx[2]),
            at(idx[0], idx[1], idx[2] + 1),
            at(idx[0] + 1, idx[1], idx[2] + 1),
            at(idx[0], idx[1] + 1, idx[2] + 1),
            at(idx[0] + 1, idx[1] + 1, idx[2] + 1),
        ];
        let (fx, fy, fz) = (frac[0], frac[1], frac[2]);
        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let mut out = [0.0f32; 3];
        for (c, slot) in out.iter_mut().enumerate() {
            let v = |k: usize| corners[k][c];
            let c00 = lerp(v(0), v(1), fx);
            let c10 = lerp(v(2), v(3), fx);
            let c01 = lerp(v(4), v(5), fx);
            let c11 = lerp(v(6), v(7), fx);
            *slot = lerp(lerp(c00, c10, fy), lerp(c01, c11, fy), fz);
        }
        out
    }
}

/// Parse `.cube` text. Errors are human-readable strings naming the problem.
pub fn parse_cube_lut(text: &str) -> Result<Lut, String> {
    let mut size: Option<usize> = None;
    let mut data: Vec<[f32; 3]> = Vec::new();

    for (lineno, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("TITLE") => {}
            Some("LUT_1D_SIZE") => {
                return Err(format!("line {}: 1D LUTs are not supported", lineno + 1));
            }
            Some("LUT_3D_SIZE") => {
                let n: usize = parts
                    .next()
                    .ok_or_else(|| format!("line {}: missing LUT_3D_SIZE value", lineno + 1))?
                    .parse()
                    .map_err(|_| format!("line {}: bad LUT_3D_SIZE", lineno + 1))?;
                if !(2..=256).contains(&n) {
                    return Err(format!("line {}: LUT_3D_SIZE {n} out of range", lineno + 1));
                }
                size = Some(n);
                data.reserve(n * n * n);
            }
            Some("DOMAIN_MIN") | Some("DOMAIN_MAX") => {
                let vals: Result<Vec<f32>, _> =
                    parts.by_ref().take(3).map(|p| p.parse()).collect();
                let vals = vals.map_err(|_| format!("line {}: bad DOMAIN value", lineno + 1))?;
                let is_min = line.starts_with("DOMAIN_MIN");
                let expect = if is_min { [0.0; 3] } else { [1.0; 3] };
                if vals != expect {
                    return Err(format!(
                        "line {}: only 0..1 domain supported, got {vals:?}",
                        lineno + 1
                    ));
                }
            }
            Some(_) => {
                // Data row: three floats.
                let vals: Result<Vec<f32>, _> = line.split_whitespace().map(|p| p.parse()).collect();
                match vals {
                    Ok(v) if v.len() == 3 => data.push([v[0], v[1], v[2]]),
                    _ => {
                        return Err(format!("line {}: expected 3 floats, got {line:?}", lineno + 1));
                    }
                }
            }
            None => {}
        }
    }

    let size = size.ok_or_else(|| "missing LUT_3D_SIZE".to_string())?;
    if data.len() != size * size * size {
        return Err(format!(
            "expected {} entries for size {size}, found {}",
            size * size * size,
            data.len()
        ));
    }
    Ok(Lut { size, data })
}

/// Maximum absolute channel difference between a LUT and identity.
pub fn max_abs_diff_from_identity(lut: &Lut) -> f32 {
    let n = lut.size;
    let mut max = 0.0f32;
    for (i, px) in lut.data.iter().enumerate() {
        let ri = i % n;
        let gi = (i / n) % n;
        let bi = i / (n * n);
        let expected = [
            ri as f32 / (n - 1) as f32,
            gi as f32 / (n - 1) as f32,
            bi as f32 / (n - 1) as f32,
        ];
        for c in 0..3 {
            max = max.max((px[c] - expected[c]).abs());
        }
    }
    max
}

/// Location of the generated looks, relative to the workspace root.
pub fn bundled_lut_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/luts")
}

/// Convert an `f32` in (roughly) `[0, 1]` to IEEE-754 binary16 bits.
///
/// Round-to-nearest-even for the normal range; saturates overflow to max
/// finite, flushes tiny subnormals to zero. NaN maps to a quiet NaN bit
/// pattern, infinities saturate to max finite (LUT tables never hold them,
/// but the converter must not produce trap values).
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ff_ff;
    if exp == 0xff {
        // Inf/NaN: preserve NaN payload bit, else saturate.
        return if mant == 0 { sign | 0x7b_ff } else { sign | 0x7e_00 };
    }
    let e = exp - 112; // rebias 127 -> 15
    if e >= 31 {
        return sign | 0x7b_ff; // saturate
    }
    if e <= 0 {
        if e < -10 {
            return sign; // flush to zero
        }
        // Subnormal: add hidden leading 1, shift into 10-bit mantissa.
        // `e` is in [-10, 0] here, so the shift is in [14, 24]: compute it
        // in i32 first — `14 - e as u32` would wrap for negative `e`.
        let shift = (14 - e) as u32;
        let shifted = (mant | 0x80_00_00) >> shift;
        // Round to nearest even on the dropped bits.
        let drop_mask = (1u32 << shift) - 1;
        let dropped = mant & drop_mask;
        let half = shift.saturating_sub(1);
        let round = u32::from(dropped > (1u32 << half) || (dropped == (1u32 << half) && shifted & 1 == 1));
        return sign | ((shifted + round) as u16 & 0x3ff);
    }
    // Normal range with round-to-nearest-even.
    let round_bit = (mant >> 12) & 1;
    let sticky = mant & 0xfff;
    let mut half_mant = (mant >> 13) as u16;
    if sticky > 0x800 || (sticky == 0x800 && round_bit == 1) {
        half_mant += 1;
        if half_mant == 0x400 {
            // Mantissa overflow carries into the exponent.
            return sign | (((e + 1) as u16) << 10);
        }
    }
    sign | ((e as u16) << 10) | (half_mant & 0x3ff)
}

/// Upload a [`Lut`] as a filterable `Rgba16Float` 3D texture (hardware
/// trilinear via a `Linear` sampler in `preview_grade.wgsl`). Returns the
/// texture and its default view.
pub fn upload_lut_3d(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    lut: &Lut,
    label: Option<&str>,
) -> (wgpu::Texture, wgpu::TextureView) {
    let size = lut.size as u32;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label,
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: size,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut bytes = Vec::with_capacity(lut.data.len() * 8);
    for px in &lut.data {
        for c in px {
            bytes.extend_from_slice(&f32_to_f16_bits(*c).to_le_bytes());
        }
        bytes.extend_from_slice(&f32_to_f16_bits(1.0).to_le_bytes());
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size * 8),
            rows_per_image: Some(size),
        },
        wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: size,
        },
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_identity_2() -> &'static str {
        "TITLE \"t\"\nLUT_3D_SIZE 2\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n\
         0.0 0.0 0.0\n1.0 0.0 0.0\n0.0 1.0 0.0\n1.0 1.0 0.0\n\
         0.0 0.0 1.0\n1.0 0.0 1.0\n0.0 1.0 1.0\n1.0 1.0 1.0\n"
    }

    #[test]
    fn f16_known_bit_patterns() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
        assert_eq!(f32_to_f16_bits(2.0), 0x4000);
        // Saturates instead of producing inf trap values.
        assert_eq!(f32_to_f16_bits(1e10), 0x7bff);
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7bff);
    }

    #[test]
    fn f16_subnormals_do_not_panic_and_stay_tiny() {
        // Regression: the subnormal path computed `14 - e as u32`, which
        // wrapped for negative `e` and panicked in debug (killed the studio
        // on real graded LUTs, whose near-black texels are f16-subnormal).
        for &v in &[1e-5f32, 3e-6, 1e-6, 5e-7, 1e-7, 5.96e-8] {
            let half = f32_to_f16_bits(v);
            let back = half_to_f32_ref(half);
            assert!((0.0..2e-5).contains(&back), "{v} -> {half:#x} -> {back}");
        }
        // Just below the smallest normal: must be subnormal, not zero.
        assert_ne!(f32_to_f16_bits(5e-5), 0x0000);
        // Far below range flushes to signed zero.
        assert_eq!(f32_to_f16_bits(1e-12), 0x0000);
        assert_eq!(f32_to_f16_bits(-1e-12), 0x8000);
    }

    #[test]
    fn f16_round_trip_covers_lut_domain() {
        // Every 8-bit LUT code value must survive f32->f16 with < 1 LSB error.
        for i in 0..=255u32 {
            let v = i as f32 / 255.0;
            let half = f32_to_f16_bits(v);
            let back = half_to_f32_ref(half);
            assert!(
                (back - v).abs() < 0.002,
                "code {i}: {v} -> {half:#x} -> {back}"
            );
        }
    }

    /// Reference half->f32 (test-only; trusted straightforward expansion).
    fn half_to_f32_ref(h: u16) -> f32 {
        let sign = ((h >> 15) & 1) as u32;
        let exp = ((h >> 10) & 0x1f) as u32;
        let mant = (h & 0x3ff) as u32;
        let bits = if exp == 0 {
            if mant == 0 {
                sign << 31
            } else {
                // Subnormal: normalize.
                let mut e = 127 - 14;
                let mut m = mant;
                while m & 0x400 == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x3ff;
                (sign << 31) | (e << 23) | (m << 13)
            }
        } else if exp == 0x1f {
            (sign << 31) | (0xff << 23) | (mant << 13)
        } else {
            (sign << 31) | ((exp + 112) << 23) | (mant << 13)
        };
        f32::from_bits(bits)
    }

    #[test]
    fn parses_2x2x2_identity() {
        let lut = parse_cube_lut(tiny_identity_2()).unwrap();
        assert_eq!(lut.size, 2);
        assert_eq!(lut.data.len(), 8);
        assert!(max_abs_diff_from_identity(&lut) < 1e-6);
    }

    #[test]
    fn trilinear_sample_hits_corners_and_center() {
        let lut = parse_cube_lut(tiny_identity_2()).unwrap();
        let c = lut.sample([0.0, 0.0, 0.0]);
        assert!(c.iter().all(|v| v.abs() < 1e-5));
        let c = lut.sample([1.0, 1.0, 1.0]);
        assert!(c.iter().all(|v| (v - 1.0).abs() < 1e-5));
        let c = lut.sample([0.5, 0.5, 0.5]);
        assert!(c.iter().all(|v| (v - 0.5).abs() < 1e-4));
    }

    #[test]
    fn rejects_bad_files() {
        assert!(parse_cube_lut("no size here\n0 0 0\n").is_err());
        assert!(parse_cube_lut("LUT_3D_SIZE 2\n0 0 0\n").is_err());
        assert!(parse_cube_lut("LUT_1D_SIZE 2\n0\n1\n").is_err());
    }

    #[test]
    fn bundled_looks_are_valid_33_cube_and_graded() {
        let dir = bundled_lut_dir();
        let names = [
            "clean_natural",
            "kodak_2383_warm",
            "editorial_crisp",
            "matte_neutral",
        ];
        for name in names {
            let path = dir.join(format!("{name}.cube"));
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|_| panic!("missing generated LUT: {}", path.display()));
            let lut = parse_cube_lut(&text)
                .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
            assert_eq!(lut.size, 33, "{name}: wrong size");
            assert_eq!(lut.data.len(), 33 * 33 * 33, "{name}: wrong entry count");
            let diff = max_abs_diff_from_identity(&lut);
            assert!(
                diff > 0.01,
                "{name} is (near-)identity, max diff={diff}"
            );
            // All outputs stay inside the unit cube.
            assert!(
                lut.data.iter().all(|px| px.iter().all(|v| (0.0..=1.0).contains(v))),
                "{name}: values outside 0..1"
            );
            // Off-pivot colors are actually moved by the grade (mid-grey is
            // a deliberate fixed point: contrast pivots and saturation
            // preserve it, so probe warm highlights + cool shadows instead).
            for probe in [[0.8, 0.7, 0.6], [0.2, 0.25, 0.3]] {
                let g = lut.sample(probe);
                let moved = (g[0] - probe[0])
                    .abs()
                    .max((g[1] - probe[1]).abs())
                    .max((g[2] - probe[2]).abs());
                assert!(moved > 1e-3, "{name}: {probe:?} unmoved");
            }
        }
    }
}
