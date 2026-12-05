// Pass 5: film finish — ACES approximation, trilinear 3D LUT, vignette,
// deterministic grain.
//
// Inputs:
//   binding(0) color : input frame (rgba8, read)
//   binding(1) out   : finished frame (rgba8, write, alpha forced to 1)
//   binding(2) lut   : LUT table, `lut_size^3` vec4<f32> entries in
//                     R-fastest, then G, then B order (storage, read)
//   binding(3) params: FinishParams (uniform)
//
// Order: ACES fit (display-referred approximation) -> LUT -> vignette ->
// grain. Grain is a hash of (pixel, frame_seed): identical seeds give
// bit-identical output, which the M5 determinism test relies on.

struct FinishParams {
    width: u32,
    height: u32,
    lut_size: u32,
    grain_amount: f32,
    frame_seed: u32,
    vignette: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var color_tex: texture_storage_2d<rgba8unorm, read>;
@group(0) @binding(1) var out_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<storage, read> lut: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> params: FinishParams;

// Narkowicz ACES filmic fit, clamped to the unit cube.
fn aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn lut_at(r: u32, g: u32, b: u32) -> vec3<f32> {
    let n = params.lut_size;
    return lut[(b * n + g) * n + r].rgb;
}

fn apply_lut(c: vec3<f32>) -> vec3<f32> {
    let n = f32(params.lut_size);
    let p = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)) * (n - 1.0);
    let i0 = vec3<u32>(vec3<i32>(floor(p)));
    let f = fract(p);
    let i1 = min(i0 + vec3<u32>(1u), vec3<u32>(params.lut_size - 1u));
    let c000 = lut_at(i0.x, i0.y, i0.z);
    let c100 = lut_at(i1.x, i0.y, i0.z);
    let c010 = lut_at(i0.x, i1.y, i0.z);
    let c110 = lut_at(i1.x, i1.y, i0.z);
    let c001 = lut_at(i0.x, i0.y, i1.z);
    let c101 = lut_at(i1.x, i0.y, i1.z);
    let c011 = lut_at(i0.x, i1.y, i1.z);
    let c111 = lut_at(i1.x, i1.y, i1.z);
    let c00 = mix(c000, c100, f.x);
    let c10 = mix(c010, c110, f.x);
    let c01 = mix(c001, c101, f.x);
    let c11 = mix(c011, c111, f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

// Integer hash -> uniform [0,1). Deterministic in pixel + frame seed.
fn hash12(x: u32, y: u32, seed: u32) -> f32 {
    var h = x * 374761393u + y * 668265263u + seed * 974634211u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return f32(h) / 4294967295.0;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let xy = vec2<i32>(gid.xy);
    var c = textureLoad(color_tex, xy).rgb;

    c = aces(c);
    c = apply_lut(c);

    // Vignette: darken by squared distance from center.
    if (params.vignette > 0.0) {
        let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(f32(params.width), f32(params.height));
        let d = distance(uv, vec2<f32>(0.5, 0.5));
        c *= 1.0 - params.vignette * d * d * 2.0;
    }

    // Deterministic grain, uniform in [-amount, +amount].
    if (params.grain_amount > 0.0) {
        let n = hash12(gid.x, gid.y, params.frame_seed) * 2.0 - 1.0;
        c += vec3<f32>(n * params.grain_amount);
    }

    textureStore(out_tex, xy, vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}
