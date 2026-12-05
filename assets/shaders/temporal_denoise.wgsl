// Pass 1: edge-aware spatial + temporal (EMA) denoise.
//
// Inputs:
//   binding(0) curr  : current noisy frame (rgba8, read)
//   binding(1) prev  : previous denoised frame (rgba8, read)
//   binding(2) out   : denoised result (rgba8, write)
//   binding(3) params: DenoiseParams (uniform)
//
// Algorithm per pixel:
//   1. 3x3 luma-bilateral spatial prefilter (edge preserving).
//   2. Temporal EMA against `prev`, gated by frame difference so motion
//      and sharp changes blend less (avoids ghosting).
//   3. Optional low-light boost: raises the temporal blend cap on dark
//      pixels when the caller measured mean luma < 0.35 (the Zero-DCE++
//      gate lives on the CPU side; see cinema-master pipeline).
//
// Alpha channel passes through from `curr` untouched.

struct DenoiseParams {
    width: u32,
    height: u32,
    temporal_strength: f32,
    spatial_sigma: f32,
    motion_sensitivity: f32,
    low_light_boost: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var curr: texture_storage_2d<rgba8unorm, read>;
@group(0) @binding(1) var prev: texture_storage_2d<rgba8unorm, read>;
@group(0) @binding(2) var out_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var<uniform> params: DenoiseParams;

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let xy = vec2<i32>(gid.xy);
    let center = textureLoad(curr, xy);
    let center_luma = luma(center.rgb);

    // 3x3 luma-bilateral spatial prefilter.
    var acc = vec3<f32>(0.0);
    var wsum = 0.0;
    let sigma2 = 2.0 * params.spatial_sigma * params.spatial_sigma;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let p = vec2<i32>(
                clamp(xy.x + dx, 0, i32(params.width) - 1),
                clamp(xy.y + dy, 0, i32(params.height) - 1),
            );
            let s = textureLoad(curr, p);
            let dl = luma(s.rgb) - center_luma;
            let w = exp(-(dl * dl) / max(sigma2, 1e-6));
            acc += s.rgb * w;
            wsum += w;
        }
    }
    let spatial = acc / max(wsum, 1e-6);

    // Temporal EMA gated by change vs the previous denoised frame.
    let prev_px = textureLoad(prev, xy);
    let diff = luma(spatial) - luma(prev_px.rgb);
    let motion_gate = exp(-diff * diff * params.motion_sensitivity);
    var alpha = params.temporal_strength * motion_gate;
    if (params.low_light_boost > 0.5 && center_luma < 0.35) {
        alpha = max(alpha, 0.85 * motion_gate + 0.1);
    }
    alpha = clamp(alpha, 0.0, 0.92);

    let rgb = mix(spatial, prev_px.rgb, alpha);
    textureStore(out_tex, xy, vec4<f32>(rgb, center.a));
}
