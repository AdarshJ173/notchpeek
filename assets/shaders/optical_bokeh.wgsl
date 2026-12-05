// Pass 2: depth-driven optical bokeh (background blur, sharp subject).
//
// Inputs:
//   binding(0) color : graded frame (rgba8, read)
//   binding(1) depth : per-pixel depth packed in R (0 = near, 1 = far)
//   binding(2) out   : composited result (rgba8, write, alpha forced to 1)
//   binding(3) params: BokehParams (uniform)
//
// Circle of confusion grows with |depth - focus_depth| outside the
// in-focus slab `focus_range`. Inside the slab the pixel is an exact copy,
// so a depth-locked subject (e.g. alpha=1 portrait mask at focus depth)
// stays tack sharp. The gather uses a fixed 17-tap disc kernel scaled by
// the per-pixel CoC radius (0 taps when coc < 0.5 px).

struct BokehParams {
    width: u32,
    height: u32,
    focus_depth: f32,
    focus_range: f32,
    max_coc: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var color_tex: texture_storage_2d<rgba8unorm, read>;
@group(0) @binding(1) var depth_tex: texture_storage_2d<rgba8unorm, read>;
@group(0) @binding(2) var out_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var<uniform> params: BokehParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let xy = vec2<i32>(gid.xy);
    let center = textureLoad(color_tex, xy);
    let depth = textureLoad(depth_tex, xy).r;

    let dist = abs(depth - params.focus_depth);
    let coc = clamp(
        (dist - params.focus_range) / max(1.0 - params.focus_range, 1e-3),
        0.0,
        1.0,
    ) * params.max_coc;

    // In-focus slab: exact copy, subject stays sharp.
    if (coc < 0.5) {
        textureStore(out_tex, xy, vec4<f32>(center.rgb, 1.0));
        return;
    }

    // 17-tap disc gather (center + 16 ring taps on two radii).
    // CoC is expressed in pixels, so offsets need no aspect correction.
    var acc = center.rgb;
    var wsum = 1.0;
    for (var k = 0; k < 16; k++) {
        let fi = f32(k);
        let ang = fi * 0.3926991; // pi/8: 16 taps around the disc
        let rad = mix(0.45, 1.0, step(0.5, fract(fi * 0.5)));
        let off = vec2<f32>(cos(ang), sin(ang)) * (rad * coc);
        let p = vec2<i32>(
            clamp(i32(f32(xy.x) + off.x), 0, i32(params.width) - 1),
            clamp(i32(f32(xy.y) + off.y), 0, i32(params.height) - 1),
        );
        // Drop the unused aspect locals: square-pixel offsets are exact
        // here because CoC is expressed in pixels. (w/h kept for the
        // caller-side scale contract, ignored by value.)
        acc += textureLoad(color_tex, p).rgb;
        wsum += 1.0;
    }
    textureStore(out_tex, xy, vec4<f32>(acc / wsum, 1.0));
}
