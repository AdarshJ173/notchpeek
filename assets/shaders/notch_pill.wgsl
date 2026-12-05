// Lenspeak notch pill: bezel-merged overlay at top-center, flush with y = 0.
//
// Shape: full-width box from y=0 down, square top corners (flush against the
// bezel), rounded BOTTOM corners only (radius u_radius, 20..=26px).
// Fill: opaque #000 inside, transparent outside (premultiplied alpha out).
// Extras: radial voice-reactive glow near the bottom center
// (u_voice_energy * u_glow_color), a 24px top fade mask so the pill melts into
// the bezel, and a subtle bottom vignette for depth.

struct PillUniforms {
    resolution: vec2<f32>, // pill size in physical pixels
    radius: f32,           // bottom corner radius, px
    voice_energy: f32,     // 0..1 smoothed mic RMS envelope
    glow_color: vec3<f32>, // sRGB glow tint (amber / blue / black when off)
    top_fade_px: f32,      // 24px top fade mask
    time_s: f32,           // compositor clock, reserved for shimmer
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0)
var<uniform> u: PillUniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) px: vec2<f32>, // pixel coords, y = 0 at TOP
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var ndc = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = ndc[vi];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.px = vec2<f32>(
        (p.x * 0.5 + 0.5) * u.resolution.x,
        (0.5 - p.y * 0.5) * u.resolution.y,
    );
    return out;
}

// Signed distance to the rounded-bottom pill. Negative inside.
fn pill_sdf(px: f32, py: f32, w: f32, h: f32, r: f32) -> f32 {
    // Corner arc frame: corner centers sit r px in from the sides and r px
    // up from the bottom edge.
    let q = vec2<f32>(abs(px - 0.5 * w) - (0.5 * w - r), py - (h - r));
    let corner = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
    // Straight-wall region (top edge flush, sides vertical).
    let straight = max(abs(px - 0.5 * w) - 0.5 * w, max(-py, py - h));
    return select(straight, corner, q.y > 0.0);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let w = u.resolution.x;
    let h = u.resolution.y;
    let r = clamp(u.radius, 20.0, 26.0);
    let d = pill_sdf(in.px.x, in.px.y, w, h, r);

    // 1px analytic anti-aliasing on the SDF edge.
    let aa = fwidth(d) + 1e-4;
    let inside = 1.0 - smoothstep(-aa, aa, d);
    if (inside <= 0.001) {
        discard;
    }

    // Base fill: pure black.
    var col = vec3<f32>(0.0, 0.0, 0.0);

    // Radial voice glow near bottom center, breathing slightly with time.
    let glow_center = vec2<f32>(0.5 * w, h - 6.0);
    let gd = length(in.px - glow_center);
    let sigma = 0.42 * h + 18.0;
    var glow = exp(-(gd * gd) / (2.0 * sigma * sigma));
    glow *= 0.75 + 0.25 * sin(u.time_s * 2.2);
    col += u.glow_color * glow * clamp(u.voice_energy, 0.0, 1.0);

    // Subtle bottom vignette for depth (darkens an already-black pill edge
    // against bright content behind it via the alpha edge only when glowing).
    let vig = smoothstep(h - 30.0, h, in.px.y);
    col *= 1.0 - 0.22 * vig * clamp(u.voice_energy + 0.25, 0.0, 1.0);

    // 24px top fade mask: melts the pill into the bezel at y = 0.
    var alpha = inside * smoothstep(0.0, u.top_fade_px, in.px.y);

    // Premultiplied alpha out.
    return vec4<f32>(col * alpha, alpha);
}
