// preview_grade.wgsl — M4 live-viewport grade.
//
// Pipeline per pixel:
//   1. Decode the input frame (RGB / NV12 / YUYV) to linear-ish RGB.
//   2. 5x5 edge-preserving bilateral denoise (spatial sigma 1.5, range sigma 0.15 on luma).
//   3. Exposure multiply + white balance (Kelvin + green/magenta tint).
//   4. Trilinear 3D LUT (hardware-filtered), blended by u_lut_strength.
//   5. ACES filmic (Narkowicz fit) + 2.2 gamma for the viewport/egui texture.
//
// Output texture format is Rgba8Unorm (egui native textures require the
// non-sRGB variant), so gamma is encoded here explicitly.

struct GradeUniforms {
    // 0 = RGB, 1 = NV12, 2 = YUYV packed as Rgba8 (x/2, y).
    u_mode: u32,
    u_exposure: f32,
    u_temp_kelvin: f32,
    // Small green(+)/magenta(-) trim, typically -0.2..0.2.
    u_tint: f32,
    // 0 = bypass LUT, 1 = full look.
    u_lut_strength: f32,
    u_width: u32,
    u_height: u32,
    u_pad: u32,
};

@group(0) @binding(0) var<uniform> u: GradeUniforms;
@group(0) @binding(1) var rgb_tex: texture_2d<f32>;
@group(0) @binding(2) var y_tex: texture_2d<f32>;
@group(0) @binding(3) var uv_tex: texture_2d<f32>;
@group(0) @binding(4) var yuyv_tex: texture_2d<f32>;
@group(0) @binding(5) var lut_tex: texture_3d<f32>;
@group(0) @binding(6) var lut_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    // Fullscreen triangle.
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(positions[idx], 0.0, 1.0);
    // Clip-space +y is the top of the target; image row 0 is the top row.
    let p = positions[idx];
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

// BT.601 full-range YUV -> RGB, matching the CPU converters in decode.rs.
fn yuv_to_rgb(y: f32, u: f32, v: f32) -> vec3<f32> {
    let uu = u - 0.5;
    let vv = v - 0.5;
    return vec3<f32>(
        y + 1.402 * vv,
        y - 0.344136 * uu - 0.714136 * vv,
        y + 1.772 * uu,
    );
}

fn load_input(coord: vec2<i32>) -> vec3<f32> {
    let c = clamp(coord, vec2<i32>(0, 0), vec2<i32>(i32(u.u_width) - 1, i32(u.u_height) - 1));
    if (u.u_mode == 1u) {
        let y = textureLoad(y_tex, c, 0).r;
        let half_c = vec2<i32>(c.x / 2, c.y / 2);
        let uv = textureLoad(uv_tex, half_c, 0).rg;
        return yuv_to_rgb(y, uv.x, uv.y);
    } else if (u.u_mode == 2u) {
        let packed = textureLoad(yuyv_tex, vec2<i32>(c.x / 2, c.y), 0);
        if ((c.x & 1) == 0) {
            return yuv_to_rgb(packed.r, packed.g, packed.a);
        } else {
            return yuv_to_rgb(packed.b, packed.g, packed.a);
        }
    }
    return textureLoad(rgb_tex, c, 0).rgb;
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

// Tanner Helland's correlated-temperature approximation.
fn kelvin_to_rgb(temp: f32) -> vec3<f32> {
    let t = clamp(temp, 1000.0, 12000.0) / 100.0;
    var r: f32;
    var g: f32;
    var b: f32;
    if (t <= 66.0) {
        r = 255.0;
    } else {
        r = 329.698727446 * pow(t - 60.0, -0.1332047592);
    }
    if (t <= 66.0) {
        g = 99.4708025861 * log(t) - 161.1195681661;
    } else {
        g = 288.1221695283 * pow(t - 60.0, -0.0755148492);
    }
    if (t >= 66.0) {
        b = 255.0;
    } else if (t <= 19.0) {
        b = 0.0;
    } else {
        b = 138.5177312231 * log(t - 10.0) - 305.0447927307;
    }
    return clamp(vec3<f32>(r, g, b) / 255.0, vec3<f32>(0.001), vec3<f32>(1.0));
}

// Narkowicz ACES filmic fit.
fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = x * (2.51 * x + vec3<f32>(0.03));
    let b = x * (2.43 * x + vec3<f32>(0.59)) + vec3<f32>(0.14);
    return clamp(a / b, vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.uv * vec2<f32>(f32(u.u_width), f32(u.u_height)));

    // 5x5 edge-preserving bilateral on the decoded RGB.
    let center = load_input(px);
    let center_luma = luma(center);
    var acc = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let tap = load_input(px + vec2<i32>(dx, dy));
            let dl = luma(tap) - center_luma;
            let ws = exp(-f32(dx * dx + dy * dy) / 4.5);
            let wr = exp(-(dl * dl) / 0.045);
            let w = ws * wr;
            acc += tap * w;
            wsum += w;
        }
    }
    var color = acc / max(wsum, 1e-6);

    // Exposure + white balance (gains normalized so 6500K + tint 0 = unity).
    let ref_white = kelvin_to_rgb(6500.0);
    var gains = kelvin_to_rgb(u.u_temp_kelvin) / ref_white;
    gains.g *= 1.0 + u.u_tint;
    color *= u.u_exposure * gains;

    // Trilinear 3D LUT, blended by strength.
    let lut_size = f32(textureDimensions(lut_tex).x);
    let lut_uv = color * (lut_size - 1.0) / lut_size + 0.5 / lut_size;
    let graded = textureSample(lut_tex, lut_sampler, clamp(lut_uv, vec3<f32>(0.0), vec3<f32>(1.0))).rgb;
    color = mix(color, graded, clamp(u.u_lut_strength, 0.0, 1.0));

    // ACES + gamma for the viewport texture.
    color = aces_filmic(max(color, vec3<f32>(0.0)));
    color = pow(max(color, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
    return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
