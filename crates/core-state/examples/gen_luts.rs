//! M1 LUT generator: writes 4 real, graded 33x33x33 `.cube` LUTs into
//! `assets/luts/`. Run with:
//! `cargo run -p core-state --example gen_luts`
//!
//! These are NOT identity LUTs: each applies genuine cinema colour math
//! (contrast S-curves, saturation, warm/cool balance shifts, lifted blacks,
//! highlight roll-off). A unit test in `camera-engine` parses the outputs and
//! checks size 33^3 plus a minimum distance from identity.

use std::fmt::Write as _;
use std::path::PathBuf;

const SIZE: usize = 33;
const N: usize = SIZE * SIZE * SIZE;

fn clamp01(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

fn sstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn luma(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// Saturation around luma: sat=1 identity, >1 punchier, <1 muted.
fn saturate(r: f32, g: f32, b: f32, sat: f32) -> (f32, f32, f32) {
    let l = luma(r, g, b);
    (
        l + (r - l) * sat,
        l + (g - l) * sat,
        l + (b - l) * sat,
    )
}

/// Blend each channel toward its smoothstep S-curve by `amount`.
fn s_curve(r: f32, g: f32, b: f32, amount: f32) -> (f32, f32, f32) {
    let m = |c: f32| c + (sstep(0.0, 1.0, c) - c) * amount;
    (m(r), m(g), m(b))
}

type Grade = fn(f32, f32, f32) -> (f32, f32, f32);

/// Clean Natural: gentle contrast, touch of saturation, whisper of warmth.
fn clean_natural(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let (r, g, b) = s_curve(r, g, b, 0.18);
    let (r, g, b) = saturate(r, g, b, 1.08);
    (clamp01(r * 1.008), clamp01(g), clamp01(b * 0.992))
}

/// Kodak 2383 Warm: print-film S-curve, warm highlights, teal-lifted shadows.
fn kodak_2383_warm(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let (mut r, mut g, mut b) = s_curve(r, g, b, 0.38);
    let l = luma(r, g, b);
    // Warm highlights.
    let hl = sstep(0.55, 1.0, l);
    r += 0.045 * hl;
    g -= 0.010 * hl;
    b -= 0.050 * hl;
    // Slightly teal-lifted shadows.
    let sh = 1.0 - sstep(0.0, 0.5, l);
    r -= 0.028 * sh;
    g += 0.022 * sh;
    b += 0.038 * sh;
    let (r, g, b) = saturate(r, g, b, 1.10);
    (clamp01(r), clamp01(g), clamp01(b))
}

/// Editorial Crisp: higher contrast, cooler neutral, crisp saturation.
fn editorial_crisp(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let (mut r, g, mut b) = s_curve(r, g, b, 0.50);
    r -= 0.018;
    b += 0.024;
    let _ = g;
    let (r, g, b) = saturate(r, g, b, 1.14);
    (clamp01(r), clamp01(g), clamp01(b))
}

/// Matte Neutral: lifted blacks, rolled-off highlights, muted saturation.
fn matte_neutral(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    // Lift blacks ~+0.045, compress whites to ~0.905.
    let lift = |c: f32| c * 0.86 + 0.045 * (1.0 - c);
    let (mut r, mut g, mut b) = (lift(r), lift(g), lift(b));
    // Soft highlight roll-off.
    let roll = |c: f32| {
        let t = sstep(0.75, 1.0, c);
        c - 0.05 * t * t
    };
    r = roll(r);
    g = roll(g);
    b = roll(b);
    let (r, g, b) = saturate(r, g, b, 0.90);
    (clamp01(r), clamp01(g), clamp01(b))
}

const LOOKS: &[(&str, &str, Grade)] = &[
    (
        "clean_natural",
        "Lenspeak Clean Natural — gentle contrast, neutral-warm",
        clean_natural,
    ),
    (
        "kodak_2383_warm",
        "Lenspeak Kodak 2383 Warm — print-film S-curve, warm highlights, teal shadows",
        kodak_2383_warm,
    ),
    (
        "editorial_crisp",
        "Lenspeak Editorial Crisp — higher contrast, cooler neutral",
        editorial_crisp,
    ),
    (
        "matte_neutral",
        "Lenspeak Matte Neutral — lifted blacks, rolled highlights",
        matte_neutral,
    ),
];

fn render_lut(grade: Grade) -> Vec<[f32; 3]> {
    let mut out = Vec::with_capacity(N);
    // .cube order: red varies fastest, then green, then blue.
    for bi in 0..SIZE {
        for gi in 0..SIZE {
            for ri in 0..SIZE {
                let r = ri as f32 / (SIZE - 1) as f32;
                let g = gi as f32 / (SIZE - 1) as f32;
                let b = bi as f32 / (SIZE - 1) as f32;
                let (r, g, b) = grade(r, g, b);
                out.push([r, g, b]);
            }
        }
    }
    out
}

fn max_diff_from_identity(data: &[[f32; 3]]) -> f32 {
    let mut max = 0.0f32;
    for (i, px) in data.iter().enumerate() {
        let ri = i % SIZE;
        let gi = (i / SIZE) % SIZE;
        let bi = i / (SIZE * SIZE);
        let (er, eg, eb) = (
            ri as f32 / (SIZE - 1) as f32,
            gi as f32 / (SIZE - 1) as f32,
            bi as f32 / (SIZE - 1) as f32,
        );
        max = max.max((px[0] - er).abs()).max((px[1] - eg).abs()).max((px[2] - eb).abs());
    }
    max
}

fn main() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out_dir = manifest.join("../../assets/luts");
    let out_dir = out_dir
        .canonicalize()
        .unwrap_or_else(|_| manifest.join("../../assets/luts"));
    std::fs::create_dir_all(&out_dir).expect("create assets/luts");

    for (name, title, grade) in LOOKS {
        let data = render_lut(*grade);
        assert_eq!(data.len(), N);
        let diff = max_diff_from_identity(&data);
        assert!(
            diff > 0.01,
            "look {name} is (near-)identity, diff={diff}"
        );
        let mut text = String::with_capacity(N * 24 + 128);
        let _ = writeln!(text, "TITLE \"{title}\"");
        text.push_str("LUT_3D_SIZE 33\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n");
        for px in &data {
            let _ = writeln!(text, "{:.6} {:.6} {:.6}", px[0], px[1], px[2]);
        }
        let path = out_dir.join(format!("{name}.cube"));
        std::fs::write(&path, text).expect("write .cube");
        println!(
            "wrote {} ({} entries, max|Δidentity|={:.4})",
            path.display(),
            N,
            diff
        );
    }
}
