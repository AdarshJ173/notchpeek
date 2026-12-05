//! DeepFilterNet3 enhancement via ort, using the verified
//! `deepfilternet3-{enc,erb,df}.onnx` exports.
//!
//! The front-end below re-implements the official feature pipeline from
//! Rikorose/DeepFilterNet (`libDF`: vorbis-window STFT, 32-band ERB in dB
//! with exponential mean norm, unit-normed low-band complex spectrum) and
//! the `DfNet` combination (ERB mask on all bins, deep filtering on the
//! low 96 bins). Every stage is shape-gated against the probed export
//! layout, and the result passes three plausibility gates (LSNR range,
//! unsaturated mask, output energy); any failure returns `Err` so the
//! caller falls back to nnnoiseless + spectral gate. No silent garbage.

use std::path::Path;

use crate::providers::build_session;

// DeepFilterNet3-48k constants (DeepFilterNet/df/config.py + libDF defaults).
const SR: usize = 48_000;
const FFT_SIZE: usize = 960;
const HOP: usize = 480;
const NB_ERB: usize = 32;
const NB_DF: usize = 96;
const DF_ORDER: usize = 5;
const MIN_NB_FREQS: usize = 2;
/// Exponential norm decay for hop/sr=0.01 s, tau=1 s: exp(−0.01).
const NORM_ALPHA: f32 = 0.990_049_84;

/// ERB scale (libDF `freq2erb`/`erb2freq`).
fn freq2erb(f: f32) -> f32 {
    9.265 * ((f / (24.7 * 9.265)) + 1.0).ln()
}

fn erb2freq(e: f32) -> f32 {
    24.7 * 9.265 * ((e / 9.265).exp() - 1.0)
}

/// Bin counts per ERB band (libDF `erb_fb(48000, 960, 32, 2)`).
pub fn erb_widths() -> Vec<usize> {
    let nyq = SR / 2;
    let freq_width = SR as f32 / FFT_SIZE as f32;
    let erb_low = freq2erb(0.0);
    let erb_high = freq2erb(nyq as f32);
    let step = (erb_high - erb_low) / NB_ERB as f32;
    let mut erb = vec![0usize; NB_ERB];
    let mut prev_freq = 0usize;
    let mut freq_over = 0i32;
    for i in 1..=NB_ERB {
        let f = erb2freq(erb_low + i as f32 * step);
        let fb = (f / freq_width).round() as usize;
        let mut nb = fb as i32 - prev_freq as i32 - freq_over;
        if nb < MIN_NB_FREQS as i32 {
            freq_over = MIN_NB_FREQS as i32 - nb;
            nb = MIN_NB_FREQS as i32;
        } else {
            freq_over = 0;
        }
        erb[i - 1] = nb as usize;
        prev_freq = fb;
    }
    erb[NB_ERB - 1] += 1;
    let sum: usize = erb.iter().sum();
    let want = FFT_SIZE / 2 + 1;
    if sum > want {
        erb[NB_ERB - 1] -= sum - want;
    }
    erb
}

/// Vorbis window (libDF `DFState::new`): w[i] = sin(π/2 · sin²(π·(i+0.5)/N)).
pub fn vorbis_window() -> Vec<f32> {
    let n_h = FFT_SIZE / 2;
    let pi = std::f64::consts::PI;
    (0..FFT_SIZE)
        .map(|i| {
            let sin = (0.5 * pi * (i as f64 + 0.5) / n_h as f64).sin();
            (0.5 * pi * sin * sin).sin() as f32
        })
        .collect()
}

#[derive(Debug, Clone, Copy)]
struct C32 {
    re: f32,
    im: f32,
}

impl C32 {
    fn norm(&self) -> f32 {
        (self.re * self.re + self.im * self.im).sqrt()
    }
}

/// Precomputed DFT twiddles for [`FFT_SIZE`].
struct Dft {
    cos: Vec<Vec<f32>>,
    sin: Vec<Vec<f32>>,
}

impl Dft {
    fn new() -> Self {
        let n = FFT_SIZE;
        let mut cos = vec![vec![0.0f32; n]; n];
        let mut sin = vec![vec![0.0f32; n]; n];
        for k in 0..n {
            for i in 0..n {
                let a = 2.0 * std::f32::consts::PI * k as f32 * i as f32 / n as f32;
                cos[k][i] = a.cos();
                sin[k][i] = a.sin();
            }
        }
        Self { cos, sin }
    }

    fn forward(&self, x: &[f32]) -> Vec<C32> {
        let n = FFT_SIZE;
        (0..n)
            .map(|k| {
                let mut re = 0.0f32;
                let mut im = 0.0f32;
                for (i, v) in x.iter().enumerate().take(n) {
                    re += v * self.cos[k][i];
                    im -= v * self.sin[k][i];
                }
                C32 { re, im }
            })
            .collect()
    }

    fn inverse(&self, x: &[C32]) -> Vec<f32> {
        let n = FFT_SIZE;
        let inv = 1.0 / n as f32;
        (0..n)
            .map(|i| {
                // Real part of (1/N)·Σ X[k]·e^{+iθ}: re·cos − im·sin.
                let mut v = 0.0f32;
                for (k, c) in x.iter().enumerate().take(n) {
                    v += c.re * self.cos[k][i] - c.im * self.sin[k][i];
                }
                v * inv
            })
            .collect()
    }
}

/// Offline STFT/ISTFT pair with the libDF framing (480-sample pre-pad,
/// vorbis window, 50% overlap, WOLA-normalized synthesis).
struct Stft {
    dft: Dft,
    window: Vec<f32>,
}

impl Stft {
    fn new() -> Self {
        Self {
            dft: Dft::new(),
            window: vorbis_window(),
        }
    }

    /// Analyze `input` into `T × 481` complex frames.
    fn analyze(&self, input: &[f32]) -> Vec<Vec<C32>> {
        let mut padded = vec![0.0f32; HOP + input.len() + FFT_SIZE];
        padded[HOP..HOP + input.len()].copy_from_slice(input);
        let mut frames = Vec::new();
        let mut off = 0;
        while off + FFT_SIZE <= padded.len() {
            let mut frame = vec![0.0f32; FFT_SIZE];
            for (i, w) in self.window.iter().enumerate() {
                frame[i] = padded[off + i] * w;
            }
            let mut spec = self.dft.forward(&frame);
            spec.truncate(FFT_SIZE / 2 + 1);
            frames.push(spec);
            off += HOP;
        }
        frames
    }

    /// Invert frames back to time domain (same length convention as input).
    fn synthesize(&self, frames: &[Vec<C32>], out_len: usize) -> Vec<f32> {
        let total = frames.len() * HOP + FFT_SIZE;
        let mut out = vec![0.0f32; total];
        let mut norm = vec![0.0f32; total];
        for (t, spec) in frames.iter().enumerate() {
            let mut full = vec![C32 { re: 0.0, im: 0.0 }; FFT_SIZE];
            full[..FFT_SIZE / 2 + 1].copy_from_slice(&spec[..FFT_SIZE / 2 + 1]);
            // Mirror for a real spectrum.
            for k in 1..FFT_SIZE / 2 {
                full[FFT_SIZE - k] = C32 {
                    re: spec[k].re,
                    im: -spec[k].im,
                };
            }
            let time = self.dft.inverse(&full);
            let off = t * HOP;
            for (i, v) in time.iter().enumerate() {
                out[off + i] += v * self.window[i];
                norm[off + i] += self.window[i] * self.window[i];
            }
        }
        for (o, n) in out.iter_mut().zip(norm.iter()) {
            if *n > 1e-8 {
                *o /= n;
            }
        }
        // Drop the 480-sample algorithmic delay (matches enhance() cropping).
        out[HOP..HOP + out_len].to_vec()
    }
}

/// Running feature normalizer state (mean-norm for ERB, unit-norm for spec).
struct NormState {
    mean: Vec<f32>,
    unit: Vec<f32>,
}

impl NormState {
    fn new() -> Self {
        let mean: Vec<f32> = (0..NB_ERB)
            .map(|i| -60.0 + i as f32 * (-90.0 + 60.0) / (NB_ERB - 1) as f32)
            .collect();
        let unit: Vec<f32> = (0..NB_DF)
            .map(|i| 0.001 + i as f32 * (0.0001 - 0.001) / (NB_DF - 1) as f32)
            .collect();
        Self { mean, unit }
    }

    fn norm_erb(&mut self, band: &mut [f32]) {
        for (x, s) in band.iter_mut().zip(self.mean.iter_mut()) {
            *s = *x * (1.0 - NORM_ALPHA) + *s * NORM_ALPHA;
            *x -= *s;
            *x /= 40.0;
        }
    }

    fn norm_spec(&mut self, spec: &mut [C32]) {
        for (x, s) in spec.iter_mut().zip(self.unit.iter_mut()) {
            *s = x.norm() * (1.0 - NORM_ALPHA) + *s * NORM_ALPHA;
            let g = s.sqrt().max(1e-10);
            x.re /= g;
            x.im /= g;
        }
    }
}

fn check_shape(what: &str, shape: &[i64], want: &[i64]) -> Result<(), String> {
    // `-1` (dynamic) matches anything except a conflicting rank.
    if shape.len() != want.len() {
        return Err(format!(
            "{what}: rank {} != expected {} ({shape:?})",
            shape.len(),
            want.len()
        ));
    }
    for (i, (got, w)) in shape.iter().zip(want.iter()).enumerate() {
        if *w >= 0 && got != w {
            return Err(format!(
                "{what}: dim {i} is {got}, export layout wants {w} ({shape:?})"
            ));
        }
    }
    Ok(())
}

/// Enhance one mono 48 kHz channel with real DeepFilterNet3 sessions.
/// Sessions are loaded, run, and dropped one at a time (VRAM-safe).
pub fn enhance_df3_mono(channel: &[f32], dir: &Path) -> Result<Vec<f32>, String> {
    let stft = Stft::new();
    let widths = erb_widths();
    let frames = stft.analyze(channel);
    let t = frames.len();
    if t == 0 {
        return Err("df3: no frames (input too short)".to_string());
    }

    // --- front-end: ERB dB + exponential mean norm; low-band unit norm ---
    let mut norm = NormState::new();
    let mut feat_erb = vec![0.0f32; t * NB_ERB];
    let mut feat_spec = vec![0.0f32; 2 * t * NB_DF];
    for (ti, spec) in frames.iter().enumerate() {
        // Band energies (mean |X|² per band, like compute_band_corr).
        let mut band = vec![0.0f32; NB_ERB];
        let mut bin = 0usize;
        for (b, w) in widths.iter().enumerate() {
            let mut e = 0.0f32;
            for k in 0..*w {
                let c = spec[bin + k];
                e += c.re * c.re + c.im * c.im;
            }
            band[b] = e / *w as f32;
            bin += *w;
        }
        for v in band.iter_mut() {
            *v = (*v + 1e-10).log10() * 10.0;
        }
        norm.norm_erb(&mut band);
        feat_erb[ti * NB_ERB..(ti + 1) * NB_ERB].copy_from_slice(&band);

        let mut low: Vec<C32> = spec[..NB_DF].to_vec();
        norm.norm_spec(&mut low);
        for (f, c) in low.iter().enumerate() {
            feat_spec[ti * NB_DF + f] = c.re;
            feat_spec[t * NB_DF + ti * NB_DF + f] = c.im;
        }
    }

    // --- encoder ---
    let enc_out = {
        let mut enc = build_session(&dir.join("enc.onnx"))?;
        let erb_t = ort::value::Tensor::from_array(([1usize, 1, t, NB_ERB], feat_erb))
            .map_err(|e| format!("df3 enc erb tensor: {e}"))?;
        let spec_t = ort::value::Tensor::from_array(([1usize, 2, t, NB_DF], feat_spec))
            .map_err(|e| format!("df3 enc spec tensor: {e}"))?;
        let outs = enc
            .run(ort::inputs![erb_t, spec_t])
            .map_err(|e| format!("df3 enc run: {e}"))?;
        let get = |name: &str| -> Result<(Vec<i64>, Vec<f32>), String> {
            let (shape, data) = outs[name]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("df3 enc output {name}: {e}"))?;
            Ok((shape.to_vec(), data.to_vec()))
        };
        let e0 = get("e0")?;
        let e1 = get("e1")?;
        let e2 = get("e2")?;
        let e3 = get("e3")?;
        let emb = get("emb")?;
        let c0 = get("c0")?;
        let lsnr = get("lsnr")?;
        check_shape("enc e0", &e0.0, &[1, 64, -1, 32])?;
        check_shape("enc e1", &e1.0, &[1, 64, -1, 16])?;
        check_shape("enc e2", &e2.0, &[1, 64, -1, 8])?;
        check_shape("enc e3", &e3.0, &[1, 64, -1, 8])?;
        check_shape("enc c0", &c0.0, &[1, 64, -1, 96])?;
        if emb.0.len() != 3 || emb.0[0] != 1 || emb.0[1] as usize != t || emb.0[2] != 512 {
            return Err(format!("df3 enc emb has unexpected shape {:?}", emb.0));
        }
        // LSNR plausibility gate: the net's own local-SNR estimate must be
        // sane for real audio, else our front-end mismatches the export.
        let mean_lsnr: f32 = lsnr.1.iter().sum::<f32>() / lsnr.1.len().max(1) as f32;
        if !mean_lsnr.is_finite() || mean_lsnr < -30.0 || mean_lsnr > 40.0 {
            return Err(format!("df3 lsnr out of range ({mean_lsnr:.1} dB)"));
        }
        (e0, e1, e2, e3, emb, c0)
    }; // enc session dropped here

    let (e0, e1, e2, e3, emb, c0) = enc_out;
    let emb_t = emb.1.len() / 512;
    if emb_t != t {
        return Err(format!("df3 emb time dim {emb_t} != frames {t}"));
    }

    // --- ERB decoder → mask ---
    let mask = {
        let mut dec = build_session(&dir.join("erb_dec.onnx"))?;
        let mk = |shape: Vec<usize>, data: Vec<f32>| {
            ort::value::Tensor::from_array((shape, data))
                .map_err(|e| format!("df3 erb tensor: {e}"))
        };
        let emb_in = mk(vec![1, t, 512], emb.1.clone())?;
        let e3_in = mk(vec![1, 64, t, 8], e3.1.clone())?;
        let e2_in = mk(vec![1, 64, t, 8], e2.1.clone())?;
        let e1_in = mk(vec![1, 64, t, 16], e1.1.clone())?;
        let e0_in = mk(vec![1, 64, t, 32], e0.1.clone())?;
        let outs = dec
            .run(ort::inputs![emb_in, e3_in, e2_in, e1_in, e0_in])
            .map_err(|e| format!("df3 erb_dec run: {e}"))?;
        let (shape, data) = outs["m"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("df3 erb mask: {e}"))?;
        check_shape("erb m", shape, &[-1, 1, -1, 32])?;
        let m: Vec<f32> = data.to_vec();
        // Mask saturation gate: a real mask is rarely all 0/1.
        let inside = m
            .iter()
            .filter(|v| **v > 0.02 && **v < 0.98)
            .count();
        if m.is_empty() || inside * 100 < m.len() {
            return Err("df3 erb mask saturated (front-end mismatch?)".to_string());
        }
        m
    }; // erb_dec dropped here

    // --- DF decoder → complex filter coefficients ---
    let coefs = {
        let mut dec = build_session(&dir.join("df_dec.onnx"))?;
        let emb_in = ort::value::Tensor::from_array((vec![1usize, t, 512], emb.1.clone()))
            .map_err(|e| format!("df3 df emb tensor: {e}"))?;
        let c0_in = ort::value::Tensor::from_array((vec![1usize, 64, t, 96], c0.1.clone()))
            .map_err(|e| format!("df3 df c0 tensor: {e}"))?;
        let outs = dec
            .run(ort::inputs![emb_in, c0_in])
            .map_err(|e| format!("df3 df_dec run: {e}"))?;
        let (shape, data) = outs["coefs"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("df3 df coefs: {e}"))?;
        check_shape("df coefs", shape, &[-1, -1, -1, 10])?;
        if shape.get(1) != Some(&(t as i64)) {
            return Err(format!("df3 coefs time dim {shape:?} != frames {t}"));
        }
        let c: Vec<f32> = data.to_vec();
        if !c.iter().all(|v| v.is_finite()) {
            return Err("df3 coefs non-finite".to_string());
        }
        let mean_abs = c.iter().map(|v| v.abs()).sum::<f32>() / c.len().max(1) as f32;
        if mean_abs > 10.0 {
            return Err(format!("df3 coefs implausible (mean |c|={mean_abs:.1})"));
        }
        c
    }; // df_dec dropped here

    // --- combination: DF on low bins (from the ORIGINAL spec, like the
    // torch forward), ERB mask on all bins ---
    let mut enhanced = frames.clone();
    for (ti, frame) in enhanced.iter_mut().enumerate() {
        // ERB mask via rectangular band broadcast.
        let mut bin = 0usize;
        for (b, w) in widths.iter().enumerate() {
            let g = mask[ti * NB_ERB + b].clamp(0.0, 1.0);
            for k in 0..*w {
                frame[bin + k].re *= g;
                frame[bin + k].im *= g;
            }
            bin += *w;
        }
        // Deep filter low bins: y[t,f] = Σ_i c_i · x[t-4+i, f].
        for f in 0..NB_DF {
            let mut acc_re = 0.0f32;
            let mut acc_im = 0.0f32;
            for i in 0..DF_ORDER {
                let src = ti as i64 - (DF_ORDER - 1) as i64 + i as i64;
                if src < 0 {
                    continue;
                }
                let x = frames[src as usize][f];
                let base = (ti * NB_DF + f) * 2 * DF_ORDER + i * 2;
                let cr = coefs[base];
                let ci = coefs[base + 1];
                acc_re += cr * x.re - ci * x.im;
                acc_im += cr * x.im + ci * x.re;
            }
            frame[f] = C32 {
                re: acc_re,
                im: acc_im,
            };
        }
    }

    let out = stft.synthesize(&enhanced, channel.len());
    // Energy sanity gate: enhancement must not explode or mute.
    let in_rms = (channel.iter().map(|s| s * s).sum::<f32>() / channel.len().max(1) as f32).sqrt();
    let out_rms =
        (out.iter().map(|s| s * s).sum::<f32>() / out.len().max(1) as f32).sqrt();
    if !out.iter().all(|s| s.is_finite()) {
        return Err("df3 output non-finite".to_string());
    }
    if in_rms > 1e-7 {
        let ratio = out_rms / in_rms;
        if !(0.01..=4.0).contains(&ratio) {
            return Err(format!("df3 energy implausible (ratio {ratio:.2})"));
        }
    }
    Ok(out)
}

/// Enhance stereo with one DF3 pass per channel.
pub fn enhance_df3_stereo(
    left: &[f32],
    right: &[f32],
    dir: &Path,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let l = enhance_df3_mono(left, dir)?;
    let r = enhance_df3_mono(right, dir)?;
    Ok((l, r))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erb_widths_cover_all_bins() {
        let w = erb_widths();
        assert_eq!(w.len(), NB_ERB);
        assert_eq!(w.iter().sum::<usize>(), FFT_SIZE / 2 + 1);
        assert!(w.iter().all(|b| *b >= MIN_NB_FREQS));
    }

    #[test]
    fn vorbis_window_meets_princen_bradley() {
        let w = vorbis_window();
        assert_eq!(w.len(), FFT_SIZE);
        for i in 0..HOP {
            let s = w[i] * w[i] + w[i + HOP] * w[i + HOP];
            assert!((s - 1.0).abs() < 1e-5, "PB violated at {i}: {s}");
        }
    }

    #[test]
    fn stft_roundtrip_is_identity() {
        let stft = Stft::new();
        // Deterministic multi-tone signal, 1 s.
        let input: Vec<f32> = (0..48_000)
            .map(|i| {
                let t = i as f32 / 48_000.0;
                0.3 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.2 * (2.0 * std::f32::consts::PI * 1234.0 * t).sin()
            })
            .collect();
        let frames = stft.analyze(&input);
        assert!(!frames.is_empty());
        let back = stft.synthesize(&frames, input.len());
        assert_eq!(back.len(), input.len());
        let mut max_err = 0.0f32;
        for (a, b) in input.iter().zip(back.iter()) {
            // Skip the padded edges (first/last hop carry the delay crop).
            max_err = max_err.max((a - b).abs());
        }
        assert!(max_err < 2e-3, "STFT roundtrip error {max_err}");
    }

    /// Runs the REAL DF3 stack when `LENSPECK_DF3_DIR`... (see below).
    /// Otherwise passes trivially so CI stays hermetic.
    #[test]
    fn df3_enhances_noisy_speech_when_models_present() {
        let dir = match std::env::var("LENSPECK_DF3_DIR")
            .or_else(|_| std::env::var("LENSPEAK_DF3_DIR"))
        {
            Ok(d) => d,
            Err(_) => return,
        };
        // 3 s of noisy harmonic speech.
        let mut rng = 0xDF3u64;
        let input: Vec<f32> = (0..144_000)
            .map(|i| {
                let t = i as f32 / 48_000.0;
                let mut v = 0.0f32;
                for k in 1..=6 {
                    v += (0.5 / k as f32)
                        * (2.0 * std::f32::consts::PI * 130.0 * k as f32 * t).sin();
                }
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let n = ((rng >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
                (v * 0.25 + n * 0.05).clamp(-1.0, 1.0)
            })
            .collect();
        let t0 = std::time::Instant::now();
        let out = enhance_df3_mono(&input, Path::new(&dir)).expect("df3 must run on real models");
        eprintln!("df3 3 s mono took {:?}", t0.elapsed());
        assert_eq!(out.len(), input.len());
        assert!(out.iter().all(|s| s.is_finite()));
        // High-band noise must drop while the voiced tone survives.
        fn band_energy(x: &[f32], f0: f32, f1: f32) -> f64 {
            let stft = Stft::new();
            let frames = stft.analyze(x);
            let mut e = 0.0f64;
            let mut n = 0u64;
            for fr in &frames {
                for (k, c) in fr.iter().enumerate() {
                    let f = k as f32 * 50.0;
                    if f >= f0 && f < f1 {
                        e += (c.re * c.re + c.im * c.im) as f64;
                        n += 1;
                    }
                }
            }
            e / n.max(1) as f64
        }
        let noise_before = band_energy(&input, 8000.0, 12000.0);
        let noise_after = band_energy(&out, 8000.0, 12000.0);
        let reduction = 10.0 * (noise_before / noise_after.max(1e-12)).log10();
        eprintln!("df3 high-band noise reduction: {reduction:.1} dB");
        assert!(reduction > 3.0, "df3 removed too little noise: {reduction:.1} dB");
    }
}
