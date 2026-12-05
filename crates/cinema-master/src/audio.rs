//! Audio mastering chain: 80 Hz Butterworth HPF, peaking EQ (+2 dB @ 3.5 kHz,
//! −1.5 dB @ 280 Hz), soft-knee compressor, denoise (DeepFilterNet3 via ort
//! when its models are present, else nnnoiseless + spectral gate), and EBU
//! R128 normalization to −14 LUFS / −1 dBTP.
//!
//! The chain is 48 kHz only (the recorder's native rate); anything else is a
//! clean error, never a silent resample.

use biquad::{Biquad, Coefficients, DirectForm2Transposed, Hertz, Type};

/// 80 Hz high-pass (Butterworth, 12 dB/oct) at `sample_rate`, matching the
/// mastering chain's first stage (M5 applies it to every buffer).
pub fn highpass_80hz(
    sample_rate: f32,
) -> Result<DirectForm2Transposed<f32>, String> {
    let fs = Hertz::<f32>::from_hz(sample_rate).map_err(|e| format!("biquad fs: {e:?}"))?;
    let f0 = Hertz::<f32>::from_hz(80.0_f32).map_err(|e| format!("biquad f0: {e:?}"))?;
    let coeffs = Coefficients::<f32>::from_params(Type::HighPass, fs, f0, biquad::Q_BUTTERWORTH_F32)
        .map_err(|e| format!("biquad coeffs: {e:?}"))?;
    Ok(DirectForm2Transposed::<f32>::new(coeffs))
}

/// Peaking EQ section: `gain_db` at `freq` Hz with quality factor `q`.
pub fn peaking_eq(
    sample_rate: f32,
    freq: f32,
    gain_db: f32,
    q: f32,
) -> Result<DirectForm2Transposed<f32>, String> {
    let fs = Hertz::<f32>::from_hz(sample_rate).map_err(|e| format!("biquad fs: {e:?}"))?;
    let f0 = Hertz::<f32>::from_hz(freq).map_err(|e| format!("biquad f0: {e:?}"))?;
    let coeffs = Coefficients::<f32>::from_params(Type::PeakingEQ(gain_db), fs, f0, q)
        .map_err(|e| format!("peaking {freq}Hz {gain_db}dB: {e:?}"))?;
    Ok(DirectForm2Transposed::<f32>::new(coeffs))
}

/// EBU R128 meter for stereo 48 kHz mastering to −14 LUFS.
pub fn meter_48k_stereo() -> Result<ebur128::EbuR128, String> {
    ebur128::EbuR128::new(2, 48_000, ebur128::Mode::all())
        .map_err(|e| format!("ebur128 init: {e}"))
}

/// Fresh nnnoiseless denoise state (48 kHz, 10 ms / 480-sample frames).
pub fn denoise_state() -> Box<nnnoiseless::DenoiseState<'static>> {
    nnnoiseless::DenoiseState::new()
}

/// Run one 480-sample silence frame through the denoiser (smoke check that
/// the bundled rnnoise works; output must stay finite and near-silent).
/// Note: rnnoise expects 16-bit-scale floats, so silence (all zeros) is used.
pub fn denoise_silence_frame(state: &mut nnnoiseless::DenoiseState<'_>) -> [f32; 480] {
    let input = [0.0f32; 480];
    let mut output = [0.0f32; 480];
    state.process_frame(&mut output, &input);
    output
}

/// RMS of a mono buffer, as dBFS (−inf for digital silence).
pub fn rms_dbfs(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return f32::NEG_INFINITY;
    }
    let mean_sq = samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32;
    if mean_sq <= 0.0 {
        return f32::NEG_INFINITY;
    }
    10.0 * mean_sq.log10()
}

pub fn db_to_linear(db: f32) -> f32 {
    10.0f32.powf(db / 20.0)
}

/// Soft-knee compressor: threshold −18 dBFS, ratio 3:1, 10 ms attack,
/// 120 ms release, 6 dB knee. One instance per channel.
pub struct SoftKneeCompressor {
    thresh_db: f32,
    ratio: f32,
    knee_db: f32,
    attack_coef: f32,
    release_coef: f32,
    env_db: f32,
}

impl SoftKneeCompressor {
    pub fn mastering_3to1_18dbfs(sample_rate: f32) -> Self {
        let attack_coef = (-1.0 / (0.010 * sample_rate)).exp();
        let release_coef = (-1.0 / (0.120 * sample_rate)).exp();
        Self {
            thresh_db: -18.0,
            ratio: 3.0,
            knee_db: 6.0,
            attack_coef,
            release_coef,
            env_db: -120.0,
        }
    }

    fn gain_reduction_db(&self, level_db: f32) -> f32 {
        let t = self.thresh_db;
        let k = self.knee_db;
        if level_db < t - k / 2.0 {
            0.0
        } else if level_db < t + k / 2.0 {
            let x = level_db - t + k / 2.0;
            (1.0 / self.ratio - 1.0) * x * x / (2.0 * k)
        } else {
            (level_db - t) * (1.0 / self.ratio - 1.0)
        }
    }

    pub fn process(&mut self, x: f32) -> f32 {
        let level_db = 20.0 * x.abs().max(1e-9).log10();
        let coef = if level_db > self.env_db {
            self.attack_coef
        } else {
            self.release_coef
        };
        self.env_db = coef * self.env_db + (1.0 - coef) * level_db;
        let gr = self.gain_reduction_db(self.env_db);
        x * db_to_linear(gr)
    }

    pub fn reset(&mut self) {
        self.env_db = -120.0;
    }
}

/// Denoise one mono 48 kHz channel with nnnoiseless (16-bit-scale I/O).
/// Handles arbitrary lengths; the tail is processed with zero-padding and
/// truncated back.
pub fn nn_denoise_channel(samples: &[f32]) -> Vec<f32> {
    let mut state = denoise_state();
    let mut out = Vec::with_capacity(samples.len());
    let mut frame_in = [0.0f32; 480];
    let mut frame_out = [0.0f32; 480];
    for chunk in samples.chunks(480) {
        frame_in.fill(0.0);
        for (dst, src) in frame_in.iter_mut().zip(chunk.iter()) {
            *dst = (src * 32768.0).clamp(-32768.0, 32767.0);
        }
        state.process_frame(&mut frame_out, &frame_in);
        for v in frame_out.iter().take(chunk.len()) {
            out.push((v / 32768.0).clamp(-1.0, 1.0));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Spectral gate (broadband-noise suppressor behind nnnoiseless).
// ---------------------------------------------------------------------------

const GATE_FFT: usize = 256;
const GATE_HOP: usize = 128;

/// Iterative radix-2 FFT, in place. `re`/`im` must have power-of-two length.
fn fft(re: &mut [f32], im: &mut [f32], invert: bool) {
    let n = re.len();
    debug_assert_eq!(im.len(), n);
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = 2.0 * std::f32::consts::PI / len as f32 * if invert { -1.0 } else { 1.0 };
        let (sin, cos) = ang.sin_cos();
        let half = len / 2;
        let mut i = 0;
        while i < n {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let t = w_re * cos - w_im * sin;
                w_im = w_re * sin + w_im * cos;
                w_re = t;
            }
            i += len;
        }
        len <<= 1;
    }
    if invert {
        let inv = 1.0 / n as f32;
        for v in re.iter_mut() {
            *v *= inv;
        }
        for v in im.iter_mut() {
            *v *= inv;
        }
    }
}

/// Offline two-pass tonality-guarded spectral gate: pass 1 builds a noise
/// floor per bin from the time-averaged spectrum's spectral neighbors
/// (median of ±12 bins, so narrowband speech/harmonics stick out instead of
/// being learned as "noise"); pass 2 applies over-subtraction with a
/// residual floor, bypassing bins that dominate their neighborhood.
/// Hann overlap-add, same length out as in.
pub fn spectral_gate(input: &[f32]) -> Vec<f32> {
    if input.len() < GATE_FFT {
        return input.to_vec();
    }
    let n_bins = GATE_FFT / 2 + 1;
    let mut window = [0.0f32; GATE_FFT];
    for (i, v) in window.iter_mut().enumerate() {
        *v = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / GATE_FFT as f32).cos();
    }
    // Frame the input (Hann, 50% overlap).
    let mut frames: Vec<Vec<f32>> = Vec::new();
    let mut pos = 0;
    while pos + GATE_FFT <= input.len() {
        frames.push(input[pos..pos + GATE_FFT].to_vec());
        pos += GATE_HOP;
    }
    if frames.is_empty() {
        return input.to_vec();
    }
    // Pass 1: magnitude spectra + time-averaged spectrum.
    let mut mags: Vec<Vec<f32>> = Vec::with_capacity(frames.len());
    let mut mean = vec![0.0f32; n_bins];
    for frame in &frames {
        let mut re = [0.0f32; GATE_FFT];
        let mut im = [0.0f32; GATE_FFT];
        for (i, s) in frame.iter().enumerate() {
            re[i] = s * window[i];
        }
        fft(&mut re, &mut im, false);
        let mut mag = vec![0.0f32; n_bins];
        for b in 0..n_bins {
            mag[b] = (re[b] * re[b] + im[b] * im[b]).sqrt();
            mean[b] += mag[b];
        }
        mags.push(mag);
    }
    let n_frames = mags.len() as f32;
    for m in mean.iter_mut() {
        *m /= n_frames;
    }
    // Noise floor: median of spectral neighbors (excludes the bin itself).
    let mut floor = vec![0.0f32; n_bins];
    for (b, slot) in floor.iter_mut().enumerate() {
        let lo = b.saturating_sub(12);
        let hi = (b + 12).min(n_bins - 1);
        let mut hood: Vec<f32> =
            (lo..=hi).filter(|q| *q != b).map(|q| mean[q]).collect();
        hood.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        *slot = hood[hood.len() / 2].max(1e-9);
    }
    // Raw per-frame gains.
    let mut gains: Vec<Vec<f32>> = Vec::with_capacity(frames.len());
    for mag_row in mags.iter() {
        let mut g = vec![0.0f32; n_bins];
        for ((slot, &mag0), &fl) in
            g.iter_mut().zip(mag_row.iter()).zip(floor.iter())
        {
            let mag = mag0.max(1e-9);
            *slot = if mag > 1.5 * fl {
                1.0 // tonal/speech content: leave alone
            } else {
                let sub = (mag * mag - 3.0 * fl * fl).max(0.0).sqrt();
                (sub / mag).max(0.02)
            };
        }
        // 3-bin frequency smoothing against musical noise.
        let mut gs = g.clone();
        for (b, slot) in gs.iter_mut().enumerate().take(n_bins - 1).skip(1) {
            *slot = 0.25 * g[b - 1] + 0.5 * g[b] + 0.25 * g[b + 1];
        }
        gains.push(gs);
    }
    // Temporal smoothing: instant attack (new suppression applies at once),
    // slow release (a suppressed bin stays suppressed briefly). This kills
    // the per-frame gain chatter that would otherwise spray HF hash.
    let mut prev = vec![1.0f32; n_bins];
    for g in gains.iter_mut() {
        for (b, v) in g.iter_mut().enumerate() {
            if *v < prev[b] {
                prev[b] = *v;
            } else {
                prev[b] = 0.85 * prev[b] + 0.15 * *v;
            }
            *v = prev[b];
        }
    }
    // Apply smoothed gains, Hann overlap-add.
    let mut out = vec![0.0f32; input.len()];
    let mut norm = vec![0.0f32; input.len()];
    for (fi, frame) in frames.iter().enumerate() {
        let mut re = [0.0f32; GATE_FFT];
        let mut im = [0.0f32; GATE_FFT];
        for (i, s) in frame.iter().enumerate() {
            re[i] = s * window[i];
        }
        fft(&mut re, &mut im, false);
        for b in 0..n_bins {
            let g = gains[fi][b];
            re[b] *= g;
            im[b] *= g;
            if b > 0 && b < GATE_FFT / 2 {
                re[GATE_FFT - b] *= g;
                im[GATE_FFT - b] *= g;
            }
        }
        fft(&mut re, &mut im, true);
        let off = fi * GATE_HOP;
        for (i, v) in re.iter().enumerate().take(GATE_FFT) {
            out[off + i] += v * window[i];
            norm[off + i] += window[i] * window[i];
        }
    }
    for (o, n) in out.iter_mut().zip(norm.iter()) {
        if *n > 1e-6 {
            *o /= n;
        }
    }
    // Short edge fades (one hop): the first/last frames have partial
    // overlap, so their gated residue would otherwise be amplified by the
    // small WOLA norm. A 2.7 ms fade is inaudible and standard.
    for (i, o) in out.iter_mut().enumerate().take(GATE_HOP) {
        *o *= i as f32 / GATE_HOP as f32;
    }
    let tail = out.len().saturating_sub(GATE_HOP);
    for (k, o) in out[tail..].iter_mut().enumerate() {
        *o *= 1.0 - k as f32 / GATE_HOP as f32;
    }
    out
}

// ---------------------------------------------------------------------------
// Loudness + full chain.
// ---------------------------------------------------------------------------

/// Integrated loudness of interleaved stereo 48 kHz, in LUFS.
pub fn integrated_lufs_stereo(interleaved: &[f32]) -> Result<f64, String> {
    let (lufs, _) = measure_lufs_and_peak(interleaved)?;
    Ok(lufs)
}

/// Maximum true peak (dBTP) across both channels of interleaved stereo 48k.
pub fn true_peak_db(interleaved: &[f32]) -> Result<f64, String> {
    let (_, peak) = measure_lufs_and_peak(interleaved)?;
    Ok(peak)
}

/// One ebur128 pass yielding integrated loudness AND max true peak.
/// Feeding the meter dominates mastering time (two full signal passes per
/// normalize round), so every (lufs, peak) pair in [`master_audio`] shares
/// a single feed. Chunks are passed as slices (no per-chunk allocation;
/// stereo input always splits into whole frames).
pub fn measure_lufs_and_peak(interleaved: &[f32]) -> Result<(f64, f64), String> {
    let mut meter = meter_48k_stereo()?;
    // ebur128 consumes arbitrary block sizes; feed in 480-frame chunks.
    for chunk in interleaved.chunks(960) {
        debug_assert!(chunk.len() % 2 == 0, "stereo must split into frames");
        meter
            .add_frames_f32(chunk)
            .map_err(|e| format!("meter feed: {e}"))?;
    }
    let lufs = meter.loudness_global().map_err(|e| format!("meter read: {e}"))?;
    let mut peak = 0.0f64;
    for ch in 0..2 {
        peak = peak.max(
            meter
                .true_peak(ch)
                .map_err(|e| format!("true peak read: {e}"))?,
        );
    }
    Ok((lufs, 20.0 * peak.max(1e-12).log10()))
}

fn apply_gain_db(samples: &mut [f32], gain_db: f64) {
    let g = 10.0f64.powf(gain_db / 20.0) as f32;
    for s in samples.iter_mut() {
        *s *= g;
    }
}

/// Options for [`master_audio`].
#[derive(Debug, Clone)]
pub struct MasterOptions {
    /// Target integrated loudness (default −14 LUFS).
    pub target_lufs: f64,
    /// True-peak ceiling in dBTP (default −1).
    pub true_peak_ceiling_db: f64,
    /// Directory holding `deepfilternet3_{enc,erb,df}.onnx`. When `None`
    /// (or the files fail shape checks) the chain uses
    /// nnnoiseless + spectral gate and says so in [`MasteredAudio::notice`].
    pub df3_dir: Option<std::path::PathBuf>,
}

impl Default for MasterOptions {
    fn default() -> Self {
        Self {
            target_lufs: -14.0,
            true_peak_ceiling_db: -1.0,
            df3_dir: None,
        }
    }
}

/// Result of [`master_audio`].
#[derive(Debug, Clone)]
pub struct MasteredAudio {
    /// Interleaved stereo 48 kHz f32.
    pub samples: Vec<f32>,
    pub lufs: f64,
    pub peak_db: f64,
    /// Human-readable note when a stage degraded (e.g. DF3 missing).
    /// `None` when every requested stage ran.
    pub notice: Option<String>,
}

/// nnnoiseless + spectral gate on both channels, in parallel (channels
/// are independent; the join order is fixed so output is deterministic).
fn denoise_gate_pair(left: Vec<f32>, right: Vec<f32>) -> (Vec<f32>, Vec<f32>) {
    std::thread::scope(|s| {
        let hl = s.spawn(|| spectral_gate(&nn_denoise_channel(&left)));
        let hr = s.spawn(|| spectral_gate(&nn_denoise_channel(&right)));
        (hl.join().unwrap(), hr.join().unwrap())
    })
}

/// Full mastering chain on interleaved stereo 48 kHz audio.
///
/// HPF 80 Hz → +2 dB @ 3.5 kHz → −1.5 dB @ 280 Hz → denoise → soft-knee
/// compression → gain to `target_lufs` → true-peak limit to
/// `true_peak_ceiling_db`. Digital silence in gives (near-)silence out.
pub fn master_audio(
    input: &[f32],
    channels: u16,
    sample_rate: u32,
    options: &MasterOptions,
) -> Result<MasteredAudio, String> {
    if sample_rate != 48_000 {
        return Err(format!("mastering needs 48 kHz, got {sample_rate}"));
    }
    if channels != 2 {
        return Err(format!("mastering needs stereo, got {channels} channels"));
    }
    if !input.len().is_multiple_of(2) {
        return Err("odd sample count for stereo input".to_string());
    }
    let frames = input.len() / 2;
    // De-interleave.
    let mut left: Vec<f32> = Vec::with_capacity(frames);
    let mut right: Vec<f32> = Vec::with_capacity(frames);
    for pair in input.as_chunks::<2>().0.iter() {
        left.push(pair[0]);
        right.push(pair[1]);
    }

    // 1–2. HPF + EQ per channel (fresh filter state per channel).
    for ch in [&mut left, &mut right] {
        let mut hp = highpass_80hz(48_000.0)?;
        let mut presence = peaking_eq(48_000.0, 3500.0, 2.0, 0.7)?;
        let mut mud = peaking_eq(48_000.0, 280.0, -1.5, 1.2)?;
        for s in ch.iter_mut() {
            *s = mud.run(presence.run(hp.run(*s)));
        }
    }

    // 3. Denoise. The two channels are independent: run them on two
    // threads (std::thread::scope, deterministic join order).
    let mut notice = None;
    let df3_ok = options.df3_dir.as_ref().is_some_and(|d| {
        ["deepfilternet3_enc.onnx", "deepfilternet3_erb.onnx", "deepfilternet3_df.onnx"]
            .iter()
            .all(|f| d.join(f).exists())
    });
    if df3_ok {
        // The ort DF3 path lives in df3.rs; failures fall back loudly.
        match crate::df3::enhance_df3_stereo(&left, &right, options.df3_dir.as_ref().unwrap()) {
            Ok((l, r)) => {
                left = l;
                right = r;
            }
            Err(e) => {
                notice = Some(format!("DeepFilterNet3 failed ({e}); used nnnoiseless + spectral gate"));
                (left, right) = denoise_gate_pair(left, right);
            }
        }
    } else {
        if options.df3_dir.is_some() {
            notice = Some(
                "DeepFilterNet3 models missing; used nnnoiseless + spectral gate".to_string(),
            );
        }
        (left, right) = denoise_gate_pair(left, right);
    }

    // 4. Soft-knee compression per channel.
    for ch in [&mut left, &mut right] {
        let mut comp = SoftKneeCompressor::mastering_3to1_18dbfs(48_000.0);
        for s in ch.iter_mut() {
            *s = comp.process(*s);
        }
    }

    // 5. Re-interleave, normalize to target, true-peak limit (≤2 rounds).
    // One shared meter feed per (lufs, peak) pair; the final report reuses
    // the last round's measurement when no gain followed it.
    let mut stereo = Vec::with_capacity(input.len());
    for (l, r) in left.iter().zip(right.iter()) {
        stereo.push(*l);
        stereo.push(*r);
    }
    let mut measured: Option<(f64, f64)> = None;
    for _ in 0..2 {
        let (lufs, peak) = measure_lufs_and_peak(&stereo)?;
        if !lufs.is_finite() {
            measured = None; // digital silence: nothing to normalize
            break;
        }
        let mut gained = false;
        if (lufs - options.target_lufs).abs() > 1e-9 {
            apply_gain_db(&mut stereo, options.target_lufs - lufs);
            gained = true;
        }
        // Re-measure only when the LUFS gain moved the signal (the peak
        // check needs post-gain values); otherwise reuse this round's.
        let (lufs_now, peak_now) = if gained {
            measure_lufs_and_peak(&stereo)?
        } else {
            (lufs, peak)
        };
        if peak_now <= options.true_peak_ceiling_db + 1e-9 {
            measured = Some((lufs_now, peak_now));
            break;
        }
        apply_gain_db(&mut stereo, options.true_peak_ceiling_db - peak_now);
        measured = None; // gained again: must re-measure below
    }
    let mut clamped = false;
    for s in stereo.iter_mut() {
        let c = s.clamp(-1.0, 1.0);
        clamped |= *s != c;
        *s = c;
    }

    let (lufs, peak_db) = match (measured, clamped) {
        // Nothing moved the signal after the last measurement: reuse it.
        (Some((l, p)), false) => (l, p),
        _ => {
            let (l, p) = measure_lufs_and_peak(&stereo).unwrap_or((f64::NEG_INFINITY, f64::NEG_INFINITY));
            (l, p)
        }
    };
    Ok(MasteredAudio {
        samples: stereo,
        lufs,
        peak_db,
        notice,
    })
}

/// Synthetic "speech-like" test signal: 110 Hz harmonic stack with a 4 Hz
/// syllabic amplitude wobble + white noise. Deterministic (LCG seed).
pub fn synthetic_noisy_speech_secs(secs: u32, noise_dbfs: f32, level_dbfs: f32) -> Vec<f32> {
    let n = secs as usize * 48_000;
    let mut rng = 0x5EEDu64;
    let mut next_rand = move || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((rng >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0
    };
    let amp = 10.0f32.powf(level_dbfs / 20.0);
    let noise_amp = 10.0f32.powf(noise_dbfs / 20.0);
    // Harmonic amplitudes shaped like a vowel-ish spectrum.
    let harmonics = [1.0, 0.6, 0.45, 0.3, 0.22, 0.15, 0.1, 0.07];
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let t = i as f32 / 48_000.0;
        let wobble = 0.65 + 0.35 * (2.0 * std::f32::consts::PI * 4.0 * t).sin();
        let mut v = 0.0f32;
        for (k, a) in harmonics.iter().enumerate() {
            v += a * (2.0 * std::f32::consts::PI * 110.0 * (k + 1) as f32 * t).sin();
        }
        v = v / 2.5 * wobble * amp + next_rand() * noise_amp;
        out.push(v.clamp(-1.0, 1.0));
        out.push((v * 0.9).clamp(-1.0, 1.0));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn highpass_attenuates_dc_and_passes_tone() {
        let mut hp = highpass_80hz(48_000.0).unwrap();
        // DC settles to ~0.
        let mut dc_out = 0.0;
        for _ in 0..4096 {
            dc_out = hp.run(1.0);
        }
        assert!(dc_out.abs() < 0.05, "DC leaked: {dc_out}");
        // Fresh state for the tone stage: the DC-charged state would inject
        // a step transient. Skip the first 50 ms so startup transients can't
        // pollute the peak measurement.
        let mut hp = highpass_80hz(48_000.0).unwrap();
        let mut peak = 0.0f32;
        for i in 0..7200 {
            let s = (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 48_000.0).sin();
            let y = hp.run(s);
            if i >= 2400 {
                peak = peak.max(y.abs());
            }
        }
        assert!((0.9..=1.1).contains(&peak), "tone gain off: {peak}");
    }

    #[test]
    fn meter_rates_silence_at_negative_infinity() {
        let mut meter = meter_48k_stereo().unwrap();
        let silence = vec![0.0f32; 480 * 2];
        meter.add_frames_f32(&silence).unwrap();
        let lufs = meter.loudness_global().unwrap();
        assert!(lufs < -60.0, "silence measured too loud: {lufs}");
    }

    #[test]
    fn meter_rates_full_scale_sine_near_reference() {
        let mut meter = meter_48k_stereo().unwrap();
        // −20 dBFS 1 kHz stereo, 2 s: EBU R128 ≈ −20 LUFS ±0.5.
        for _ in 0..200 {
            let mut frame = Vec::with_capacity(480 * 2);
            for i in 0..480 {
                let s = 0.1 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 48_000.0).sin();
                frame.push(s);
                frame.push(s);
            }
            meter.add_frames_f32(&frame).unwrap();
        }
        let lufs = meter.loudness_global().unwrap();
        assert!(
            (-20.5..=-19.5).contains(&lufs),
            "expected ≈−20 LUFS, got {lufs}"
        );
    }

    #[test]
    fn denoiser_keeps_silence_finite_and_quiet() {
        let mut st = denoise_state();
        let out = denoise_silence_frame(&mut st);
        assert!(out.iter().all(|s| s.is_finite()));
        let peak = out.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak < 0.01, "denoiser injected noise: peak={peak}");
    }

    #[test]
    fn rms_dbfs_known_values() {
        assert_eq!(rms_dbfs(&[]), f32::NEG_INFINITY);
        assert_eq!(rms_dbfs(&[0.0, 0.0]), f32::NEG_INFINITY);
        // Full-scale square wave = 0 dBFS.
        assert!((rms_dbfs(&[1.0, -1.0, 1.0, -1.0])).abs() < 1e-5);
        // 0.5 amplitude sine ≈ −9.03 dBFS.
        let sine: Vec<f32> = (0..4800)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48_000.0).sin())
            .collect();
        let db = rms_dbfs(&sine);
        assert!((db + 9.03).abs() < 0.05, "got {db}");
    }

    #[test]
    fn peaking_eq_boosts_and_cuts_at_center() {
        // +2 dB @ 3.5 kHz: a 3.5 kHz tone must come out ~2 dB hotter.
        let mut eq = peaking_eq(48_000.0, 3500.0, 2.0, 0.7).unwrap();
        let mut peak = 0.0f32;
        for i in 0..9600 {
            let s = (2.0 * std::f32::consts::PI * 3500.0 * i as f32 / 48_000.0).sin();
            let y = eq.run(s);
            if i >= 4800 {
                peak = peak.max(y.abs());
            }
        }
        let boost = 20.0 * peak.log10();
        assert!((boost - 2.0).abs() < 0.3, "presence boost off: {boost:+.2} dB");
        // −1.5 dB @ 280 Hz.
        let mut eq = peaking_eq(48_000.0, 280.0, -1.5, 1.2).unwrap();
        let mut peak = 0.0f32;
        for i in 0..9600 {
            let s = (2.0 * std::f32::consts::PI * 280.0 * i as f32 / 48_000.0).sin();
            let y = eq.run(s);
            if i >= 4800 {
                peak = peak.max(y.abs());
            }
        }
        let cut = 20.0 * peak.log10();
        assert!((cut + 1.5).abs() < 0.3, "mud cut off: {cut:+.2} dB");
    }

    #[test]
    fn compressor_tames_peaks_and_passes_quiet() {
        let mut comp = SoftKneeCompressor::mastering_3to1_18dbfs(48_000.0);
        // −6 dBFS steady tone: well above threshold → must be turned down.
        let mut peak = 0.0f32;
        for i in 0..48_000 {
            let s = 0.5 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48_000.0).sin();
            let y = comp.process(s);
            if i >= 24_000 {
                peak = peak.max(y.abs());
            }
        }
        let gr = 20.0 * (peak / 0.5).log10();
        assert!(
            (-9.0..-2.0).contains(&gr),
            "expected several dB of gain reduction, got {gr:+.2} dB"
        );
        // −40 dBFS tone: below the knee → passes ~untouched.
        let mut comp = SoftKneeCompressor::mastering_3to1_18dbfs(48_000.0);
        comp.reset();
        let mut peak = 0.0f32;
        for i in 0..48_000 {
            let s = 0.01 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48_000.0).sin();
            let y = comp.process(s);
            if i >= 24_000 {
                peak = peak.max(y.abs());
            }
        }
        assert!((peak - 0.01).abs() / 0.01 < 0.15, "quiet tone moved: {peak}");
    }

    #[test]
    fn spectral_gate_cuts_hiss_keeps_tone() {
        // 440 Hz tone at −12 dBFS + white noise at −30 dBFS, 2 s.
        let n = 96_000;
        let mut rng = 0x61A7E5u64;
        let mut input = Vec::with_capacity(n);
        for i in 0..n {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let noise = (((rng >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0) * 0.0316;
            let tone =
                0.25 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48_000.0).sin();
            input.push(tone + noise);
        }
        let out = spectral_gate(&input);
        assert_eq!(out.len(), input.len());
        assert!(out.iter().all(|s| s.is_finite()));
        // High band (6–10 kHz, tone-free) energy must drop ≥ 6 dB.
        fn band_energy(x: &[f32], lo: usize, hi: usize) -> f64 {
            // Naive DFT energy in bins of a Hann-windowed 1024-pt DFT,
            // averaged over 8 windows. (Hann: a rectangular window would
            // leak the loud tone across the whole spectrum and swamp the
            // hiss measurement with the tone's own sidelobes.)
            let mut e = 0.0f64;
            let mut windows = 0u32;
            for w in 0..8 {
                let off = w as usize * 12_000;
                let mut seg = vec![0.0f64; 1024];
                for (i, s) in seg.iter_mut().enumerate() {
                    let hann =
                        0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / 1024.0).cos();
                    *s = f64::from(x[off + i]) * hann;
                }
                // DFT only over the bins of interest.
                for k in lo..hi {
                    let mut r = 0.0f64;
                    let mut imv = 0.0f64;
                    for (i, &v) in seg.iter().enumerate() {
                        let a = 2.0 * std::f64::consts::PI * k as f64 * i as f64 / 1024.0;
                        r += v * a.cos();
                        imv -= v * a.sin();
                    }
                    e += r * r + imv * imv;
                }
                windows += 1;
            }
            e / windows as f64
        }
        // 6–10 kHz ≈ bins 128–213 of 1024 @48k.
        let before = band_energy(&input, 128, 213);
        let after = band_energy(&out, 128, 213);
        let reduction = 10.0 * (before / after.max(1e-12)).log10();
        assert!(reduction >= 6.0, "hiss reduction only {reduction:.1} dB");
        // Tone bin (440 Hz ≈ bin 9–10) preserved within 3 dB.
        let t_before = band_energy(&input, 8, 12);
        let t_after = band_energy(&out, 8, 12);
        let tone_delta = 10.0 * (t_after / t_before.max(1e-12)).log10();
        assert!(tone_delta > -3.0, "tone damaged: {tone_delta:+.1} dB");
    }

    #[test]
    fn mastering_converges_to_minus_14_lufs() {
        for (secs, noise_dbfs, level_dbfs, label) in [
            (4u32, -28.0, -16.0, "nominal noisy speech"),
            (4u32, -34.0, -30.0, "quiet speech"),
            (4u32, -26.0, -8.0, "loud speech"),
        ] {
            let input = synthetic_noisy_speech_secs(secs, noise_dbfs, level_dbfs);
            let mastered = master_audio(&input, 2, 48_000, &MasterOptions::default())
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            assert!(
                (mastered.lufs - -14.0).abs() <= 0.5,
                "{label}: LUFS {lufs:.2} not within ±0.5 of −14",
                lufs = mastered.lufs
            );
            assert!(
                mastered.peak_db <= -1.0 + 0.15,
                "{label}: true peak {:.2} dBTP over ceiling",
                mastered.peak_db
            );
            assert!(mastered.samples.iter().all(|s| s.is_finite()));
            assert_eq!(mastered.samples.len(), input.len());
        }
    }

    #[test]
    fn mastering_rejects_wrong_format() {
        let input = vec![0.0f32; 960];
        assert!(master_audio(&input, 1, 48_000, &MasterOptions::default()).is_err());
        assert!(master_audio(&input, 2, 44_100, &MasterOptions::default()).is_err());
    }

    #[test]
    fn mastering_reports_missing_df3_with_a_notice() {
        let input = synthetic_noisy_speech_secs(2, -30.0, -16.0);
        let opts = MasterOptions {
            df3_dir: Some(std::path::PathBuf::from("/nonexistent/df3models")),
            ..Default::default()
        };
        let mastered = master_audio(&input, 2, 48_000, &opts).unwrap();
        let notice = mastered.notice.expect("must carry a fallback notice");
        assert!(notice.contains("nnnoiseless"), "{notice}");
        assert!((mastered.lufs - -14.0).abs() <= 0.5, "LUFS {}", mastered.lufs);
    }
}

