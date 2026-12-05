//! Audio mastering primitives: 80 Hz Butterworth HPF coeffs (biquad),
//! EBU R128 loudness meter (ebur128), nnnoiseless frame denoiser, and a
//! small RMS/dBFS helper shared with the live meter.

use biquad::{Coefficients, DirectForm2Transposed, Hertz, Q_BUTTERWORTH_F32, Type};

/// 80 Hz high-pass (Butterworth, 12 dB/oct) at `sample_rate`, matching the
/// mastering chain's first stage (M5 applies it to every buffer).
pub fn highpass_80hz(
    sample_rate: f32,
) -> Result<DirectForm2Transposed<f32>, String> {
    let fs = Hertz::<f32>::from_hz(sample_rate).map_err(|e| format!("biquad fs: {e:?}"))?;
    let f0 = Hertz::<f32>::from_hz(80.0_f32).map_err(|e| format!("biquad f0: {e:?}"))?;
    let coeffs = Coefficients::<f32>::from_params(Type::HighPass, fs, f0, Q_BUTTERWORTH_F32)
    .map_err(|e| format!("biquad coeffs: {e:?}"))?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use biquad::Biquad as _;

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
}
