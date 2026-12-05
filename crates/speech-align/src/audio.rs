//! Audio front-end primitives: device naming (cpal), lock-free SPSC fan-out
//! (ringbuf), 48 kHz → 16 kHz resampling (rubato 5.x), WAV sink helpers
//! (hound), and the ONNX Runtime environment probe (ort, download-binaries).

use cpal::traits::{DeviceTrait, HostTrait};
use ringbuf::{
    HeapCons, HeapProd, HeapRb,
    traits::{Consumer, Producer, Split},
};
use rubato::audioadapter::{Adapter, AdapterMut};
use rubato::audioadapter_buffers::owned::InterleavedOwned;
use rubato::{Fft, FixedSync, Resampler};

/// Human-readable name of the default input device, if one exists.
/// Returns `None` (never panics) when no capture device is present.
pub fn default_input_name() -> Option<String> {
    let host = cpal::default_host();
    host.default_input_device()
        .and_then(|d| d.description().ok().map(|desc| desc.name().to_string()))
}

/// List all available input device names (may be empty on headless CI).
pub fn list_input_names() -> Vec<String> {
    let host = cpal::default_host();
    host.input_devices()
        .map(|iter| {
            iter.filter_map(|d| d.description().ok().map(|desc| desc.name().to_string()))
                .collect()
        })
        .unwrap_or_default()
}

/// Default output device name, if one exists.
pub fn default_output_name() -> Option<String> {
    let host = cpal::default_host();
    host.default_output_device()
        .and_then(|d| d.description().ok().map(|desc| desc.name().to_string()))
}

/// Create a lock-free single-producer / single-consumer f32 ring buffer.
/// `capacity` is in samples (frames × channels).
pub fn open_ring(capacity: usize) -> (HeapProd<f32>, HeapCons<f32>) {
    HeapRb::<f32>::new(capacity.max(64)).split()
}

/// Push as many samples as fit; returns the number actually written.
pub fn push_samples(prod: &mut HeapProd<f32>, samples: &[f32]) -> usize {
    prod.push_slice(samples)
}

/// Pop up to `out.len()` samples; returns the number actually read.
pub fn pop_samples(cons: &mut HeapCons<f32>, out: &mut [f32]) -> usize {
    cons.pop_slice(out)
}

/// Synchronous FFT resampler (mono). `chunk` is the DESIRED input frame
/// count per [`resample_chunk`] call; rubato rounds it to a valid FFT block
/// layout — query [`MonoResampler::input_frames`] for the exact count and
/// [`MonoResampler::expected_output_frames`] for the output size.
pub struct MonoResampler {
    inner: Fft<f32>,
    input_frames: usize,
}

impl MonoResampler {
    /// Exact input frames per call (rubato-adjusted chunk size).
    pub fn input_frames(&self) -> usize {
        self.input_frames
    }

    /// Expected output frames for the next call.
    pub fn expected_output_frames(&self) -> usize {
        self.inner.output_frames_next()
    }
}

/// Build an `input_rate` → `output_rate` mono resampler for VAD/ASR
/// front-ends (typically 48 kHz → 16 kHz).
pub fn make_resampler(
    input_rate: u32,
    output_rate: u32,
    chunk: usize,
) -> Result<MonoResampler, String> {
    let inner = Fft::<f32>::new(
        input_rate as usize,
        output_rate as usize,
        chunk,
        1,
        FixedSync::Input,
    )
    .map_err(|e| format!("rubato resampler: {e}"))?;
    let input_frames = inner.input_frames_next();
    Ok(MonoResampler { inner, input_frames })
}

/// Resample one mono chunk. Input shorter than the fixed frame count is
/// zero-padded; longer input is truncated.
pub fn resample_chunk(resampler: &mut MonoResampler, mono_in: &[f32]) -> Result<Vec<f32>, String> {
    let mut input = InterleavedOwned::new(0.0f32, 1, resampler.input_frames);
    let n = mono_in.len().min(resampler.input_frames);
    input.copy_from_slice_to_channel(0, 0, &mono_in[..n]);
    let out = resampler
        .inner
        .process(&input, None)
        .map_err(|e| format!("rubato process: {e}"))?;
    let mut mono = vec![0.0f32; out.frames()];
    out.copy_from_channel_to_slice(0, 0, &mut mono);
    Ok(mono)
}

/// ONNX Runtime API minor version this `ort` build targets (e.g. 31 means
/// the download-binaries build script fetches ORT 1.31.x).
pub fn ort_api_minor_version() -> u32 {
    ort::MINOR_VERSION
}

/// Initialize the global ORT environment, loading the prebuilt ONNX Runtime
/// dylib fetched by the `download-binaries` build script. Proves the ort
/// linkage works on this host; M2 builds sessions on top.
pub fn init_ort_environment() -> Result<(), String> {
    ort::init()
        .with_name("lenspeak-m1")
        .build()
        .map(|_| ())
        .map_err(|e| format!("ort init: {e}"))
}

/// WAV sink spec used by the lossless 48 kHz recorder (M2 wires the writer).
pub fn wav_spec_48k_mono() -> hound::WavSpec {
    hound::WavSpec {
        channels: 1,
        sample_rate: 48_000,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ringbuf::traits::Observer as _;

    #[test]
    fn ring_round_trip_preserves_samples() {
        let (mut prod, mut cons) = open_ring(1024);
        let input: Vec<f32> = (0..256).map(|i| i as f32 * 0.5).collect();
        assert_eq!(push_samples(&mut prod, &input), 256);
        let mut out = vec![0.0f32; 256];
        assert_eq!(pop_samples(&mut cons, &mut out), 256);
        assert_eq!(input, out);
    }

    #[test]
    fn ring_overflow_keeps_newest_within_capacity() {
        let (mut prod, cons) = open_ring(64);
        let input: Vec<f32> = (0..200).map(|i| i as f32).collect();
        let written = push_samples(&mut prod, &input);
        assert!(written <= 64, "ring must not exceed capacity, wrote {written}");
        assert_eq!(cons.occupied_len(), written);
    }

    #[test]
    fn resampler_downsamples_48k_to_16k() {
        let mut r = make_resampler(48_000, 16_000, 1024).unwrap();
        let frames = r.input_frames();
        assert!(frames >= 64, "degenerate chunk {frames}");
        // Sixteen phase-continuous 440 Hz chunks: total output must be ~1/3
        // of total input. (A constant filter-delay offset makes tiny runs
        // look off-ratio; over 16 chunks it is <2%.)
        let mut all = Vec::new();
        for k in 0..16 {
            let tone: Vec<f32> = (0..frames)
                .map(|i| {
                    let n = (k * frames + i) as f32;
                    (2.0 * std::f32::consts::PI * 440.0 * n / 48_000.0).sin()
                })
                .collect();
            let out = resample_chunk(&mut r, &tone).unwrap();
            assert!(!out.is_empty(), "empty resampler output");
            all.extend_from_slice(&out);
        }
        let expect = (16 * frames) as f32 / 3.0;
        let got = all.len() as f32;
        assert!(
            (got - expect).abs() / expect < 0.05,
            "ratio off: got {got}, want ~{expect}"
        );
        // Energy of the middle half (avoids edge transients).
        let mid = &all[all.len() / 4..all.len() * 3 / 4];
        let energy: f32 = mid.iter().map(|s| s * s).sum::<f32>() / mid.len() as f32;
        assert!(energy > 0.1, "tone lost in resampling, energy={energy}");
    }

    #[test]
    fn ort_environment_initializes() {
        // Loads the downloaded ONNX Runtime dylib — proves download-binaries
        // produced a working linkage on this host.
        let v = ort_api_minor_version();
        assert!(v >= 17, "unexpected ORT API version: {v}");
        init_ort_environment().unwrap();
    }

    #[test]
    fn device_enumeration_never_panics() {
        // Must not panic with or without hardware; content is environment-
        // dependent so we only assert the calls complete.
        let _ = default_input_name();
        let _ = default_output_name();
        let _ = list_input_names();
    }

    #[test]
    fn wav_spec_is_48k_float_mono() {
        let spec = wav_spec_48k_mono();
        assert_eq!((spec.channels, spec.sample_rate), (1, 48_000));
    }
}
