//! Audio front-end: cpal capture, lock-free SPSC fan-out (ringbuf), 60 Hz
//! RMS/dBFS voice envelope (35 ms attack / 220 ms release), native-rate →
//! 16 kHz mono resampling (rubato 5.x), lossless WAV sink (hound), and the
//! shared ONNX Runtime environment (ort, download-binaries).
//!
//! Pipeline: cpal input callback pushes f32 mono samples into a capture
//! ring; a dispatcher thread pops them into [`FrontEnd`], which (1) appends
//! to the WAV writer, (2) updates the [`VoiceEnvelope`] once per 1/60 s
//! block, (3) resamples to 16 kHz mono into the VAD/ASR ring, and (4) counts
//! every sample into the [`MediaClock`]. Live levels are published through
//! lock-free atomics for the UI/notch glow.

use std::io::{Seek, Write};
use std::path::Path;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
};

use core_state::MediaClock;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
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
///
/// Idempotent: the process holds a single shared environment (ORT allows
/// exactly one per process), so repeated calls — including from VAD/ASR
/// loaders and across tests in one binary — return the same instance.
pub fn init_ort_environment() -> Result<(), String> {
    shared_ort_environment().map(|_| ())
}

/// The process-wide shared ORT environment (see [`init_ort_environment`]).
pub(crate) fn shared_ort_environment() -> Result<ort::environment::Environment, String> {
    use std::sync::OnceLock;
    static ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();
    ENV.get_or_init(|| {
        ort::init()
            .with_name("lenspeak")
            .build()
            .map_err(|e| format!("ort init: {e}"))
    })
    .clone()
}

/// Build a single-threaded ORT session from `path`, mapping every failure
/// to a plain message (shared by the VAD and ASR loaders).
pub(crate) fn build_ort_session(
    path: &Path,
) -> Result<(ort::environment::Environment, ort::session::Session), String> {
    let env = shared_ort_environment()?;
    let builder =
        ort::session::Session::builder(&env).map_err(|e| format!("ort session builder: {e}"))?;
    let mut builder = builder
        .with_intra_threads(1)
        .map_err(|e| format!("ort thread config: {e}"))?;
    let session = builder
        .commit_from_file(path)
        .map_err(|e| format!("ort load {}: {e}", path.display()))?;
    Ok((env, session))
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

/// dBFS of a linear RMS value. Zero (digital silence) maps to
/// negative infinity.
pub fn dbfs_of_rms(rms: f32) -> f32 {
    if rms <= 0.0 {
        f32::NEG_INFINITY
    } else {
        20.0 * rms.log10()
    }
}

/// Voice energy in 0.0..=1.0 from dBFS: the -60 dBFS noise floor maps to 0,
/// -12 dBFS and louder maps to 1, with a smoothstep curve between so the
/// notch glow and VAD gates move continuously instead of snapping.
pub fn energy_of_dbfs(dbfs: f32) -> f32 {
    if !dbfs.is_finite() {
        return 0.0;
    }
    let t = ((dbfs + 60.0) / 48.0).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// RMS of a sample slice (0.0 for empty input, never NaN).
pub fn rms_of(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f32 = samples.iter().map(|s| s * s).sum();
    (sum / samples.len() as f32).sqrt()
}

/// Smoothed voice envelope: RMS/dBFS measured once per 1/60 s block, then
/// first-order smoothed with a 35 ms attack (rising) and 220 ms release
/// (falling) time constant — the exact ballistics the notch glow uses.
///
/// Output [`VoiceEnvelope::energy`] is 0.0..=1.0 via [`energy_of_dbfs`].
#[derive(Debug, Clone)]
pub struct VoiceEnvelope {
    attack_tau: f32,
    release_tau: f32,
    dbfs: f32,
    energy: f32,
    primed: bool,
}

impl VoiceEnvelope {
    /// Spec ballistics: 35 ms attack, 220 ms release.
    pub fn new() -> Self {
        Self {
            attack_tau: 0.035,
            release_tau: 0.220,
            dbfs: f32::NEG_INFINITY,
            energy: 0.0,
            primed: false,
        }
    }

    /// Fold one RMS measurement (`dt_secs` = block duration, 1/60 s) into
    /// the envelope.
    pub fn update(&mut self, rms: f32, dt_secs: f32) {
        let target_dbfs = dbfs_of_rms(rms);
        let target_energy = energy_of_dbfs(target_dbfs);
        if !self.primed {
            // Start exactly at the first measurement: no fade-in from a
            // bogus initial state when recording begins mid-speech.
            self.dbfs = target_dbfs;
            self.energy = target_energy;
            self.primed = true;
            return;
        }
        let rising = target_energy >= self.energy;
        let tau = if rising { self.attack_tau } else { self.release_tau };
        let dt = dt_secs.max(0.0);
        let k = 1.0 - (-dt / tau).exp();
        self.energy += (target_energy - self.energy) * k;
        // dBFS follows the same ballistics through the energy domain so the
        // meter and the glow can never disagree about direction.
        let target_for_dbfs = if rising { target_dbfs } else { target_dbfs.min(self.dbfs) };
        if target_for_dbfs.is_finite() || self.dbfs.is_finite() {
            let cur = if self.dbfs.is_finite() { self.dbfs } else { -96.0 };
            let tgt = if target_for_dbfs.is_finite() { target_for_dbfs } else { -96.0 };
            self.dbfs = cur + (tgt - cur) * k;
        } else {
            self.dbfs = target_for_dbfs;
        }
    }

    /// Current smoothed level in dBFS (-inf before the first update).
    pub fn dbfs(&self) -> f32 {
        self.dbfs
    }

    /// Current smoothed voice energy 0.0..=1.0.
    pub fn energy(&self) -> f32 {
        self.energy
    }

    /// Forget all history (silence the meter instantly).
    pub fn reset(&mut self) {
        self.dbfs = f32::NEG_INFINITY;
        self.energy = 0.0;
        self.primed = false;
    }
}

impl Default for VoiceEnvelope {
    fn default() -> Self {
        Self::new()
    }
}

/// Lock-free live levels published by the dispatcher for the notch glow,
/// meters, and VAD gates. Bit-patterns of `f32` in atomics: no locks on
/// the audio path.
#[derive(Debug, Default)]
pub struct LiveLevels {
    energy_bits: AtomicU32,
    dbfs_bits: AtomicU32,
}

impl LiveLevels {
    /// Snapshot the current voice energy 0.0..=1.0.
    pub fn energy(&self) -> f32 {
        f32::from_bits(self.energy_bits.load(Ordering::Relaxed))
    }

    /// Snapshot the current smoothed dBFS.
    pub fn dbfs(&self) -> f32 {
        f32::from_bits(self.dbfs_bits.load(Ordering::Relaxed))
    }

    fn publish(&self, energy: f32, dbfs: f32) {
        self.energy_bits.store(energy.to_bits(), Ordering::Relaxed);
        self.dbfs_bits.store(dbfs.to_bits(), Ordering::Relaxed);
    }
}

/// Capture-thread fan-out: WAV writer + 60 Hz envelope + 16 kHz resampler.
///
/// Created by [`start_capture`] (real hardware) or directly in tests with
/// an in-memory WAV sink. Every pushed sample is counted into the
/// [`MediaClock`], so video `pts_us` and audio stay on one timeline.
pub struct FrontEnd<W: Write + Seek> {
    wav: Option<hound::WavWriter<W>>,
    envelope: VoiceEnvelope,
    resampler: MonoResampler,
    /// Staging for resampler input frames (native rate).
    stage: Vec<f32>,
    /// 60 Hz envelope block accumulator (native rate).
    block: Vec<f32>,
    block_len: usize,
    block_dur: f32,
    vad_prod: HeapProd<f32>,
    clock: Arc<MediaClock>,
    levels: Arc<LiveLevels>,
    samples_written: u64,
    vad_dropped: u64,
}

impl<W: Write + Seek> FrontEnd<W> {
    /// Wire a front-end: `sample_rate` is the native capture rate,
    /// `wav` the lossless sink (None disables disk writing, e.g. for
    /// level-meter-only runs), `vad_prod` feeds the 16 kHz VAD/ASR ring.
    pub fn new(
        sample_rate: u32,
        wav: Option<hound::WavWriter<W>>,
        vad_prod: HeapProd<f32>,
        clock: Arc<MediaClock>,
        levels: Arc<LiveLevels>,
    ) -> Result<Self, String> {
        if sample_rate == 0 {
            return Err("front-end sample rate must be non-zero".to_string());
        }
        // ~21 ms resampler quantum at 48 kHz; rubato rounds to valid FFT blocks.
        let resampler = make_resampler(sample_rate, 16_000, 1024)?;
        let block_len = (sample_rate as usize / 60).max(1);
        Ok(Self {
            wav,
            envelope: VoiceEnvelope::new(),
            resampler,
            stage: Vec::new(),
            block: Vec::with_capacity(block_len),
            block_len,
            block_dur: block_len as f32 / sample_rate as f32,
            vad_prod,
            clock,
            levels,
            samples_written: 0,
            vad_dropped: 0,
        })
    }

    /// Push native-rate mono samples through all three lanes.
    pub fn push_samples(&mut self, samples: &[f32]) -> Result<(), String> {
        if samples.is_empty() {
            return Ok(());
        }
        if let Some(wav) = self.wav.as_mut() {
            for &s in samples {
                wav.write_sample(s).map_err(|e| format!("wav write: {e}"))?;
            }
        }
        self.samples_written += samples.len() as u64;
        self.clock.push_audio_samples(samples.len() as u64);

        self.block.extend_from_slice(samples);
        while self.block.len() >= self.block_len {
            let rms = rms_of(&self.block[..self.block_len]);
            self.envelope.update(rms, self.block_dur);
            self.levels.publish(self.envelope.energy(), self.envelope.dbfs());
            self.stage.extend_from_slice(&self.block[..self.block_len]);
            self.block.drain(..self.block_len);
            self.drain_stage()?;
        }
        Ok(())
    }

    /// Resample every full quantum waiting in the stage into the VAD ring.
    /// A full ring drops (counted in [`FrontEnd::vad_dropped`]) rather than
    /// blocking the capture thread.
    fn drain_stage(&mut self) -> Result<(), String> {
        while self.stage.len() >= self.resampler.input_frames() {
            let frames = self.resampler.input_frames();
            let out = resample_chunk(&mut self.resampler, &self.stage[..frames])?;
            self.stage.drain(..frames);
            let written = self.vad_prod.push_slice(&out);
            self.vad_dropped += (out.len() - written) as u64;
        }
        Ok(())
    }

    /// Flush partial blocks/stage at end of stream (zero-padded quantum).
    /// Publishes one final envelope update.
    pub fn flush(&mut self) -> Result<(), String> {
        if !self.block.is_empty() {
            let rms = rms_of(&self.block);
            self.envelope.update(rms, self.block_dur);
            self.levels.publish(self.envelope.energy(), self.envelope.dbfs());
            self.stage.extend_from_slice(&self.block);
            self.block.clear();
        }
        if !self.stage.is_empty() {
            let out = resample_chunk(&mut self.resampler, &self.stage)?;
            self.stage.clear();
            let written = self.vad_prod.push_slice(&out);
            self.vad_dropped += (out.len() - written) as u64;
        }
        if let Some(wav) = self.wav.as_mut() {
            wav.flush().map_err(|e| format!("wav flush: {e}"))?;
        }
        Ok(())
    }

    /// Consume the WAV writer, finalizing the file on disk.
    pub fn finish_wav(self) -> Result<(), String> {
        if let Some(wav) = self.wav {
            wav.finalize().map_err(|e| format!("wav finalize: {e}"))?;
        }
        Ok(())
    }

    /// Current smoothed voice energy 0.0..=1.0.
    pub fn energy(&self) -> f32 {
        self.envelope.energy()
    }

    /// Current smoothed dBFS.
    pub fn dbfs(&self) -> f32 {
        self.envelope.dbfs()
    }

    /// Samples written through the WAV lane so far.
    pub fn samples_written(&self) -> u64 {
        self.samples_written
    }

    /// 16 kHz samples dropped because the VAD ring was full.
    pub fn vad_dropped(&self) -> u64 {
        self.vad_dropped
    }
}

/// Capture configuration for [`start_capture`].
#[derive(Debug, Clone)]
pub struct CaptureConfig {
    /// Input device by name (see [`list_input_names`]); `None` = default.
    pub device_name: Option<String>,
    /// Preferred sample rate (48 kHz); clamped into the device range.
    pub want_sample_rate: u32,
    /// Capture ring capacity in seconds of audio (default 5 s).
    pub ring_seconds: f32,
    /// 16 kHz VAD/ASR ring capacity in seconds (default 10 s).
    pub vad_ring_seconds: f32,
}

impl Default for CaptureConfig {
    fn default() -> Self {
        Self {
            device_name: None,
            want_sample_rate: 48_000,
            ring_seconds: 5.0,
            vad_ring_seconds: 10.0,
        }
    }
}

/// Live cpal capture: input stream + dispatcher thread + front-end.
///
/// The stream pushes f32 mono samples into the capture ring; the dispatcher
/// thread owns the [`FrontEnd`] (WAV + envelope + 16 kHz resample) and the
/// [`MediaClock`] counting. Call [`AudioCapture::stop`] to end the stream,
/// join the thread, and finalize the WAV file.
pub struct AudioCapture {
    _stream: cpal::Stream,
    stop_flag: Arc<AtomicBool>,
    dispatch: Option<std::thread::JoinHandle<()>>,
    levels: Arc<LiveLevels>,
    captured: Arc<AtomicU64>,
    dropped: Arc<AtomicU64>,
    /// Native capture rate actually negotiated with the device.
    pub sample_rate: u32,
    /// Native channel count negotiated with the device.
    pub channels: u16,
}

impl AudioCapture {
    /// Snapshot the current voice energy 0.0..=1.0 (lock-free).
    pub fn energy(&self) -> f32 {
        self.levels.energy()
    }

    /// Snapshot the current smoothed dBFS (lock-free).
    pub fn dbfs(&self) -> f32 {
        self.levels.dbfs()
    }

    /// Samples pushed by the cpal callback so far.
    pub fn captured_samples(&self) -> u64 {
        self.captured.load(Ordering::Relaxed)
    }

    /// Samples dropped because the capture ring was full.
    pub fn dropped_samples(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Stop capture, join the dispatcher, finalize the WAV. Idempotent only
    /// via a single call (consumes the handle).
    pub fn stop(mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(handle) = self.dispatch.take() {
            handle.join().ok();
        }
        // `_stream` drops here, ending the cpal callback.
    }
}

impl Drop for AudioCapture {
    fn drop(&mut self) {
        // Never leave the dispatcher spinning if the caller forgot stop().
        // Joining is left to stop(); the flag alone ends the loop promptly.
        self.stop_flag.store(true, Ordering::Relaxed);
    }
}

/// Start live capture: open the device, negotiate the stream, spawn the
/// dispatcher owning `wav_path`'s [`FrontEnd`], and return the handle plus
/// the 16 kHz mono consumer ring for VAD/ASR.
///
/// Errors (never panics) when no device exists, the name is unknown, or the
/// stream cannot be built — the message lists available devices.
pub fn start_capture(
    cfg: &CaptureConfig,
    clock: Arc<MediaClock>,
    wav_path: &Path,
) -> Result<(AudioCapture, HeapCons<f32>), String> {
    let host = cpal::default_host();
    let device = match &cfg.device_name {
        Some(want) => {
            let mut found = None;
            let mut available = Vec::new();
            let iter = host.input_devices().map_err(|e| format!("input devices: {e}"))?;
            for d in iter {
                match d.description() {
                    Ok(desc) => {
                        let name = desc.name().to_string();
                        if name == *want {
                            found = Some(d);
                        }
                        available.push(name);
                    }
                    Err(e) => available.push(format!("<unreadable: {e}>")),
                }
            }
            found.ok_or_else(|| {
                format!("input device {want:?} not found; available: {available:?}")
            })?
        }
        None => host.default_input_device().ok_or_else(|| {
            let available = list_input_names();
            format!("no default input device; available: {available:?}")
        })?,
    };

    let (stream_config, sample_format) = negotiate_config(&device, cfg.want_sample_rate)?;
    let sample_rate = stream_config.sample_rate;
    let channels = stream_config.channels;

    let cap_len = ((sample_rate as f32 * cfg.ring_seconds.max(0.5)) as usize).max(4096);
    let (prod, cons) = open_ring(cap_len);
    let vad_len = ((16_000f32 * cfg.vad_ring_seconds.max(1.0)) as usize).max(16_000);
    let (vad_prod, vad_cons) = open_ring(vad_len);

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let writer = hound::WavWriter::create(wav_path, spec)
        .map_err(|e| format!("wav create {}: {e}", wav_path.display()))?;
    let levels = Arc::new(LiveLevels::default());
    let frontend = FrontEnd::new(sample_rate, Some(writer), vad_prod, clock, Arc::clone(&levels))
        .map_err(|e| format!("front-end: {e}"))?;

    let stop_flag = Arc::new(AtomicBool::new(false));
    let captured = Arc::new(AtomicU64::new(0));
    let dropped = Arc::new(AtomicU64::new(0));
    let dispatch = {
        let stop = Arc::clone(&stop_flag);
        let captured = Arc::clone(&captured);
        let dropped = Arc::clone(&dropped);
        let mut frontend = frontend;
        let mut cons = cons;
        std::thread::Builder::new()
            .name("lenspeak-dispatch".to_string())
            .spawn(move || {
                run_dispatch(&stop, &mut cons, &mut frontend, &captured, &dropped);
                frontend.flush().ok();
                frontend.finish_wav().ok();
            })
            .map_err(|e| format!("dispatch thread: {e}"))?
    };

    let (stream_prod, stream_dropped) = (prod, Arc::clone(&dropped));
    let stream_captured = Arc::clone(&captured);
    let stream = build_stream(&device, &stream_config, sample_format, stream_prod, stream_captured, stream_dropped)?;
    stream.play().map_err(|e| format!("stream play: {e}"))?;

    Ok((
        AudioCapture {
            _stream: stream,
            stop_flag,
            dispatch: Some(dispatch),
            levels,
            captured,
            dropped,
            sample_rate,
            channels,
        },
        vad_cons,
    ))
}

/// Pick a stream config: F32 mono at `want_rate` when supported, else the
/// closest supported mono config, else the device default. Returns the
/// config plus the sample format the stream must be built with.
fn negotiate_config(
    device: &cpal::Device,
    want_rate: u32,
) -> Result<(cpal::StreamConfig, cpal::SampleFormat), String> {
    let mut supported = device
        .supported_input_configs()
        .map_err(|e| format!("supported configs: {e}"))?
        .collect::<Vec<_>>();
    // Deterministic preference: F32 first, then wider ints, mono first.
    supported.sort_by_key(|c| {
        let fmt_rank = match c.sample_format() {
            cpal::SampleFormat::F32 => 0,
            cpal::SampleFormat::F64 => 1,
            cpal::SampleFormat::I16 => 2,
            cpal::SampleFormat::U16 => 3,
            cpal::SampleFormat::I32 => 4,
            cpal::SampleFormat::U32 => 5,
            cpal::SampleFormat::I8 => 6,
            cpal::SampleFormat::U8 => 7,
            _ => 9,
        };
        (c.channels(), fmt_rank)
    });
    let clamp_rate = |c: &cpal::SupportedStreamConfigRange| {
        want_rate.clamp(c.min_sample_rate(), c.max_sample_rate())
    };
    // `with_sample_rate` would panic out of range; clamp first, then use the
    // checked constructor so negotiation itself can never panic.
    let with_rate = |c: &cpal::SupportedStreamConfigRange| {
        let rate = clamp_rate(c);
        c.try_with_sample_rate(rate)
            .map(|s| s.config())
            .ok_or_else(|| format!("rate {rate} out of device range"))
    };
    if let Some(c) = supported
        .iter()
        .find(|c| c.channels() == 1 && c.sample_format() == cpal::SampleFormat::F32)
    {
        return Ok((with_rate(c)?, cpal::SampleFormat::F32));
    }
    if let Some(c) = supported.iter().find(|c| c.channels() == 1) {
        let fmt = c.sample_format();
        return Ok((with_rate(c)?, fmt));
    }
    // Last resort: whatever the device calls default (may be stereo or an
    // exotic format — converted below).
    let def = device
        .default_input_config()
        .map_err(|e| format!("default input config: {e}"))?;
    Ok((def.config(), def.sample_format()))
}

/// Build the cpal input stream for the negotiated format, converting every
/// sample type and channel layout down to f32 mono. Exotic integer widths
/// (I24/U24/I64/U64) report a clean error instead of a stream.
fn build_stream(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    sample_format: cpal::SampleFormat,
    prod: HeapProd<f32>,
    captured: Arc<AtomicU64>,
    dropped: Arc<AtomicU64>,
) -> Result<cpal::Stream, String> {
    let channels = config.channels.max(1) as usize;
    // One generic callback shape; `conv` carries the per-format scaling so
    // every supported width shares the same downmix + ring-push path.
    // Stack-quantum push helper: no allocation on the audio thread.
    fn flush_buf(buf: &[f32], count: usize, prod: &mut HeapProd<f32>) -> u64 {
        let wrote = prod.push_slice(&buf[..count]);
        (count - wrote) as u64
    }
    fn spawn<T>(
        device: &cpal::Device,
        config: &cpal::StreamConfig,
        channels: usize,
        mut prod: HeapProd<f32>,
        captured: Arc<AtomicU64>,
        dropped: Arc<AtomicU64>,
        conv: fn(T) -> f32,
    ) -> Result<cpal::Stream, String>
    where
        T: cpal::SizedSample + Send + 'static,
    {
        device
            .build_input_stream(
                *config,
                move |data: &[T], _| {
                    let frames = data.len() / channels.max(1);
                    // Stack-quantum push: no allocation on the audio thread.
                    let mut buf = [0.0f32; 1024];
                    let mut n = 0usize;
                    let mut lost = 0u64;
                    for f in 0..frames {
                        let mut acc = 0.0f32;
                        for c in 0..channels {
                            acc += conv(data[f * channels + c]);
                        }
                        buf[n] = acc / channels as f32;
                        n += 1;
                        if n == buf.len() {
                            lost += flush_buf(&buf, n, &mut prod);
                            n = 0;
                        }
                    }
                    if n > 0 {
                        lost += flush_buf(&buf, n, &mut prod);
                    }
                    captured.fetch_add(frames as u64, Ordering::Relaxed);
                    dropped.fetch_add(lost, Ordering::Relaxed);
                },
                |err| eprintln!("lenspeak capture stream error: {err}"),
                None,
            )
            .map_err(|e| format!("build input stream: {e}"))
    }
    match sample_format {
        cpal::SampleFormat::F32 => spawn(device, config, channels, prod, captured, dropped, |s: f32| s),
        cpal::SampleFormat::F64 => spawn(device, config, channels, prod, captured, dropped, |s: f64| s as f32),
        cpal::SampleFormat::I16 => spawn(device, config, channels, prod, captured, dropped, |s: i16| (s as f32 / 32768.0).clamp(-1.0, 1.0)),
        cpal::SampleFormat::U16 => spawn(device, config, channels, prod, captured, dropped, |s: u16| ((s as f32 - 32768.0) / 32768.0).clamp(-1.0, 1.0)),
        cpal::SampleFormat::I32 => spawn(device, config, channels, prod, captured, dropped, |s: i32| (s as f32 / 2_147_483_648.0).clamp(-1.0, 1.0)),
        cpal::SampleFormat::U32 => spawn(device, config, channels, prod, captured, dropped, |s: u32| ((s as f64 - 2_147_483_648.0) / 2_147_483_648.0).clamp(-1.0, 1.0) as f32),
        cpal::SampleFormat::I8 => spawn(device, config, channels, prod, captured, dropped, |s: i8| (s as f32 / 128.0).clamp(-1.0, 1.0)),
        cpal::SampleFormat::U8 => spawn(device, config, channels, prod, captured, dropped, |s: u8| ((s as f32 - 128.0) / 128.0).clamp(-1.0, 1.0)),
        other => Err(format!("unsupported capture sample format {other:?}")),
    }
}

/// Dispatcher body: pop the capture ring into the front-end until `stop`.
/// Exposed for tests (a pumped [`FrontEnd`] without hardware).
pub fn run_dispatch(
    stop: &AtomicBool,
    cons: &mut HeapCons<f32>,
    frontend: &mut FrontEnd<impl Write + Seek>,
    captured: &AtomicU64,
    dropped: &AtomicU64,
) {
    let _ = (captured, dropped);
    let mut buf = vec![0.0f32; 4096];
    while !stop.load(Ordering::Relaxed) {
        let n = cons.pop_slice(&mut buf);
        if n == 0 {
            std::thread::sleep(std::time::Duration::from_millis(2));
            continue;
        }
        frontend.push_samples(&buf[..n]).ok();
    }
    // Drain whatever arrived before the flag.
    loop {
        let n = cons.pop_slice(&mut buf);
        if n == 0 {
            break;
        }
        frontend.push_samples(&buf[..n]).ok();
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

    #[test]
    fn dbfs_and_energy_mapping() {
        assert_eq!(dbfs_of_rms(1.0), 0.0);
        assert!((dbfs_of_rms(0.5) - -6.0206).abs() < 1e-3);
        assert_eq!(dbfs_of_rms(0.0), f32::NEG_INFINITY);
        assert_eq!(rms_of(&[]), 0.0);
        // Noise floor -> 0, loud speech band -> 1, monotonic between.
        assert_eq!(energy_of_dbfs(f32::NEG_INFINITY), 0.0);
        assert_eq!(energy_of_dbfs(-60.0), 0.0);
        assert_eq!(energy_of_dbfs(-12.0), 1.0);
        assert_eq!(energy_of_dbfs(0.0), 1.0);
        let (a, b, c) = (
            energy_of_dbfs(-48.0),
            energy_of_dbfs(-36.0),
            energy_of_dbfs(-24.0),
        );
        assert!(0.0 < a && a < b && b < c && c < 1.0, "{a} {b} {c}");
    }

    #[test]
    fn envelope_attack_and_release_timing() {
        // 60 Hz updates (dt = 1/60 s). Loud tone: RMS 0.5 -> -6 dBFS -> 1.0.
        let mut env = VoiceEnvelope::new();
        let tone = vec![0.5f32; 800];
        let rms = rms_of(&tone);
        assert!((rms - 0.5).abs() < 1e-6);
        // Attack: after ~3 time constants (105 ms ~ 6 blocks) energy must be
        // near full; first block primes exactly.
        env.update(rms, 1.0 / 60.0);
        assert_eq!(env.energy(), 1.0);
        let mut env = VoiceEnvelope::new();
        for _ in 0..6 {
            env.update(rms_of(&[0.0]), 1.0 / 60.0);
        }
        assert_eq!(env.energy(), 0.0);
        for _ in 0..6 {
            env.update(rms, 1.0 / 60.0);
        }
        // 100 ms at tau=35 ms -> 1-exp(-100/35) = 0.94 of the way to 1.0.
        assert!(env.energy() > 0.85, "attack too slow: {}", env.energy());
        assert!(env.dbfs() > -12.0, "dbfs lagging: {}", env.dbfs());
        // Release: 700 ms of silence at tau=220 ms must nearly silence it.
        for _ in 0..42 {
            env.update(0.0, 1.0 / 60.0);
        }
        assert!(env.energy() < 0.1, "release too slow: {}", env.energy());
        // Fresh envelope rises instantly on the very first block (no fade
        // from a bogus zero state when recording starts mid-speech).
        let mut fresh = VoiceEnvelope::new();
        assert_eq!(fresh.energy(), 0.0);
        fresh.update(rms, 1.0 / 60.0);
        assert_eq!(fresh.energy(), 1.0);
        fresh.reset();
        assert_eq!(fresh.energy(), 0.0);
    }

    #[test]
    fn frontend_fans_out_wav_levels_and_16k() {
        // In-memory WAV sink: the full fan-out without hardware.
        let clock = Arc::new(MediaClock::new(48_000));
        let levels = Arc::new(LiveLevels::default());
        let (vad_prod, mut vad_cons) = open_ring(48_000);
        let cursor = std::io::Cursor::new(Vec::new());
        let wav = hound::WavWriter::new(cursor, wav_spec_48k_mono()).unwrap();
        let mut fe = FrontEnd::new(48_000, Some(wav), vad_prod, Arc::clone(&clock), Arc::clone(&levels)).unwrap();
        // One second of loud 440 Hz tone, pushed in odd-sized slices.
        let tone: Vec<f32> = (0..48_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48_000.0).sin() * 0.5)
            .collect();
        for chunk in tone.chunks(997) {
            fe.push_samples(chunk).unwrap();
        }
        fe.flush().unwrap();
        // Sample counting reached the shared media clock.
        assert_eq!(clock.audio_samples(), 48_000);
        assert_eq!(fe.samples_written(), 48_000);
        // Envelope hears loud speech.
        assert!(fe.energy() > 0.7, "energy={}", fe.energy());
        assert!(levels.energy() > 0.7);
        assert!(fe.dbfs() > -12.0, "dbfs={}", fe.dbfs());
        // 16 kHz lane got ~1/3 of the samples.
        let mut got16 = Vec::new();
        let mut buf = vec![0.0f32; 4096];
        loop {
            let n = vad_cons.pop_slice(&mut buf);
            if n == 0 {
                break;
            }
            got16.extend_from_slice(&buf[..n]);
        }
        let expect = 16_000.0;
        assert!(
            (got16.len() as f32 - expect).abs() / expect < 0.10,
            "16k lane: got {}, want ~{expect}",
            got16.len()
        );
        // The 440 Hz tone survives resampling: zero-crossing rate ~880/s.
        let crossings = got16.windows(2).filter(|w| (w[0] <= 0.0) != (w[1] <= 0.0)).count();
        let secs = got16.len() as f32 / 16_000.0;
        let rate = crossings as f32 / secs;
        assert!((rate - 880.0).abs() < 120.0, "tone distorted: {rate} crossings/s");
        // Nothing dropped: the ring was generously sized.
        assert_eq!(fe.vad_dropped(), 0);
        // WAV file finalizes with data (header + samples).
        fe.finish_wav().unwrap();
    }

    #[test]
    fn frontend_silence_stays_quiet_and_counts_clock() {
        let clock = Arc::new(MediaClock::new(48_000));
        let levels = Arc::new(LiveLevels::default());
        let (vad_prod, _vad_cons) = open_ring(48_000);
        let cursor = std::io::Cursor::new(Vec::new());
        let wav = hound::WavWriter::new(cursor, wav_spec_48k_mono()).unwrap();
        let mut fe = FrontEnd::new(48_000, Some(wav), vad_prod, Arc::clone(&clock), levels).unwrap();
        assert!(FrontEnd::<std::io::Cursor<Vec<u8>>>::new(0, None, open_ring(64).0, Arc::clone(&clock), Arc::new(LiveLevels::default())).is_err());
        let silence = vec![0.0f32; 4800];
        fe.push_samples(&silence).unwrap();
        fe.flush().unwrap();
        assert_eq!(clock.audio_samples(), 4800);
        assert_eq!(fe.energy(), 0.0);
        assert!(fe.dbfs() < -60.0, "dbfs={}", fe.dbfs());
        fe.finish_wav().unwrap();
    }

    #[test]
    fn dispatch_thread_pumps_ring_without_hardware() {
        // The real dispatcher body, driven by a plain ring pair: proves the
        // thread loop, envelope publishing, and clock counting with no cpal.
        let clock = Arc::new(MediaClock::new(48_000));
        let levels = Arc::new(LiveLevels::default());
        let (mut prod, mut cons) = open_ring(48_000);
        let (vad_prod, mut vad_cons) = open_ring(48_000);
        let cursor = std::io::Cursor::new(Vec::new());
        let wav = hound::WavWriter::new(cursor, wav_spec_48k_mono()).unwrap();
        let mut fe = FrontEnd::new(48_000, Some(wav), vad_prod, Arc::clone(&clock), Arc::clone(&levels)).unwrap();
        let stop = AtomicBool::new(false);
        let captured = AtomicU64::new(0);
        let dropped = AtomicU64::new(0);
        let tone: Vec<f32> = (0..9600).map(|i| (i as f32 / 48_000.0 * 880.0 * 2.0 * std::f32::consts::PI).sin() * 0.5).collect();
        prod.push_slice(&tone);
        stop.store(true, Ordering::Relaxed);
        run_dispatch(&stop, &mut cons, &mut fe, &captured, &dropped);
        fe.flush().unwrap();
        assert_eq!(clock.audio_samples(), 9600);
        assert!(fe.energy() > 0.7, "energy={}", fe.energy());
        let mut n16 = 0usize;
        let mut buf = vec![0.0f32; 1024];
        loop {
            let n = vad_cons.pop_slice(&mut buf);
            if n == 0 {
                break;
            }
            n16 += n;
        }
        assert!((n16 as f32 - 3200.0).abs() / 3200.0 < 0.15, "16k samples: {n16}");
        fe.finish_wav().unwrap();
    }

    #[test]
    fn unknown_device_name_errors_without_panic() {
        // No hardware touched beyond enumeration; a bogus name must produce
        // a diagnostic naming the available devices, never a panic.
        let clock = Arc::new(MediaClock::new(48_000));
        let cfg = CaptureConfig {
            device_name: Some("lenspeak-test-device-that-cannot-exist-zzz".to_string()),
            ..CaptureConfig::default()
        };
        let err = match start_capture(&cfg, clock, Path::new("/tmp/lenspeak-test-nope.wav")) {
            Ok(_) => panic!("bogus device must fail"),
            Err(e) => e,
        };
        assert!(err.contains("not found"), "error: {err}");
        assert!(err.contains("available"), "error: {err}");
    }

    #[test]
    fn ort_environment_init_is_idempotent() {
        // One environment per process: repeated init (as VAD + ASR loaders
        // each do) must keep succeeding in the same test binary.
        init_ort_environment().unwrap();
        init_ort_environment().unwrap();
        shared_ort_environment().unwrap();
    }
}
