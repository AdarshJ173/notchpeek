//! Recording orchestration: isolated take lane + mastering runner.
//!
//! The UI thread owns the camera, the notch handle, and the egui loop. A
//! take spawns ONE [`TakeLane`] thread that owns the ffmpeg recorder, the
//! cpal audio capture + [`FrontEnd`], the VAD gate, the optional ASR runner,
//! and the [`ScrollDriver`]. Video frames flow UI → lane over a bounded
//! channel (drop-oldest, latency-bounded); scroll/level updates flow lane →
//! UI over a second bounded channel, and the UI forwards them to the notch.
//! Mastering runs on its own thread via [`MasterRun`] with progress events.

use std::path::PathBuf;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::thread::JoinHandle;

use camera_engine::capture::VideoFrame;
use camera_engine::recorder::{
    AudioParams, EncoderChoice, RecordingStats, RunningRecorder, VideoParams, start_recording,
};
use core_state::MediaClock;
use core_state::config::ScrollEngine;
use crossbeam_channel::{Receiver, Sender, bounded};
use speech_align::{
    AsrRunner, FrontEnd, LiveLevels, ScrollDriver,
    align::Script as AlignScript,
    audio::open_ring,
    vad::{VAD_FRAME_SAMPLES, VadEngine},
};

/// How many video frames may wait for the lane (drop-oldest past this).
pub const LANE_VIDEO_DEPTH: usize = 8;
/// Lane → UI event channel depth.
pub const LANE_EVENT_DEPTH: usize = 64;

/// Everything the lane needs to start a take.
#[derive(Debug, Clone)]
pub struct TakeParams {
    pub video: VideoParams,
    /// Pre-probed encoder (`None` = probe inside the lane; prefer passing
    /// the app-wide cached choice so takes start instantly).
    pub encoder: Option<EncoderChoice>,
    pub raw_path: PathBuf,
    pub wav_path: PathBuf,
    pub script_body: String,
    pub line_height_px: f32,
    pub engine: ScrollEngine,
    pub wpm: f32,
    /// `true`: load models + start the ffmpeg child, emit [`LaneEvent::Ready`]
    /// and WAIT for [`LaneCmd::Go`] before capturing anything (arm during the
    /// 3-2-1 countdown so no spoken word is lost to model-load latency).
    /// `false`: start capturing as soon as loading finishes.
    pub armed: bool,
}

/// Commands UI → lane (bounded, non-blocking).
#[derive(Debug)]
pub enum LaneCmd {
    SetPaused(bool),
    SetWpm(f32),
    SetEngine(ScrollEngine, f32),
    /// Begin capturing (only meaningful for an armed lane).
    Go,
    Stop,
}

/// Events lane → UI (bounded, non-blocking; stale ones are dropped).
#[derive(Debug, Clone)]
pub enum LaneEvent {
    Levels {
        energy: f32,
        dbfs: f32,
        speaking: bool,
    },
    Scroll {
        word_index: usize,
        line_index: usize,
        target_y: f32,
        voice_energy: f32,
        speaking: bool,
    },
    /// Models loaded and recorder spawned; an armed lane now awaits `Go`.
    Ready,
    Notice(String),
    Error(String),
    TakeDone {
        stats: RecordingStats,
        wav_path: PathBuf,
    },
}

/// A live take: send frames/commands in, drain events out, then `stop()`.
pub struct TakeLane {
    cmd_tx: Sender<LaneCmd>,
    video_tx: Sender<VideoFrame>,
    /// Clone of the video receiver, kept so `push_video` can pop the
    /// stalest frame (drop-oldest) without touching control flow.
    video_dump: Receiver<VideoFrame>,
    event_rx: Receiver<LaneEvent>,
    thread: Option<JoinHandle<()>>,
    dropped_video: Arc<std::sync::atomic::AtomicU64>,
}

impl TakeLane {
    /// Spawn the lane thread. `clock` is the app-wide [`MediaClock`] shared
    /// with the camera so video/audio stay on one timeline.
    pub fn start(params: TakeParams, clock: Arc<MediaClock>) -> Self {
        let (cmd_tx, cmd_rx) = bounded::<LaneCmd>(16);
        let (video_tx, video_rx) = bounded::<VideoFrame>(LANE_VIDEO_DEPTH);
        let video_dump = video_rx.clone();
        let (event_tx, event_rx) = bounded::<LaneEvent>(LANE_EVENT_DEPTH);
        let dropped_video = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let dropped = Arc::clone(&dropped_video);
        let thread = std::thread::Builder::new()
            .name("lenspeak-take-lane".to_string())
            .spawn(move || {
                lane_main(params, clock, cmd_rx, video_rx, event_tx, dropped);
            })
            .expect("take lane thread");
        Self {
            cmd_tx,
            video_tx,
            video_dump,
            event_rx,
            thread: Some(thread),
            dropped_video,
        }
    }

    /// Offer one camera frame to the lane (drop-oldest on a full channel).
    pub fn push_video(&self, frame: VideoFrame) {
        // Full: discard the stalest frame, then deliver the newest so
        // latency stays bounded instead of growing without limit.
        if let Err(crossbeam_channel::TrySendError::Full(frame)) = self.video_tx.try_send(frame) {
            let _ = self.video_dump.try_recv();
            let _ = self.video_tx.try_send(frame);
            self.dropped_video.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn set_paused(&self, paused: bool) {
        let _ = self.cmd_tx.try_send(LaneCmd::SetPaused(paused));
    }

    pub fn set_wpm(&self, wpm: f32) {
        let _ = self.cmd_tx.try_send(LaneCmd::SetWpm(wpm));
    }

    pub fn set_engine(&self, engine: ScrollEngine, wpm: f32) {
        let _ = self.cmd_tx.try_send(LaneCmd::SetEngine(engine, wpm));
    }

    pub fn events(&self) -> &Receiver<LaneEvent> {
        &self.event_rx
    }

    /// Release an armed lane: capture starts now.
    pub fn go(&self) {
        let _ = self.cmd_tx.try_send(LaneCmd::Go);
    }

    /// Non-blocking stop request; the lane emits `TakeDone` (or `Error`)
    /// and exits on its own. No join here, so the UI never freezes.
    pub fn request_stop(&self) {
        let _ = self.cmd_tx.try_send(LaneCmd::Stop);
    }

    pub fn dropped_video(&self) -> u64 {
        self.dropped_video.load(Ordering::Relaxed)
    }

    /// Ask the lane to stop and wait for [`LaneEvent::TakeDone`]. The lane
    /// always emits `TakeDone` (or `Error`) before exiting.
    pub fn stop(mut self) {
        let _ = self.cmd_tx.send(LaneCmd::Stop);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for TakeLane {
    fn drop(&mut self) {
        let _ = self.cmd_tx.try_send(LaneCmd::Stop);
    }
}

/// Lane thread body: recorder + cpal capture + VAD/ASR + scroll driver.
fn lane_main(
    params: TakeParams,
    clock: Arc<MediaClock>,
    cmd_rx: Receiver<LaneCmd>,
    video_rx: Receiver<VideoFrame>,
    event_tx: Sender<LaneEvent>,
    dropped: Arc<std::sync::atomic::AtomicU64>,
) {
    let emit = |ev: LaneEvent| {
        // Bounded lane → UI channel: drop the newest event if the UI is
        // behind rather than ever blocking the capture loop.
        let _ = event_tx.try_send(ev);
    };

    // --- scroll driver + VAD + optional ASR ---
    let align_script = AlignScript::from_text(&params.script_body, params.line_height_px);
    let line_of_word: Vec<usize> =
        align_script.words().iter().map(|w| w.line_index).collect();
    let line_of = |word_index: usize| -> usize {
        line_of_word
            .get(word_index.min(line_of_word.len().saturating_sub(1)))
            .copied()
            .unwrap_or(0)
    };
    let asr = AsrRunner::try_load();
    let asr_live = asr.is_ready();
    let effective_engine = if params.engine == ScrollEngine::VoiceLockedAsr && !asr_live {
        emit(LaneEvent::Notice(
            "ASR model missing — voice-energy auto-scroll at calibrated WPM".to_string(),
        ));
        ScrollEngine::VoiceEnergyRms
    } else {
        params.engine
    };
    let mut driver = ScrollDriver::new(align_script, effective_engine, params.wpm);
    let mut vad = VadEngine::load();
    if !vad.is_onnx() {
        emit(LaneEvent::Notice(
            "Silero VAD missing — energy-gate VAD in use".to_string(),
        ));
    }
    // --- recorder (supervised ffmpeg child; pre-probed encoder preferred) ---
    let recorder = match start_recording(
        params.raw_path.clone(),
        params.video,
        AudioParams::stereo_48k(),
        params.encoder.clone(),
    ) {
        Ok(r) => r,
        Err(e) => {
            emit(LaneEvent::Error(format!("recorder failed to start: {e}")));
            return;
        }
    };

    emit(LaneEvent::Ready);
    // Armed lanes idle here (models + ffmpeg already warm) until the
    // countdown ends, so capture starts exactly at "Go".
    let mut stop_requested = false;
    let mut paused = false;
    let mut go = !params.armed;
    while !go {
        match cmd_rx.recv_timeout(std::time::Duration::from_millis(25)) {
            Ok(LaneCmd::Go) => go = true,
            Ok(LaneCmd::Stop) | Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                // Cancelled during the countdown: nothing was captured.
                let _ = recorder.stop();
                let _ = std::fs::remove_file(&params.raw_path);
                return;
            }
            Ok(LaneCmd::SetPaused(p)) => paused = p,
            Ok(LaneCmd::SetWpm(w)) => driver.set_wpm(w),
            Ok(LaneCmd::SetEngine(m, w)) => {
                driver.set_mode(m);
                driver.set_wpm(w);
            }
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
        }
    }
    // Discard frames queued while warming up; the take starts now.
    while video_rx.try_recv().is_ok() {}

    // --- audio capture: own cpal stream → ring → FrontEnd ---
    let audio = match AudioTap::start(&params.wav_path, Arc::clone(&clock)) {
        Ok(a) => a,
        Err(e) => {
            emit(LaneEvent::Error(format!("audio capture failed: {e}")));
            return;
        }
    };

    let mut vad_buf: Vec<f32> = Vec::with_capacity(VAD_FRAME_SAMPLES * 2);
    let mut last_tick = std::time::Instant::now();
    let expect_bytes = params.video.width as usize * params.video.height as usize * 3;
    let mut last_levels = std::time::Instant::now();
    let mut speaking = false;

    loop {
        // Drain UI commands (non-blocking).
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                LaneCmd::SetPaused(p) => paused = p,
                LaneCmd::SetWpm(wpm) => driver.set_wpm(wpm),
                LaneCmd::SetEngine(mode, wpm) => {
                    driver.set_mode(mode);
                    driver.set_wpm(wpm);
                }
                LaneCmd::Go => {}
                LaneCmd::Stop => stop_requested = true,
            }
        }
        if stop_requested {
            break;
        }
        // Drain video to the newest frame (bounded latency), push it.
        let mut newest: Option<VideoFrame> = None;
        while let Ok(frame) = video_rx.try_recv() {
            if newest.is_some() {
                dropped.fetch_add(1, Ordering::Relaxed);
            }
            newest = Some(frame);
        }
        if let Some(frame) = newest {
            // Guard against a mid-take camera restart at another size.
            if frame.rgb.len() == expect_bytes {
                // A dead recorder (ffmpeg gone) must fail LOUD here: the
                // lane would otherwise "record" silence into a dead child
                // and only discover it at finalize.
                if let Err(e) = push_frame_to_recorder(&recorder, &frame) {
                    emit(LaneEvent::Error(format!("recorder feed failed: {e}")));
                    break;
                }
            } else {
                dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
        // Pump audio → WAV + recorder, then VAD/ASR from the 16 kHz lane.
        let pumped = audio.pump(&recorder);
        let pcm16 = audio.drain_16k();
        if asr_live && !pcm16.is_empty() {
            asr.push_audio(&pcm16);
        }
        vad_buf.extend_from_slice(&pcm16);
        let mut new_speaking = speaking;
        while vad_buf.len() >= VAD_FRAME_SAMPLES {
            let mut frame = [0.0f32; VAD_FRAME_SAMPLES];
            frame.copy_from_slice(&vad_buf[..VAD_FRAME_SAMPLES]);
            vad_buf.drain(..VAD_FRAME_SAMPLES);
            if let Ok(d) = vad.process_frame(&frame) {
                new_speaking = d.speaking;
            }
        }
        speaking = new_speaking;
        // ASR tokens → scroll driver.
        let mut tokens: Vec<String> = Vec::new();
        if asr_live {
            for ev in asr.drain_events() {
                tokens.extend(ev.text.split_whitespace().map(str::to_string));
            }
        }
        let dt = last_tick.elapsed().as_secs_f32().min(0.5);
        last_tick = std::time::Instant::now();
        if !paused {
            let energy = audio.levels.energy();
            if let Some(cmd) = driver.update(dt, energy, speaking, &tokens) {
                let word_index = cmd.word_index;
                emit(LaneEvent::Scroll {
                    word_index,
                    line_index: line_of(word_index),
                    target_y: cmd.target_scroll_y,
                    voice_energy: cmd.voice_energy,
                    speaking: cmd.speaking,
                });
            }
        }
        if last_levels.elapsed().as_millis() >= 100 {
            last_levels = std::time::Instant::now();
            emit(LaneEvent::Levels {
                energy: audio.levels.energy(),
                dbfs: audio.levels.dbfs(),
                speaking,
            });
        }
        if !pumped {
            std::thread::sleep(std::time::Duration::from_millis(4));
        }
    }

    // --- finalize: WAV, then recorder (ffmpeg flush) ---
    let wav_path = params.wav_path.clone();
    audio.finish();
    match recorder.stop() {
        Ok(stats) => emit(LaneEvent::TakeDone { stats, wav_path }),
        Err(e) => emit(LaneEvent::Error(format!("recorder finalize failed: {e}"))),
    }
}

fn push_frame_to_recorder(recorder: &RunningRecorder, frame: &VideoFrame) -> Result<(), String> {
    // Recorder expects exactly width*height*3 RGB bytes; resampling is out
    // of scope — frames come from the negotiated capture format, and the
    // take is configured from that same format, so sizes must agree. The
    // media-clock pts keeps the mux on the shared A/V timeline.
    recorder.push_video(&frame.rgb, frame.pts_us)
}

// ---------------------------------------------------------------------------
// AudioTap: minimal cpal input → ring → FrontEnd (WAV + envelope + 16 kHz).
// ---------------------------------------------------------------------------

struct AudioTap {
    _stream: cpal::Stream,
    capture_rx: std::sync::Mutex<ringbuf::HeapCons<f32>>,
    frontend: std::sync::Mutex<FrontEnd<std::io::BufWriter<std::fs::File>>>,
    vad_rx: std::sync::Mutex<ringbuf::HeapCons<f32>>,
    levels: Arc<LiveLevels>,
}

impl AudioTap {
    fn start(
        wav_path: &std::path::Path,
        clock: Arc<MediaClock>,
    ) -> Result<Self, String> {
        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

        let host = cpal::default_host();
        let device = host.default_input_device().ok_or_else(|| {
            format!(
                "no default input device; available: {:?}",
                speech_align::list_input_names()
            )
        })?;
        // Prefer 48 kHz mono F32; fall back to the device default.
        let want_rate = 48_000u32;
        let mut supported: Vec<_> = device
            .supported_input_configs()
            .map_err(|e| format!("supported configs: {e}"))?
            .collect();
        supported.sort_by_key(|c| {
            (
                c.channels(),
                match c.sample_format() {
                    cpal::SampleFormat::F32 => 0,
                    cpal::SampleFormat::I16 => 1,
                    _ => 2,
                },
            )
        });
        let pick = supported
            .iter()
            .find(|c| c.channels() == 1 && c.sample_format() == cpal::SampleFormat::F32)
            .or_else(|| supported.iter().find(|c| c.channels() == 1))
            .or_else(|| supported.first());
        let (stream_config, sample_format) = match pick {
            Some(c) => {
                let min = c.min_sample_rate();
                let max = c.max_sample_rate();
                let rate = want_rate.clamp(min, max);
                let cfg = c
                    .try_with_sample_rate(rate)
                    .map(|s| s.config())
                    .ok_or_else(|| format!("rate {rate} out of device range"))?;
                (cfg, c.sample_format())
            }
            None => {
                let def = device
                    .default_input_config()
                    .map_err(|e| format!("default input config: {e}"))?;
                (def.config(), def.sample_format())
            }
        };
        let sample_rate = stream_config.sample_rate;
        let channels = stream_config.channels.max(1) as usize;

        let (prod, cons) = open_ring((sample_rate as usize * 5).max(4096));
        let (vad_prod, vad_cons) = open_ring(16_000 * 10);
        let captured = Arc::new(std::sync::atomic::AtomicU64::new(0));

        let spec = hound::WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        if let Some(parent) = wav_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let file =
            std::fs::File::create(wav_path).map_err(|e| format!("wav create: {e}"))?;
        let writer = hound::WavWriter::new(std::io::BufWriter::new(file), spec)
            .map_err(|e| format!("wav writer: {e}"))?;
        let levels = Arc::new(LiveLevels::default());
        let frontend = FrontEnd::new(
            sample_rate,
            Some(writer),
            vad_prod,
            Arc::clone(&clock),
            Arc::clone(&levels),
        )
        .map_err(|e| format!("front-end: {e}"))?;

        // Build the stream: downmix every format to f32 mono, push to ring.
        let captured_cb = Arc::clone(&captured);
        let stream = build_tap_stream(&device, &stream_config, sample_format, channels, prod, captured_cb)?;
        stream.play().map_err(|e| format!("stream play: {e}"))?;

        Ok(Self {
            _stream: stream,
            capture_rx: std::sync::Mutex::new(cons),
            frontend: std::sync::Mutex::new(frontend),
            vad_rx: std::sync::Mutex::new(vad_cons),
            levels,
        })
    }

    /// Move waiting capture samples through the front-end and into the
    /// recorder as stereo i16. Returns true when any audio moved.
    fn pump(&self, recorder: &RunningRecorder) -> bool {
        use ringbuf::traits::Consumer;
        let mut moved = false;
        let mut buf = vec![0.0f32; 4096];
        loop {
            let n = self
                .capture_rx
                .lock()
                .map(|mut rx| rx.pop_slice(&mut buf))
                .unwrap_or(0);
            if n == 0 {
                break;
            }
            moved = true;
            {
                let mut fe = self.frontend.lock().unwrap();
                if fe.push_samples(&buf[..n]).is_err() {
                    break;
                }
            }
            // f32 mono → i16 stereo for the recorder mux.
            let mut pcm = Vec::with_capacity(n * 2);
            for &s in &buf[..n] {
                let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
                pcm.push(v);
                pcm.push(v);
            }
            let _ = recorder.push_audio(&pcm);
        }
        moved
    }

    /// Drain all waiting 16 kHz mono samples (feeds VAD frames + ASR).
    fn drain_16k(&self) -> Vec<f32> {
        use ringbuf::traits::Consumer;
        let mut buf = vec![0.0f32; 4096];
        let mut out = Vec::new();
        loop {
            let n = self
                .vad_rx
                .lock()
                .map(|mut rx| rx.pop_slice(&mut buf))
                .unwrap_or(0);
            if n == 0 {
                break;
            }
            out.extend_from_slice(&buf[..n]);
        }
        out
    }

    fn finish(self) {
        if let Ok(mut fe) = self.frontend.into_inner() {
            let _ = fe.flush();
            let _ = fe.finish_wav();
        }
    }
}

fn build_tap_stream(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    sample_format: cpal::SampleFormat,
    channels: usize,
    prod: ringbuf::HeapProd<f32>,
    captured: Arc<std::sync::atomic::AtomicU64>,
) -> Result<cpal::Stream, String> {
    use cpal::traits::DeviceTrait;
    fn spawn<T>(
        device: &cpal::Device,
        config: &cpal::StreamConfig,
        channels: usize,
        mut prod: ringbuf::HeapProd<f32>,
        captured: Arc<std::sync::atomic::AtomicU64>,
        conv: fn(T) -> f32,
    ) -> Result<cpal::Stream, String>
    where
        T: cpal::SizedSample + Send + 'static,
    {
        use ringbuf::traits::Producer;
        device
            .build_input_stream(
                *config,
                move |data: &[T], _| {
                    let frames = data.len() / channels.max(1);
                    let mut buf = [0.0f32; 1024];
                    let mut n = 0usize;
                    for f in 0..frames {
                        let mut acc = 0.0f32;
                        for c in 0..channels {
                            acc += conv(data[f * channels + c]);
                        }
                        buf[n] = acc / channels as f32;
                        n += 1;
                        if n == buf.len() {
                            prod.push_slice(&buf[..n]);
                            n = 0;
                        }
                    }
                    if n > 0 {
                        prod.push_slice(&buf[..n]);
                    }
                    captured.fetch_add(frames as u64, Ordering::Relaxed);
                },
                |err| eprintln!("lenspeak take audio error: {err}"),
                None,
            )
            .map_err(|e| format!("build input stream: {e}"))
    }
    match sample_format {
        cpal::SampleFormat::F32 => spawn(device, config, channels, prod, captured, |s: f32| s),
        cpal::SampleFormat::F64 => spawn(device, config, channels, prod, captured, |s: f64| s as f32),
        cpal::SampleFormat::I16 => spawn(device, config, channels, prod, captured, |s: i16| {
            (s as f32 / 32768.0).clamp(-1.0, 1.0)
        }),
        cpal::SampleFormat::U16 => spawn(device, config, channels, prod, captured, |s: u16| {
            ((s as f32 - 32768.0) / 32768.0).clamp(-1.0, 1.0)
        }),
        cpal::SampleFormat::I32 => spawn(device, config, channels, prod, captured, |s: i32| {
            (s as f32 / 2_147_483_648.0).clamp(-1.0, 1.0)
        }),
        cpal::SampleFormat::U32 => spawn(device, config, channels, prod, captured, |s: u32| {
            ((s as f64 - 2_147_483_648.0) / 2_147_483_648.0).clamp(-1.0, 1.0) as f32
        }),
        cpal::SampleFormat::I8 => spawn(device, config, channels, prod, captured, |s: i8| {
            (s as f32 / 128.0).clamp(-1.0, 1.0)
        }),
        cpal::SampleFormat::U8 => spawn(device, config, channels, prod, captured, |s: u8| {
            ((s as f32 - 128.0) / 128.0).clamp(-1.0, 1.0)
        }),
        other => Err(format!("unsupported capture sample format {other:?}")),
    }
}

// ---------------------------------------------------------------------------
// MasterRun: cinema-master on its own thread with progress + cancel.
// ---------------------------------------------------------------------------

/// A running mastering job: poll `progress()` each frame, `take_result()`
/// when `done()`.
pub struct MasterRun {
    progress_rx: Receiver<cinema_master::pipeline::ProgressEvent>,
    result_rx: Receiver<Result<cinema_master::pipeline::MasterReport, String>>,
    cancel: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl MasterRun {
    pub fn start(job: cinema_master::pipeline::MasterJob) -> Self {
        let (progress_tx, progress_rx) = bounded(128);
        let (result_tx, result_rx) = bounded(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_thread = Arc::clone(&cancel);
        let thread = std::thread::Builder::new()
            .name("lenspeak-master".to_string())
            .spawn(move || {
                let res = job.run(&progress_tx, &cancel_thread);
                let _ = result_tx.try_send(res);
            })
            .expect("master thread");
        Self {
            progress_rx,
            result_rx,
            cancel,
            thread: Some(thread),
        }
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn progress(&self) -> &Receiver<cinema_master::pipeline::ProgressEvent> {
        &self.progress_rx
    }

    pub fn poll_result(&self) -> Option<Result<cinema_master::pipeline::MasterReport, String>> {
        self.result_rx.try_recv().ok()
    }
}

impl Drop for MasterRun {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lane_cmd_is_send_for_thread_handoff() {
        fn assert_send<T: Send>() {}
        assert_send::<LaneCmd>();
        assert_send::<LaneEvent>();
        assert_send::<TakeParams>();
    }

    #[test]
    fn progress_event_carries_stage_and_eta() {
        let ev = cinema_master::pipeline::ProgressEvent {
            stage_name: "2/5 bokeh".to_string(),
            current_frame: 10,
            total_frames: 90,
            eta_secs: 18.4,
        };
        assert!(ev.stage_name.contains("bokeh"));
        assert!((ev.eta_secs - 18.4).abs() < 1e-9);
        assert_eq!(ev.total_frames - ev.current_frame, 80);
    }

    #[test]
    fn take_params_clone_for_retry() {
        let p = TakeParams {
            video: VideoParams {
                width: 1280,
                height: 720,
                fps: 30,
            },
            encoder: None,
            raw_path: PathBuf::from("/tmp/a.mp4"),
            wav_path: PathBuf::from("/tmp/a.wav"),
            script_body: "hello world".to_string(),
            line_height_px: 30.0,
            engine: ScrollEngine::ManualWpm,
            wpm: 145.0,
            armed: false,
        };
        assert_eq!(p.clone().wpm, 145.0);
    }

    /// Live take-lane integration: real cpal capture + real ffmpeg recorder,
    /// synthetic video frames. Gated on hardware: with no input device the
    /// test reports a skip instead of failing (CI without a mic stays green).
    #[test]
    fn live_take_lane_records_av_to_disk() {
        if speech_align::list_input_names().is_empty()
            && speech_align::default_input_name().is_none()
        {
            eprintln!("SKIP live_take_lane_records_av_to_disk: no audio input device");
            return;
        }
        let dir = std::env::temp_dir().join(format!("lenspeak-lane-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let params = TakeParams {
            video: VideoParams { width: 320, height: 240, fps: 30 },
            // Deterministic software encoder: no multi-second probe inside
            // the timed section (the app probes once at startup instead).
            encoder: Some(EncoderChoice::software_fallback()),
            raw_path: dir.join("take_raw.mp4"),
            wav_path: dir.join("take.wav"),
            script_body: "one two three four five six seven eight".to_string(),
            line_height_px: 30.0,
            engine: ScrollEngine::ManualWpm,
            wpm: 600.0,
            armed: false,
        };
        let clock = Arc::new(MediaClock::new(48_000));
        let lane = TakeLane::start(params, clock);
        // ~2 s of synthetic gradient frames at ~30 fps.
        let mut frame = vec![0u8; 320 * 240 * 3];
        for (i, px) in frame.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let v = (i % 256) as u8;
            px[0] = v;
            px[1] = 255 - v;
            px[2] = 128;
        }
        let t0 = std::time::Instant::now();
        let mut levels_seen = 0;
        let mut scroll_seen = 0;
        let mut last_report = std::time::Instant::now();
        while t0.elapsed() < std::time::Duration::from_secs(12) {
            lane.push_video(VideoFrame {
                width: 320,
                height: 240,
                rgb: frame.clone(),
                pts_us: 0,
                seq: 0,
            });
            for ev in lane.events().try_iter() {
                match ev {
                    LaneEvent::Ready => {}
                    LaneEvent::Levels { .. } => levels_seen += 1,
                    LaneEvent::Scroll { .. } => scroll_seen += 1,
                    LaneEvent::TakeDone { .. } => panic!("take finished before stop"),
                    LaneEvent::Notice(n) => eprintln!("lane notice: {n}"),
                    LaneEvent::Error(e) => panic!("lane error: {e}"),
                }
            }
            if last_report.elapsed() >= std::time::Duration::from_secs(2) {
                last_report = std::time::Instant::now();
                eprintln!(
                    "lane probe: {:.0}s levels={levels_seen} scroll={scroll_seen}",
                    t0.elapsed().as_secs_f32(),
                );
            }
            if levels_seen > 0 && t0.elapsed() >= std::time::Duration::from_secs(2) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(33));
        }
        assert!(levels_seen > 0, "no level telemetry from the lane");
        assert!(scroll_seen > 0, "no scroll telemetry from the lane");
        lane.request_stop();
        // Wait for the lane's own TakeDone (ffmpeg finalize ≤ 15 s).
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let stats = loop {
            let mut done = None;
            for ev in lane.events().try_iter() {
                match ev {
                    LaneEvent::TakeDone { stats, .. } => {
                        done = Some(stats);
                        break;
                    }
                    LaneEvent::Error(e) => panic!("finalize error: {e}"),
                    _ => {}
                }
            }
            if let Some(s) = done {
                break s;
            }
            if std::time::Instant::now() > deadline {
                panic!("timed out waiting for TakeDone");
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        };
        assert!(stats.frames_written > 0, "ffmpeg wrote no frames: {stats:?}");
        let raw = dir.join("take_raw.mp4");
        let wav = dir.join("take.wav");
        assert!(std::fs::metadata(&raw).unwrap().len() > 10_000, "raw master too small");
        assert!(std::fs::metadata(&wav).unwrap().len() > 44, "wav missing data");
        // The finished raw master must be a playable A/V file.
        let (vcodec, acodec) =
            cinema_master::pipeline::probe_streams(&raw).expect("ffprobe raw master");
        assert!(vcodec == "h264" || vcodec == "hevc", "video codec: {vcodec}");
        assert_eq!(acodec, "aac");
        lane.stop();
        std::fs::remove_dir_all(&dir).ok();
    }
}
