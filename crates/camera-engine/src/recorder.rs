//! Master recorder: a supervised ffmpeg child that muxes raw RGB video from
//! stdin with 48 kHz PCM audio delivered over a loopback TCP socket into a
//! single `.mp4`.
//!
//! Encoder selection follows the spec order — `hevc_nvenc`/`h264_nvenc` →
//! `hevc_vaapi`/`h264_vaapi` → `h264_mf` (Windows) → `libx264` — and every
//! candidate is verified with a REAL test-encode (not just
//! `-encoders`/`-hwaccels` listing) before it can be selected. VAAPI
//! candidates are probed per render node (`/dev/dri/renderD*`) with the
//! exact `format=nv12,hwupload` filter chain the recorder will use.
//!
//! Deadlock discipline: ffmpeg opens and probes the video pipe BEFORE it
//! attempts the audio TCP connection, so video bytes must flow from the very
//! first message — the writer never blocks on the audio accept. A dedicated
//! acceptor thread delivers the connected socket; PCM arriving before the
//! connection is buffered (bounded) and flushed on arrival.
//!
//! Drift discipline (zero-drift MediaClock requirement): the rawvideo stream
//! is pts-driven CFR. Each pushed frame carries its capture `pts_us`; the
//! writer maps it to an output index `round((pts - t0) * fps / 1e6)` relative
//! to the first frame, duplicating the previous frame over gaps and dropping
//! late frames, so the stream always holds exactly `round(elapsed * fps)`
//! frames. On finalize the shorter stream is padded (video: frame dup;
//! audio: silence) to the longer — no `-shortest` truncation. `stop()`
//! closes the channels, the writer drains the queues, drops both inputs
//! (EOF), waits for the child with a kill-after-timeout guard, and reports
//! counters plus file size.

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// How many raw frames may wait unsent (bounded; overflow drops oldest —
/// CFR-safe because every later frame re-anchors by its own pts).
pub const VIDEO_QUEUE_DEPTH: usize = 8;
/// How many audio chunks may wait (each chunk is one `push_audio` call).
pub const AUDIO_QUEUE_DEPTH: usize = 64;
/// Cap for bytes staged for a backpressured stdin; overflow drops the oldest
/// whole frames (counted in stats, CFR-safe like any capture gap).
pub const STAGE_BYTE_CAP: usize = 32 * 1024 * 1024;
/// Per-push backpressure timeout before a frame/chunk is counted dropped.
pub const PUSH_TIMEOUT: Duration = Duration::from_millis(500);
/// How long `stop()` waits for ffmpeg to flush after EOF before killing it.
pub const FINALIZE_TIMEOUT: Duration = Duration::from_secs(15);

/// Video geometry for the recording.
#[derive(Debug, Clone, Copy)]
pub struct VideoParams {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
}

/// PCM audio layout for the recording (always 48 kHz per spec).
#[derive(Debug, Clone, Copy)]
pub struct AudioParams {
    pub sample_rate: u32,
    pub channels: u16,
}

impl AudioParams {
    pub fn stereo_48k() -> Self {
        Self {
            sample_rate: 48_000,
            channels: 2,
        }
    }
}

/// Pts-driven constant-frame-rate scheduler: maps capture timestamps to
/// output frame indices so the rawvideo stream holds exactly
/// `round(elapsed * fps)` frames no matter how bursty the camera is.
///
/// Pure (no I/O): the writer owns one; unit tests drive it directly.
#[derive(Debug, Clone)]
pub struct CfrScheduler {
    fps: u32,
    t0_us: Option<u64>,
    last_pts_us: u64,
    written: u64,
    duplicated: u64,
    dropped_late: u64,
}

/// What the writer must emit for an incoming frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CfrDecision {
    /// Late frame (index already emitted): drop it.
    Drop,
    /// Emit the current frame (which is also the `duplicates` previous
    /// frames, when non-zero).
    Write { duplicates: u64 },
}

impl CfrScheduler {
    pub fn new(fps: u32) -> Self {
        Self {
            fps: fps.max(1),
            t0_us: None,
            last_pts_us: 0,
            written: 0,
            duplicated: 0,
            dropped_late: 0,
        }
    }

    /// Output index for `pts_us`: `round((pts - t0) * fps / 1e6)`.
    /// Pure function of `(t0, pts, fps)` for tests.
    pub fn target_index(t0_us: u64, pts_us: u64, fps: u32) -> u64 {
        let elapsed = pts_us.saturating_sub(t0_us);
        (elapsed as u128 * u128::from(fps.max(1)) + 500_000) as u64 / 1_000_000
    }

    /// Decide what to do with a frame stamped `pts_us`. The first frame sets
    /// the anchor and always writes (zero duplicates).
    pub fn decide(&mut self, pts_us: u64) -> CfrDecision {
        let t0 = match self.t0_us {
            Some(t) => t,
            None => {
                self.t0_us = Some(pts_us);
                self.last_pts_us = pts_us;
                self.written = 1;
                return CfrDecision::Write { duplicates: 0 };
            }
        };
        self.last_pts_us = self.last_pts_us.max(pts_us);
        let target = Self::target_index(t0, pts_us, self.fps);
        if target < self.written {
            self.dropped_late += 1;
            return CfrDecision::Drop;
        }
        let duplicates = target - self.written;
        self.duplicated += duplicates;
        self.written = target + 1;
        CfrDecision::Write { duplicates }
    }

    /// Frames emitted so far (including duplicates).
    pub fn written(&self) -> u64 {
        self.written
    }

    /// Duplicates emitted so far.
    pub fn duplicated(&self) -> u64 {
        self.duplicated
    }

    /// Late frames dropped so far.
    pub fn dropped_late(&self) -> u64 {
        self.dropped_late
    }

    /// Video duration covered by emitted frames, in ms.
    pub fn video_ms(&self) -> u64 {
        self.written * 1000 / u64::from(self.fps)
    }

    /// Extra duplicates needed so the video stream reaches `audio_ms`.
    /// Used at finalize to pad video up to a longer audio stream.
    pub fn duplicates_to_reach_ms(&self, audio_ms: u64) -> u64 {
        let target_frames = audio_ms * u64::from(self.fps) / 1000;
        target_frames.saturating_sub(self.written)
    }
}

/// Encoder backend families.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncoderKind {
    Nvenc,
    Vaapi { render_device: String },
    MediaFoundation,
    Software,
}

/// One verified encoder choice: the ffmpeg `-c:v` name plus its backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncoderChoice {
    pub name: String,
    pub kind: EncoderKind,
}

impl EncoderChoice {
    pub fn software_fallback() -> Self {
        Self {
            name: "libx264".to_string(),
            kind: EncoderKind::Software,
        }
    }
}

/// ffmpeg binary: `$LENSPEAK_FFMPEG` override or `ffmpeg` from `PATH`.
pub fn ffmpeg_path() -> String {
    std::env::var("LENSPEAK_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_string())
}

/// Render nodes for VAAPI probing, sorted (`/dev/dri/renderD*`).
pub fn render_devices() -> Vec<String> {
    let mut out = Vec::new();
    #[cfg(target_os = "linux")]
    {
        if let Ok(entries) = std::fs::read_dir("/dev/dri") {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with("renderD") {
                    out.push(format!("/dev/dri/{name}"));
                }
            }
        }
        out.sort();
    }
    out
}

/// Run one real test-encode. `Ok` means ffmpeg exited 0; `Err` carries the
/// stderr tail so callers can log WHY a candidate failed.
pub fn test_encode(args: &[String]) -> Result<(), String> {
    let output = Command::new(ffmpeg_path())
        .args(["-hide_banner", "-loglevel", "error"])
        .args(args)
        .output()
        .map_err(|e| format!("spawn ffmpeg: {e}"))?;
    if output.status.success() {
        return Ok(());
    }
    let tail = String::from_utf8_lossy(&output.stderr);
    let tail: String = tail.lines().rev().take(5).collect::<Vec<_>>().join("\n");
    Err(format!("exit {}: {tail}", output.status))
}

fn lavfi_testsrc() -> Vec<String> {
    [
        "-f", "lavfi", "-i", "testsrc=duration=0.5:size=320x240:rate=10",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

/// Probe every candidate in spec order with real test-encodes. Returns the
/// passing choices in preference order (may be empty when ffmpeg is broken).
pub fn probe_encoders() -> Vec<EncoderChoice> {
    let mut out = Vec::new();
    // 1. NVENC (expected to fail on this host: driver/library mismatch).
    for enc in ["hevc_nvenc", "h264_nvenc"] {
        let mut args = lavfi_testsrc();
        args.extend(["-c:v".into(), enc.into(), "-cq".into(), "28".into(), "-f".into(), "null".into(), "-".into()]);
        if test_encode(&args).is_ok() {
            out.push(EncoderChoice {
                name: enc.to_string(),
                kind: EncoderKind::Nvenc,
            });
        }
    }
    // 2. VAAPI, per render node (this host: AMD on renderD129).
    for dev in render_devices() {
        for enc in ["hevc_vaapi", "h264_vaapi"] {
            let mut args = vec![
                "-init_hw_device".into(),
                format!("vaapi=va:{dev}"),
                "-filter_hw_device".into(),
                "va".into(),
            ];
            args.extend(lavfi_testsrc());
            args.extend(
                [
                    "-vf",
                    "format=nv12,hwupload",
                    "-c:v",
                    enc,
                    "-qp",
                    "30",
                    "-f",
                    "null",
                    "-",
                ]
                .iter()
                .map(|s| s.to_string()),
            );
            if test_encode(&args).is_ok() {
                out.push(EncoderChoice {
                    name: enc.to_string(),
                    kind: EncoderKind::Vaapi {
                        render_device: dev.clone(),
                    },
                });
            }
        }
    }
    // 3. Windows MediaFoundation (cfg-gated; not probed on Linux).
    #[cfg(target_os = "windows")]
    {
        let mut args = lavfi_testsrc();
        args.extend(
            ["-c:v", "h264_mf", "-b:v", "4M", "-f", "null", "-"]
                .iter()
                .map(|s| s.to_string()),
        );
        if test_encode(&args).is_ok() {
            out.push(EncoderChoice {
                name: "h264_mf".to_string(),
                kind: EncoderKind::MediaFoundation,
            });
        }
    }
    // 4. Software fallback (spec: ultrafast crf16).
    {
        let mut args = lavfi_testsrc();
        args.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-f",
                "null",
                "-",
            ]
            .iter()
            .map(|s| s.to_string()),
        );
        if test_encode(&args).is_ok() {
            out.push(EncoderChoice::software_fallback());
        }
    }
    out
}

/// First passing encoder in spec order, or the unchecked software fallback
/// when probing found nothing (ffmpeg missing entirely — `start` will then
/// fail loudly with the spawn error).
pub fn select_encoder() -> EncoderChoice {
    probe_encoders()
        .into_iter()
        .next()
        .unwrap_or_else(EncoderChoice::software_fallback)
}

/// Build the full ffmpeg argv for a recording. Pure function — unit-tested.
///
/// Layout: `[global] [hw init] -i video(pipe:0) -i audio(tcp) -map.. -c:v..
/// -c:a aac -shortest out.mp4`.
pub fn build_ffmpeg_args(
    choice: &EncoderChoice,
    video: &VideoParams,
    audio: &AudioParams,
    audio_port: u16,
    output: &Path,
) -> Vec<String> {
    let mut args: Vec<String> = vec!["-y".into(), "-hide_banner".into(), "-loglevel".into(), "warning".into()];
    let vaapi_device = match &choice.kind {
        EncoderKind::Vaapi { render_device } => Some(render_device.clone()),
        _ => None,
    };
    if let Some(dev) = vaapi_device {
        args.extend([
            "-init_hw_device".into(),
            format!("vaapi=va:{dev}"),
            "-filter_hw_device".into(),
            "va".into(),
        ]);
    }
    // Video: raw RGB24 on stdin.
    args.extend([
        "-f".into(),
        "rawvideo".into(),
        "-pix_fmt".into(),
        "rgb24".into(),
        "-s".into(),
        format!("{}x{}", video.width, video.height),
        "-framerate".into(),
        video.fps.to_string(),
        "-i".into(),
        "pipe:0".into(),
    ]);
    // Audio: signed 16-bit PCM over loopback TCP (ffmpeg connects to us).
    args.extend([
        "-f".into(),
        "s16le".into(),
        "-ar".into(),
        audio.sample_rate.to_string(),
        "-ac".into(),
        audio.channels.to_string(),
        "-i".into(),
        format!("tcp://127.0.0.1:{audio_port}"),
    ]);
    args.extend(["-map".into(), "0:v".into(), "-map".into(), "1:a".into()]);
    match &choice.kind {
        EncoderKind::Nvenc => {
            args.extend(["-c:v".into(), choice.name.clone(), "-preset".into(), "p4".into(), "-cq".into(), "24".into()]);
        }
        EncoderKind::Vaapi { .. } => {
            args.extend([
                "-vf".into(),
                "format=nv12,hwupload".into(),
                "-c:v".into(),
                choice.name.clone(),
                "-qp".into(),
                "26".into(),
            ]);
        }
        EncoderKind::MediaFoundation => {
            args.extend(["-c:v".into(), choice.name.clone(), "-b:v".into(), "6M".into()]);
        }
        EncoderKind::Software => {
            args.extend([
                "-c:v".into(),
                "libx264".into(),
                "-preset".into(),
                "ultrafast".into(),
                "-crf".into(),
                "16".into(),
                "-pix_fmt".into(),
                "yuv420p".into(),
            ]);
        }
    }
    args.extend([
        "-c:a".into(),
        "aac".into(),
        "-b:a".into(),
        "256k".into(),
        "-ar".into(),
        "48000".into(),
        "-ac".into(),
        audio.channels.to_string(),
        "-movflags".into(),
        "+faststart".into(),
        // NOTE: no `-shortest`. Both streams are padded to the same length
        // by the pts-driven writer (video: frame dups, audio: silence), so
        // truncation would only hide writer bugs.
        output.to_string_lossy().into_owned(),
    ]);
    args
}

/// Counters and file facts reported by [`RunningRecorder::stop`].
#[derive(Debug, Clone)]
pub struct RecordingStats {
    pub encoder_name: String,
    pub output: PathBuf,
    pub bytes: u64,
    /// Frames emitted to ffmpeg, including gap-duplicates and finalize pad.
    pub frames_written: u64,
    /// Frames duplicated to hold CFR over capture gaps (subset of written).
    pub duplicated_frames: u64,
    /// Late frames dropped by the scheduler (subset of *not* written).
    pub late_frames_dropped: u64,
    /// Pushes dropped on backpressure (caller too fast), never emitted.
    pub frames_dropped: u64,
    /// Staged frames dropped under stdin backpressure (CFR-safe, counted).
    pub staged_frames_dropped: u64,
    pub audio_samples_written: u64,
    /// Trailing silence samples padded at finalize.
    pub audio_silence_padded: u64,
    pub audio_chunks_dropped: u64,
    /// Pre-connection PCM chunks dropped at the pending cap.
    pub audio_pending_dropped: u64,
    /// A/V durations derived from counters (what alignment is checked on).
    pub video_ms: u64,
    pub audio_ms: u64,
}

enum WriterVideoMsg {
    Frame(Vec<u8>, u64),
}

/// A live recording. Feed frames + PCM, then `stop()` for finalization.
///
/// Video and audio travel on SEPARATE channels: every writer iteration
/// drains all available audio first, then at most one video frame, so audio
/// bytes always reach ffmpeg promptly even behind a video backlog (ffmpeg
/// probes audio before it consumes video in bulk; FIFO-ing audio behind
/// video deadlocks that probe).
pub struct RunningRecorder {
    video_tx: Option<crossbeam_channel::Sender<WriterVideoMsg>>,
    audio_tx: Option<crossbeam_channel::Sender<Vec<i16>>>,
    writer: Option<std::thread::JoinHandle<WriterOutcome>>,
    output: PathBuf,
    encoder_name: String,
    video: VideoParams,
    audio: AudioParams,
    frames_dropped: Arc<AtomicU64>,
    audio_dropped: Arc<AtomicU64>,
}

struct WriterOutcome {
    frames_written: u64,
    duplicated_frames: u64,
    late_frames_dropped: u64,
    staged_frames_dropped: u64,
    audio_samples: u64,
    audio_silence_padded: u64,
    audio_pending_dropped: u64,
    exit_ok: bool,
    stderr_tail: String,
}

impl RunningRecorder {
    /// Push one RGB24 frame (`width*height*3` bytes) stamped with its
    /// capture `pts_us` (MediaClock). The writer maps pts to CFR indices:
    /// gaps are filled by duplicating the previous frame, late frames are
    /// dropped. Bounded backpressure: counts a drop instead of stalling the
    /// caller past [`PUSH_TIMEOUT`].
    pub fn push_video(&self, rgb: &[u8], pts_us: u64) -> Result<(), String> {
        let expect = self.video.width as usize * self.video.height as usize * 3;
        if rgb.len() < expect {
            return Err(format!("frame short: {} < {expect}", rgb.len()));
        }
        let tx = self.video_tx.as_ref().ok_or_else(|| "recorder stopped".to_string())?;
        match tx.send_timeout(WriterVideoMsg::Frame(rgb[..expect].to_vec(), pts_us), PUSH_TIMEOUT) {
            Ok(()) => Ok(()),
            Err(crossbeam_channel::SendTimeoutError::Timeout(_)) => {
                self.frames_dropped.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            Err(crossbeam_channel::SendTimeoutError::Disconnected(_)) => {
                Err("writer thread gone".to_string())
            }
        }
    }

    /// Push interleaved i16 PCM at the session rate/channel count. Audio is
    /// drained ahead of video every writer iteration, so push promptly and
    /// often — ffmpeg probes the audio input before consuming video in bulk.
    pub fn push_audio(&self, pcm: &[i16]) -> Result<(), String> {
        let tx = self.audio_tx.as_ref().ok_or_else(|| "recorder stopped".to_string())?;
        match tx.send_timeout(pcm.to_vec(), PUSH_TIMEOUT) {
            Ok(()) => Ok(()),
            Err(crossbeam_channel::SendTimeoutError::Timeout(_)) => {
                self.audio_dropped.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            Err(crossbeam_channel::SendTimeoutError::Disconnected(_)) => {
                Err("writer thread gone".to_string())
            }
        }
    }

    /// Close inputs, finalize ffmpeg, return stats. Never hangs: ffmpeg gets
    /// [`FINALIZE_TIMEOUT`] to flush, then is killed and the error surfaces.
    pub fn stop(mut self) -> Result<RecordingStats, String> {
        drop(self.video_tx.take());
        drop(self.audio_tx.take());
        let outcome = match self.writer.take() {
            Some(h) => h.join().map_err(|_| "writer thread panicked".to_string())?,
            None => return Err("recorder already stopped".to_string()),
        };
        if !outcome.exit_ok {
            return Err(format!("ffmpeg failed: {}", outcome.stderr_tail));
        }
        let bytes = std::fs::metadata(&self.output)
            .map(|m| m.len())
            .unwrap_or(0);
        let divisor = u64::from(self.audio.sample_rate.max(1)) * u64::from(self.audio.channels.max(1));
        Ok(RecordingStats {
            encoder_name: self.encoder_name.clone(),
            output: self.output.clone(),
            bytes,
            frames_written: outcome.frames_written,
            duplicated_frames: outcome.duplicated_frames,
            late_frames_dropped: outcome.late_frames_dropped,
            frames_dropped: self.frames_dropped.load(Ordering::Relaxed),
            staged_frames_dropped: outcome.staged_frames_dropped,
            audio_samples_written: outcome.audio_samples,
            audio_silence_padded: outcome.audio_silence_padded,
            audio_chunks_dropped: self.audio_dropped.load(Ordering::Relaxed),
            audio_pending_dropped: outcome.audio_pending_dropped,
            video_ms: outcome.frames_written * 1000 / u64::from(self.video.fps.max(1)),
            audio_ms: outcome.audio_samples * 1000 / divisor,
        })
    }
}

/// Start a recording to `output` (parent dirs created). `choice = None`
/// runs the real probe and takes the winner.
pub fn start_recording(
    output: PathBuf,
    video: VideoParams,
    audio: AudioParams,
    choice: Option<EncoderChoice>,
) -> Result<RunningRecorder, String> {
    if video.width == 0 || video.height == 0 || video.fps == 0 {
        return Err("video params must be non-zero".to_string());
    }
    if audio.sample_rate == 0 || audio.channels == 0 {
        return Err("audio params must be non-zero".to_string());
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    let choice = choice.unwrap_or_else(select_encoder);

    // Loopback audio: we listen, ffmpeg (client) connects to us.
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("bind audio socket: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("nonblocking listen: {e}"))?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();

    let args = build_ffmpeg_args(&choice, &video, &audio, port, &output);
    eprintln!("recorder: {} {}", ffmpeg_path(), args.join(" "));
    let mut child: Child = Command::new(ffmpeg_path())
        .args(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn {}: {e}", ffmpeg_path()))?;
    let stdin = child.stdin.take().ok_or_else(|| "no stdin".to_string())?;
    let stderr = child.stderr.take();

    // Cap stderr memory: keep only the tail for failure reports.
    let stderr_tail = Arc::new(parking_lot::Mutex::new(Vec::<u8>::new()));
    if let Some(stderr) = stderr {
        let tail = stderr_tail.clone();
        std::thread::Builder::new()
            .name("lenspeak-ffmpeg-stderr".to_string())
            .spawn(move || {
                use std::io::Read as _;
                let mut buf = [0u8; 4096];
                let mut reader = stderr;
                loop {
                    match reader.read(&mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            let mut t = tail.lock();
                            t.extend_from_slice(&buf[..n]);
                            let overflow = t.len().saturating_sub(8192);
                            if overflow > 0 {
                                t.drain(..overflow);
                            }
                        }
                    }
                }
            })
            .map_err(|e| format!("spawn stderr thread: {e}"))?;
    }

    let (video_tx, video_rx) = crossbeam_channel::bounded::<WriterVideoMsg>(VIDEO_QUEUE_DEPTH);
    let (audio_tx, audio_rx) = crossbeam_channel::bounded::<Vec<i16>>(AUDIO_QUEUE_DEPTH);
    let tail_writer = stderr_tail.clone();
    let writer = std::thread::Builder::new()
        .name("lenspeak-recorder".to_string())
        .spawn(move || {
            run_writer(child, stdin, listener, video_rx, audio_rx, &tail_writer, video, audio)
        })
        .map_err(|e| format!("spawn writer thread: {e}"))?;

    // Early failure check: a broken ffmpeg binary or bad argv dies within
    // ~2 s. We deliberately do NOT wait for the audio connection here —
    // ffmpeg only connects it after probing the flowing video input, so a
    // readiness gate would deadlock against the first push.
    let deadline = Instant::now() + Duration::from_secs(2);
    while !writer.is_finished() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    if writer.is_finished() {
        let outcome = writer.join().map_err(|_| "writer panicked".to_string())?;
        return Err(format!("ffmpeg exited early: {}", outcome.stderr_tail));
    }
    Ok(RunningRecorder {
        video_tx: Some(video_tx),
        audio_tx: Some(audio_tx),
        writer: Some(writer),
        output,
        encoder_name: choice.name.clone(),
        video,
        audio,
        frames_dropped: Arc::new(AtomicU64::new(0)),
        audio_dropped: Arc::new(AtomicU64::new(0)),
    })
}

/// Put `stdin` in non-blocking mode (unix only). The writer then stages
/// video in memory (bounded, drop-oldest) and can always service audio, so
/// a backpressured ffmpeg can never wedge the writer. Non-unix builds keep
/// blocking stdin and rely on audio-priority draining instead.
#[cfg(unix)]
fn set_stdin_nonblocking(stdin: &ChildStdin) -> bool {
    use std::os::unix::io::AsRawFd;
    let fd = stdin.as_raw_fd();
    // SAFETY: fcntl on our own pipe fd with integer args.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return false;
    }
    unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) >= 0 }
}

/// Writer thread body. Returns only after the child exited (or was killed).
///
/// Deadlock discipline: ffmpeg opens and PROBES the video pipe before it
/// even attempts the audio TCP connection, and probes the audio input before
/// consuming video in bulk. The writer therefore (a) drains ALL available
/// audio before each video frame, and (b) never blocks on a full stdin pipe:
/// stdin is non-blocking and video stages in a bounded drop-oldest buffer.
/// Every iteration also flushes staged bytes, so either stream always makes
/// progress while the other waits.
///
/// Drift discipline: every video message carries capture `pts_us`; a
/// [`CfrScheduler`] maps it to a CFR index, duplicating the previous frame
/// over gaps and dropping late frames. At finalize the shorter stream is
/// padded (video: frame dups, audio: silence) so both match with no
/// `-shortest` truncation.
#[allow(clippy::too_many_arguments)]
fn run_writer(
    mut child: Child,
    mut stdin: ChildStdin,
    listener: TcpListener,
    video_rx: crossbeam_channel::Receiver<WriterVideoMsg>,
    audio_rx: crossbeam_channel::Receiver<Vec<i16>>,
    stderr_tail: &Arc<parking_lot::Mutex<Vec<u8>>>,
    video: VideoParams,
    audio: AudioParams,
) -> WriterOutcome {
    #[cfg(unix)]
    let nonblocking = set_stdin_nonblocking(&stdin);
    #[cfg(not(unix))]
    let nonblocking = false;
    if !nonblocking {
        eprintln!("recorder: stdin blocking fallback (non-unix or fcntl failed)");
    }

    let done = Arc::new(AtomicBool::new(false));
    let (audio_tx_conn, audio_rx_conn) = std::sync::mpsc::sync_channel::<std::net::TcpStream>(1);
    let accept_done = done.clone();
    std::thread::Builder::new()
        .name("lenspeak-recorder-accept".to_string())
        .spawn(move || {
            while !accept_done.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        stream.set_nodelay(true).ok();
                        let _ = stream.set_nonblocking(false);
                        let _ = audio_tx_conn.try_send(stream);
                        break;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        })
        .ok();

    let mut sched = CfrScheduler::new(video.fps);
    let mut last_frame: Option<Vec<u8>> = None;
    let mut audio_stream: Option<std::net::TcpStream> = None;
    // PCM waiting for the audio connection (bounded, oldest dropped).
    let mut pending: std::collections::VecDeque<Vec<i16>> = std::collections::VecDeque::new();
    // Unsent video under stdin backpressure: (bytes, offset, is_dup).
    let mut staging: std::collections::VecDeque<(Vec<u8>, usize, bool)> =
        std::collections::VecDeque::new();
    let mut staged_bytes = 0usize;
    let mut audio_samples = 0u64;
    let mut flushed_frames = 0u64;
    let mut flushed_dups = 0u64;
    let mut staged_frames_dropped = 0u64;
    let mut last_complete_frame: Option<Vec<u8>> = None;

    // Blocking PCM write; returns false when the child is gone.
    fn write_pcm(stream: &mut std::net::TcpStream, pcm: &[i16], count: &mut u64) -> bool {
        use std::io::Write as _;
        let mut bytes = Vec::with_capacity(pcm.len() * 2);
        for s in pcm {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        if stream.write_all(&bytes).is_err() {
            return false;
        }
        *count += pcm.len() as u64;
        true
    }

    // Stage one frame for non-blocking flush; drop oldest whole frames past
    // the byte cap (CFR-safe: later pts re-anchor the index).
    fn stage_frame(
        staging: &mut std::collections::VecDeque<(Vec<u8>, usize, bool)>,
        staged_bytes: &mut usize,
        staged_dropped: &mut u64,
        frame: Vec<u8>,
        is_dup: bool,
    ) {
        *staged_bytes += frame.len();
        staging.push_back((frame, 0, is_dup));
        while *staged_bytes > STAGE_BYTE_CAP {
            if let Some((old, off, _)) = staging.pop_front() {
                *staged_bytes -= old.len() - off;
                *staged_dropped += 1;
            } else {
                break;
            }
        }
    }

    // Flush staged bytes; false on fatal (non-WouldBlock) error. Remainder
    // stays staged. On the blocking fallback, one partial frame per call.
    fn flush_staging(
        nonblocking: bool,
        stdin: &mut ChildStdin,
        staging: &mut std::collections::VecDeque<(Vec<u8>, usize, bool)>,
        staged_bytes: &mut usize,
        flushed: &mut u64,
        flushed_dups: &mut u64,
        last_complete: &mut Option<Vec<u8>>,
    ) -> bool {
        use std::io::Write as _;
        while let Some((buf, off, is_dup)) = staging.front_mut() {
            let is_dup = *is_dup;
            match stdin.write(&buf[*off..]) {
                Ok(0) => return false, // pipe closed: child gone
                Ok(n) => {
                    *off += n;
                    *staged_bytes -= n;
                    if *off == buf.len() {
                        let (done_frame, _, _) = staging.pop_front().expect("front checked");
                        *flushed += 1;
                        if is_dup {
                            *flushed_dups += 1;
                        }
                        *last_complete = Some(done_frame);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => return true,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return false,
            }
            if !nonblocking {
                break; // blocking fallback: one frame per iteration
            }
        }
        true
    }

    let mut video_done = false;
    let mut audio_done = false;
    let mut audio_pending_dropped = 0u64;
    let mut spin = 0u64;
    // Noisy loop tracing, off unless explicitly enabled (used to diagnose a
    // staging stall: staged bytes that never drain while ffmpeg is wedged).
    let trace = std::env::var("LENSPEAK_DEBUG_RECORDER").is_ok();
    // Watchdog: once both producers are gone, the drain must finish quickly.
    // If ffmpeg wedges mid-stream the loop would otherwise spin forever on
    // an undrainable remainder; time out into finalize (EOF + kill + stderr).
    let mut drain_start: Option<Instant> = None;
    loop {
        spin += 1;
        if trace && spin.is_multiple_of(2000) {
            eprintln!(
                "recorder writer: staged={staged_bytes}B pending={} stream={} video_done={video_done} audio_done={audio_done} flushed={flushed_frames}",
                pending.len(),
                audio_stream.is_some(),
            );
        }
        // Liveness first: if ffmpeg died, stop feeding immediately and go
        // finalize (which surfaces the stderr tail). Checked every
        // iteration regardless of queue state — otherwise a dead child with
        // buffered data spins forever.
        if let Ok(Some(_)) = child.try_wait() {
            break;
        }
        // Opportunistically pick up the accepted connection.
        if audio_stream.is_none() {
            if let Ok(stream) = audio_rx_conn.try_recv() {
                // Flush everything buffered while ffmpeg was probing video.
                let mut stream = stream;
                // Bound every socket write: a ffmpeg that stops reading
                // must surface as an error via finalize, never hang the
                // writer (and with it, stop()) forever.
                stream.set_write_timeout(Some(Duration::from_secs(2))).ok();
                let mut failed = false;
                while let Some(chunk) = pending.pop_front() {
                    if !write_pcm(&mut stream, &chunk, &mut audio_samples) {
                        failed = true;
                        break;
                    }
                }
                if !failed {
                    audio_stream = Some(stream);
                } else {
                    break; // socket died on flush; finalize.
                }
            }
        }
        // Audio first: drain everything available so the audio probe (which
        // gates ffmpeg's video consumption) completes promptly.
        let mut audio_alive = true;
        loop {
            match audio_rx.try_recv() {
                Ok(pcm) => {
                    if let Some(stream) = audio_stream.as_mut() {
                        if !write_pcm(stream, &pcm, &mut audio_samples) {
                            audio_alive = false;
                            break;
                        }
                    } else {
                        pending.push_back(pcm);
                        let mut pending_bytes: usize =
                            pending.iter().map(Vec::len).sum::<usize>() * 2;
                        while (pending.len() > 512 || pending_bytes > 8 * 1024 * 1024)
                            && !pending.is_empty()
                        {
                            if let Some(old) = pending.pop_front() {
                                pending_bytes -= old.len() * 2;
                                audio_pending_dropped += 1;
                            }
                        }
                    }
                }
                Err(crossbeam_channel::TryRecvError::Empty) => break,
                Err(crossbeam_channel::TryRecvError::Disconnected) => {
                    audio_done = true;
                    break;
                }
            }
        }
        if !audio_alive {
            break; // ffmpeg died on audio; finalize.
        }
        // Then at most one video frame per iteration.
        if !video_done {
            match video_rx.recv_timeout(Duration::from_millis(10)) {
                Ok(WriterVideoMsg::Frame(rgb, pts_us)) => match sched.decide(pts_us) {
                    CfrDecision::Drop => {}
                    CfrDecision::Write { duplicates } => {
                        if duplicates > 0 {
                            if let Some(prev) = last_frame.clone() {
                                for _ in 0..duplicates {
                                    stage_frame(
                                        &mut staging,
                                        &mut staged_bytes,
                                        &mut staged_frames_dropped,
                                        prev.clone(),
                                        true,
                                    );
                                }
                            }
                        }
                        stage_frame(
                            &mut staging,
                            &mut staged_bytes,
                            &mut staged_frames_dropped,
                            rgb.clone(),
                            false,
                        );
                        last_frame = Some(rgb);
                    }
                },
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                    video_done = true;
                }
            }
        }
        if !flush_staging(
            nonblocking,
            &mut stdin,
            &mut staging,
            &mut staged_bytes,
            &mut flushed_frames,
            &mut flushed_dups,
            &mut last_complete_frame,
        ) {
            break; // child gone; finalize reports it.
        }
        if video_done && audio_done && pending.is_empty() && staging.is_empty() {
            break;
        }
        if video_done && audio_done {
            let t0 = *drain_start.get_or_insert_with(Instant::now);
            if t0.elapsed() > Duration::from_secs(15) {
                eprintln!("recorder writer: drain watchdog fired (wedged ffmpeg?)");
                break;
            }
        }
    }
    done.store(true, Ordering::Relaxed);

    // Finalize: pad the shorter stream so both match with no truncation.
    // All math uses ACTUAL flushed frames, so staged drops can never desync.
    //
    // Deadlock discipline: ffmpeg interleaves by timestamp and may park its
    // reader on EITHER input while the other has data waiting. Padding one
    // stream to completion first wedges exactly then — the pipe/socket
    // fills, writes stall, EOFs never happen, and the writer spins until
    // killed. Padding therefore alternates one video dup with a short audio
    // silence chunk so both of ffmpeg's readers stay fed. Every wait is
    // deadline-bounded and ffmpeg liveness is checked each round: a wedged
    // ffmpeg breaks out to EOF + finalize_child (which reports the stderr
    // tail) instead of hanging stop().
    let finalize_deadline = Instant::now() + Duration::from_secs(20);
    let rate = u64::from(audio.sample_rate.max(1));
    let channels = u64::from(audio.channels.max(1));
    let audio_ms = audio_samples * 1000 / (rate * channels);
    let video_ms = flushed_frames * 1000 / u64::from(video.fps.max(1));
    eprintln!("recorder finalize: video={video_ms}ms ({flushed_frames} frames) audio={audio_ms}ms");
    let mut video_dups_left = if audio_ms > video_ms {
        let target = audio_ms * u64::from(video.fps.max(1)) / 1000;
        let dups = target.saturating_sub(flushed_frames);
        eprintln!("recorder finalize: padding {dups} video dups (interleaved)");
        if last_complete_frame.as_ref().or(last_frame.as_ref()).is_none() {
            0
        } else {
            dups
        }
    } else {
        0
    };
    let mut silence_left = if video_ms > audio_ms {
        let target_samples = flushed_frames * rate * channels / u64::from(video.fps.max(1));
        let pad = target_samples.saturating_sub(audio_samples);
        eprintln!("recorder finalize: padding {pad} silence samples (interleaved)");
        pad
    } else {
        0
    };
    // Silence padding needs a live audio socket; without one (ffmpeg died
    // early, connection never picked up) skip it — finalize reports.
    if silence_left > 0 && audio_stream.is_none() {
        eprintln!("recorder finalize: no audio socket, skipping silence pad");
        silence_left = 0;
    }
    let pad_frame: Option<&Vec<u8>> = last_complete_frame.as_ref().or(last_frame.as_ref());
    if video_dups_left > 0 && pad_frame.is_none() {
        video_dups_left = 0;
    }
    let mut extra_video_dups = 0u64;
    let mut silence_padded = 0u64;
    let zeros = vec![0i16; 9600 * channels as usize]; // 0.2 s per round
    let mut dup_off = 0usize; // resume offset for a WouldBlock-stalled dup
    while (video_dups_left > 0 || silence_left > 0) && Instant::now() < finalize_deadline {
        // ffmpeg died mid-padding: stop feeding, let finalize report it.
        if child.try_wait().map(|o| o.is_some()).unwrap_or(true) {
            eprintln!("recorder finalize: child died during pad");
            break;
        }
        let mut progressed = false;
        if video_dups_left > 0 {
            if let Some(prev) = pad_frame {
                use std::io::Write as _;
                // One bounded pass per round; the offset persists so a
                // WouldBlock stall resumes mid-frame instead of corrupting.
                let mut spins = 0;
                while dup_off < prev.len() && spins < 64 {
                    spins += 1;
                    match stdin.write(&prev[dup_off..]) {
                        Ok(0) => {
                            video_dups_left = 0;
                            silence_left = 0;
                            break;
                        }
                        Ok(n) => {
                            dup_off += n;
                            progressed = true;
                        }
                        Err(e)
                            if e.kind() == std::io::ErrorKind::WouldBlock
                                || e.kind() == std::io::ErrorKind::Interrupted =>
                        {
                            break;
                        }
                        Err(_) => {
                            video_dups_left = 0;
                            silence_left = 0;
                            break;
                        }
                    }
                }
                if dup_off == prev.len() {
                    dup_off = 0;
                    video_dups_left -= 1;
                    extra_video_dups += 1;
                    progressed = true;
                }
            } else {
                video_dups_left = 0;
            }
        }
        if silence_left > 0 {
            if let Some(stream) = audio_stream.as_mut() {
                let n = silence_left.min(zeros.len() as u64) as usize;
                if write_pcm(stream, &zeros[..n], &mut audio_samples) {
                    silence_left -= n as u64;
                    silence_padded += n as u64;
                    progressed = true;
                } else {
                    eprintln!("recorder finalize: audio socket dead during pad");
                    silence_left = 0;
                }
            } else {
                silence_left = 0;
            }
        }
        if !progressed {
            // Neither reader is accepting: brief backoff, deadline bounds it.
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    if video_dups_left > 0 || silence_left > 0 {
        eprintln!("recorder finalize: pad deadline hit, EOFing anyway");
    }

    // Restore blocking mode before EOF so close semantics are normal.
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        let fd = stdin.as_raw_fd();
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags >= 0 {
            unsafe { libc::fcntl(fd, libc::F_SETFL, flags & !libc::O_NONBLOCK) };
        }
    }
    drop(stdin); // EOF video
    drop(audio_stream); // EOF audio (closes the accepted socket)
    let tail = String::from_utf8_lossy(&stderr_tail.lock()).into_owned();
    finalize_child(
        &mut child,
        FinalizeReport {
            frames_written: flushed_frames + extra_video_dups,
            duplicated_frames: flushed_dups + extra_video_dups,
            late_frames_dropped: sched.dropped_late(),
            audio_samples,
            audio_silence_padded: silence_padded,
            staged_frames_dropped,
            audio_pending_dropped,
            stderr_tail: tail,
        },
    )
}
/// Counters handed to [`finalize_child`] after the writer loop drains.
struct FinalizeReport {
    frames_written: u64,
    duplicated_frames: u64,
    late_frames_dropped: u64,
    audio_samples: u64,
    audio_silence_padded: u64,
    staged_frames_dropped: u64,
    audio_pending_dropped: u64,
    stderr_tail: String,
}

fn finalize_child(child: &mut Child, report: FinalizeReport) -> WriterOutcome {
    let FinalizeReport {
        frames_written,
        duplicated_frames,
        late_frames_dropped,
        audio_samples,
        audio_silence_padded,
        staged_frames_dropped,
        audio_pending_dropped,
        stderr_tail,
    } = report;
    let deadline = Instant::now() + FINALIZE_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                return WriterOutcome {
                    frames_written,
                    duplicated_frames,
                    late_frames_dropped,
                    staged_frames_dropped,
                    audio_samples,
                    audio_silence_padded,
                    audio_pending_dropped,
                    exit_ok: status.success(),
                    stderr_tail: stderr_tail.clone(),
                };
            }
            Ok(None) => {
                if Instant::now() > deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return WriterOutcome {
                        frames_written,
                        duplicated_frames,
                        late_frames_dropped,
                        staged_frames_dropped,
                        audio_samples,
                        audio_silence_padded,
                        audio_pending_dropped,
                        exit_ok: false,
                        stderr_tail: format!(
                            "ffmpeg did not exit after EOF; killed. stderr: {stderr_tail}"
                        ),
                    };
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(e) => {
                return WriterOutcome {
                    frames_written,
                    duplicated_frames,
                    late_frames_dropped,
                    staged_frames_dropped,
                    audio_samples,
                    audio_silence_padded,
                    audio_pending_dropped,
                    exit_ok: false,
                    stderr_tail: format!("wait: {e}"),
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arg_builder_software_uses_ultrafast_crf16() {
        let args = build_ffmpeg_args(
            &EncoderChoice::software_fallback(),
            &VideoParams { width: 1920, height: 1080, fps: 30 },
            &AudioParams::stereo_48k(),
            45678,
            Path::new("/tmp/out.mp4"),
        );
        let joined = args.join(" ");
        for needle in [
            "-f rawvideo",
            "-pix_fmt rgb24",
            "-s 1920x1080",
            "pipe:0",
            "tcp://127.0.0.1:45678",
            "-c:v libx264",
            "-preset ultrafast",
            "-crf 16",
            "-pix_fmt yuv420p",
            "-c:a aac",
            "-b:a 256k",
            "-ar 48000",
            "+faststart",
            "/tmp/out.mp4",
        ] {
            assert!(joined.contains(needle), "missing {needle} in: {joined}");
        }
        // No truncation flag: both streams are padded to equal length.
        assert!(!joined.split_whitespace().any(|w| w == "-shortest"), "{joined}");
    }

    #[test]
    fn arg_builder_vaapi_has_hwupload_and_device() {
        let choice = EncoderChoice {
            name: "h264_vaapi".to_string(),
            kind: EncoderKind::Vaapi {
                render_device: "/dev/dri/renderD129".to_string(),
            },
        };
        let args = build_ffmpeg_args(
            &choice,
            &VideoParams { width: 1280, height: 720, fps: 30 },
            &AudioParams::stereo_48k(),
            1,
            Path::new("o.mp4"),
        );
        let joined = args.join(" ");
        assert!(joined.contains("-init_hw_device vaapi=va:/dev/dri/renderD129"), "{joined}");
        assert!(joined.contains("format=nv12,hwupload"), "{joined}");
        assert!(joined.contains("-c:v h264_vaapi"), "{joined}");
        assert!(!joined.contains("libx264"), "{joined}");
    }

    #[test]
    fn probe_returns_spec_order() {
        // Order property: any nvenc comes before any vaapi before libx264.
        let choices = probe_encoders();
        assert!(!choices.is_empty(), "no encoder passed — is ffmpeg broken?");
        let rank = |c: &EncoderChoice| match &c.kind {
            EncoderKind::Nvenc => 0,
            EncoderKind::Vaapi { .. } => 1,
            EncoderKind::MediaFoundation => 2,
            EncoderKind::Software => 3,
        };
        let mut last = 0;
        for c in &choices {
            assert!(rank(c) >= last, "probe order violated: {choices:?}");
            last = rank(c);
        }
        eprintln!("probe winners: {:?}", choices.iter().map(|c| &c.name).collect::<Vec<_>>());
    }

    #[test]
    fn render_device_discovery() {
        let devs = render_devices();
        eprintln!("render nodes: {devs:?}");
        #[cfg(target_os = "linux")]
        assert!(
            devs.iter().any(|d| d.starts_with("/dev/dri/renderD")),
            "expected at least one render node"
        );
    }

    fn scratch_file(name: &str) -> std::path::PathBuf {
        let dir = std::env::var("LENSPEAK_SCRATCH")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir());
        let _ = std::fs::create_dir_all(&dir);
        dir.join(name)
    }

    /// (a) Scheduler unit test: gaps duplicate, bursts drop, jitter holds.
    #[test]
    fn cfr_scheduler_gap_burst_jitter() {
        // Pure index math first.
        assert_eq!(CfrScheduler::target_index(0, 0, 10), 0);
        assert_eq!(CfrScheduler::target_index(0, 100_000, 10), 1);
        assert_eq!(CfrScheduler::target_index(1_000_000, 1_100_000, 10), 1);
        assert_eq!(CfrScheduler::target_index(0, 150_000, 10), 2); // rounds up
        assert_eq!(CfrScheduler::target_index(0, 140_000, 10), 1); // rounds down
        assert_eq!(CfrScheduler::target_index(5_000, 3_000, 30), 0); // pre-t0 saturates

        // fps=10 (100 ms frames). First frame anchors and always writes.
        let mut s = CfrScheduler::new(10);
        assert_eq!(s.decide(0), CfrDecision::Write { duplicates: 0 });
        assert_eq!(s.written(), 1);
        // On-time second frame: no dup.
        assert_eq!(s.decide(100_000), CfrDecision::Write { duplicates: 0 });
        // Jitter (+15 ms / +40 ms): absorbed, still no dup.
        assert_eq!(s.decide(215_000), CfrDecision::Write { duplicates: 0 });
        assert_eq!(s.decide(340_000), CfrDecision::Write { duplicates: 0 });
        assert_eq!(s.written(), 4);
        // 1 s gap: next frame at 1.34 s -> index 13 -> 9 duplicates.
        assert_eq!(
            s.decide(1_340_000),
            CfrDecision::Write { duplicates: 9 }
        );
        assert_eq!(s.written(), 14);
        assert_eq!(s.duplicated(), 9);
        // Burst of already-covered frames: all dropped.
        for late in [1_200_000, 900_000, 1_340_000, 0] {
            assert_eq!(s.decide(late), CfrDecision::Drop, "pts {late}");
        }
        assert_eq!(s.dropped_late(), 4);
        assert_eq!(s.written(), 14);
        // Resume on time: index 14 == written -> plain write.
        assert_eq!(s.decide(1_400_000), CfrDecision::Write { duplicates: 0 });
        assert_eq!(s.video_ms(), 1500);
        // Padding math: 2.0 s of audio needs 5 more frames here.
        assert_eq!(s.duplicates_to_reach_ms(2000), 5);
        assert_eq!(s.duplicates_to_reach_ms(1000), 0); // audio shorter: no-op
    }

    /// End-to-end recorder smoke test with synthetic inputs (no camera):
    /// 1 s at 160x120/15 fps + 48 kHz sine, forced libx264, then ffprobe the
    /// file for H.264 + AAC, non-zero frames, and aligned A/V durations.
    #[test]
    fn synthetic_record_produces_muxed_mp4() {
        let out = scratch_file("lenspeak_m4_recorder_smoke.mp4");
        let _ = std::fs::remove_file(&out);
        let video = VideoParams { width: 160, height: 120, fps: 15 };
        let audio = AudioParams::stereo_48k();
        let rec = start_recording(out.clone(), video, audio, Some(EncoderChoice::software_fallback()))
            .expect("start_recording failed");
        // 15 video frames of gradient + matching sine audio, exact 1/15 s pts.
        for i in 0..15u32 {
            let mut frame = vec![0u8; 160 * 120 * 3];
            for (p, px) in frame.chunks_mut(3).enumerate() {
                let x = (p % 160) as u8;
                px[0] = x.wrapping_add(i as u8 * 7);
                px[1] = 100;
                px[2] = 200;
            }
            rec.push_video(&frame, u64::from(i) * 1_000_000 / 15)
                .expect("push_video");
            // 1/15 s of 440 Hz sine per video frame, stereo.
            let n = 48_000 / 15;
            let mut pcm = Vec::with_capacity(n * 2);
            for s in 0..n {
                let t = (i as usize * n + s) as f32 / 48_000.0;
                let v = (f32::sin(t * 440.0 * 2.0 * std::f32::consts::PI) * 12000.0) as i16;
                pcm.push(v);
                pcm.push(v);
            }
            rec.push_audio(&pcm).expect("push_audio");
        }
        let stats = rec.stop().expect("stop failed");
        eprintln!("{stats:?}");
        assert!(stats.bytes > 10_000, "file suspiciously small: {}", stats.bytes);
        assert_eq!(stats.frames_written, 15);
        assert_eq!(stats.duplicated_frames, 0, "exact pts must not duplicate");
        assert_eq!(stats.audio_samples_written, 15 * 6400);
        let (vms, ams) = (stats.video_ms, stats.audio_ms);
        assert!((vms as i64 - ams as i64).abs() < 300, "A/V drift: {vms} vs {ams}");

        let probe = Command::new("ffprobe")
            .args([
                "-v", "error",
                "-show_entries", "stream=codec_name,width,height",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1",
            ])
            .arg(&out)
            .output()
            .expect("ffprobe missing");
        assert!(probe.status.success(), "ffprobe failed");
        let text = String::from_utf8_lossy(&probe.stdout);
        eprintln!("ffprobe:\n{text}");
        assert!(text.contains("codec_name=h264"), "no h264 stream:\n{text}");
        assert!(text.contains("codec_name=aac"), "no aac stream:\n{text}");
        let _ = std::fs::remove_file(&out);
    }

    fn ffprobe_stream_duration(path: &std::path::Path, stream: &str) -> f64 {
        let out = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                stream,
                "-show_entries",
                "stream=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
            ])
            .arg(path)
            .output()
            .expect("ffprobe duration failed");
        assert!(out.status.success(), "ffprobe {stream} failed");
        String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse()
            .unwrap_or(-1.0)
    }

    /// (b) Gap integration test: 20 real frames whose pts span 3 s with a
    /// 1 s hole in the middle, plus a full 3 s 48 kHz sine. The writer must
    /// duplicate 10 frames; ffprobe video duration must be ≈ audio duration
    /// ≈ 3 s with no `-shortest` in the pipeline.
    #[test]
    fn gap_pts_duplicate_to_wall_duration() {
        let out = scratch_file("lenspeak_m4_recorder_gap.mp4");
        let _ = std::fs::remove_file(&out);
        let video = VideoParams { width: 160, height: 120, fps: 10 };
        let audio = AudioParams::stereo_48k();
        let rec = start_recording(out.clone(), video, audio, Some(EncoderChoice::software_fallback()))
            .expect("start_recording failed");
        // Frames at 0.0–0.9 s and 2.0–2.9 s (10 missing indices in between).
        let mut pushed = 0u32;
        for k in 0..30u32 {
            if (10..20).contains(&k) {
                continue; // the dropped second
            }
            let frame = vec![k as u8; 160 * 120 * 3];
            rec.push_video(&frame, u64::from(k) * 100_000).expect("push_video");
            pushed += 1;
        }
        assert_eq!(pushed, 20);
        // Full 3 s of sine, pushed in 0.25 s stereo chunks.
        let mut phase = 0usize;
        for _ in 0..12 {
            let mut pcm = Vec::with_capacity(12_000 * 2);
            for s in 0..12_000 {
                let t = (phase + s) as f32 / 48_000.0;
                let v = (f32::sin(t * 440.0 * 2.0 * std::f32::consts::PI) * 8000.0) as i16;
                pcm.push(v);
                pcm.push(v);
            }
            phase += 12_000;
            rec.push_audio(&pcm).expect("push_audio");
        }
        let stats = rec.stop().expect("stop failed");
        eprintln!("{stats:?}");
        assert_eq!(stats.frames_written, 30, "20 pushed + 10 dups = 30");
        assert_eq!(stats.duplicated_frames, 10);
        assert_eq!(stats.late_frames_dropped, 0);
        assert_eq!(stats.audio_silence_padded, 0, "full audio needs no pad");

        let (dv, da) = (
            ffprobe_stream_duration(&out, "v:0"),
            ffprobe_stream_duration(&out, "a:0"),
        );
        eprintln!("gap test durations: video={dv:.3}s audio={da:.3}s");
        assert!((dv - 3.0).abs() < 0.15, "video should span 3 s, got {dv}");
        assert!((da - 3.0).abs() < 0.15, "audio should span 3 s, got {da}");
        assert!((dv - da).abs() <= 0.11, "A/V misaligned: {dv:.3} vs {da:.3}");
        let _ = std::fs::remove_file(&out);
    }

    /// Silence-pad path: 1 s of video pts but only 0.3 s of audio. The
    /// writer must pad 0.7 s of silence so the streams still match.
    #[test]
    fn short_audio_pads_silence_to_video() {
        let out = scratch_file("lenspeak_m4_recorder_pad.mp4");
        let _ = std::fs::remove_file(&out);
        let video = VideoParams { width: 160, height: 120, fps: 10 };
        let audio = AudioParams::stereo_48k();
        let rec = start_recording(out.clone(), video, audio, Some(EncoderChoice::software_fallback()))
            .expect("start_recording failed");
        for k in 0..10u32 {
            let frame = vec![k as u8; 160 * 120 * 3];
            rec.push_video(&frame, u64::from(k) * 100_000).expect("push_video");
        }
        // Only 0.3 s of stereo sine.
        let mut pcm = Vec::with_capacity(14_400 * 2);
        for s in 0..14_400 {
            let t = s as f32 / 48_000.0;
            let v = (f32::sin(t * 440.0 * 2.0 * std::f32::consts::PI) * 8000.0) as i16;
            pcm.push(v);
            pcm.push(v);
        }
        rec.push_audio(&pcm).expect("push_audio");
        let stats = rec.stop().expect("stop failed");
        eprintln!("{stats:?}");
        assert_eq!(stats.frames_written, 10);
        // 1.0 s video needs 96 000 i16; 28 800 pushed -> 67 200 padded.
        assert_eq!(stats.audio_silence_padded, 67_200);

        let (dv, da) = (
            ffprobe_stream_duration(&out, "v:0"),
            ffprobe_stream_duration(&out, "a:0"),
        );
        eprintln!("pad test durations: video={dv:.3}s audio={da:.3}s");
        assert!((dv - 1.0).abs() < 0.15, "video should span 1 s, got {dv}");
        assert!((da - 1.0).abs() < 0.15, "audio should span 1 s, got {da}");
        assert!((dv - da).abs() <= 0.11, "A/V misaligned: {dv:.3} vs {da:.3}");
        let _ = std::fs::remove_file(&out);
    }
}
