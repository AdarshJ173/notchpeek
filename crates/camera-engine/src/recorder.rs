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
//! connection is buffered (bounded) and flushed on arrival. `stop()` closes
//! the channels, the writer drains the queues, drops both inputs (EOF),
//! waits for the child with a kill-after-timeout guard, and reports counters
//! plus file size.

use std::io::Write as _;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// How many raw frames may wait for the writer thread (blocks the producer
/// past ~0.25 s at 30 fps, then counts drops instead of stalling forever).
pub const VIDEO_QUEUE_DEPTH: usize = 8;
/// How many audio chunks may wait (each chunk is one `push_audio` call).
pub const AUDIO_QUEUE_DEPTH: usize = 64;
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
        "-shortest".into(),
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
    pub frames_written: u64,
    pub frames_dropped: u64,
    pub audio_samples_written: u64,
    pub audio_chunks_dropped: u64,
    /// A/V durations derived from counters (what alignment is checked on).
    pub video_ms: u64,
    pub audio_ms: u64,
}

enum WriterMsg {
    Video(Vec<u8>),
    Audio(Vec<i16>),
}

/// A live recording. Feed frames + PCM, then `stop()` for finalization.
pub struct RunningRecorder {
    sender: Option<crossbeam_channel::Sender<WriterMsg>>,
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
    audio_samples: u64,
    exit_ok: bool,
    stderr_tail: String,
}

impl RunningRecorder {
    /// Push one RGB24 frame (`width*height*3` bytes). Bounded backpressure:
    /// counts a drop instead of stalling the caller past [`PUSH_TIMEOUT`].
    pub fn push_video(&self, rgb: &[u8]) -> Result<(), String> {
        let expect = self.video.width as usize * self.video.height as usize * 3;
        if rgb.len() < expect {
            return Err(format!("frame short: {} < {expect}", rgb.len()));
        }
        let tx = self.sender.as_ref().ok_or_else(|| "recorder stopped".to_string())?;
        match tx.send_timeout(WriterMsg::Video(rgb[..expect].to_vec()), PUSH_TIMEOUT) {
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

    /// Push interleaved i16 PCM at the session rate/channel count.
    pub fn push_audio(&self, pcm: &[i16]) -> Result<(), String> {
        let tx = self.sender.as_ref().ok_or_else(|| "recorder stopped".to_string())?;
        match tx.send_timeout(WriterMsg::Audio(pcm.to_vec()), PUSH_TIMEOUT) {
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
        drop(self.sender.take());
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
            frames_dropped: self.frames_dropped.load(Ordering::Relaxed),
            audio_samples_written: outcome.audio_samples,
            audio_chunks_dropped: self.audio_dropped.load(Ordering::Relaxed),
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

    let (tx, rx) = crossbeam_channel::bounded::<WriterMsg>(VIDEO_QUEUE_DEPTH.max(AUDIO_QUEUE_DEPTH));
    let tail_writer = stderr_tail.clone();
    let writer = std::thread::Builder::new()
        .name("lenspeak-recorder".to_string())
        .spawn(move || run_writer(child, stdin, listener, rx, &tail_writer))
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
        sender: Some(tx),
        writer: Some(writer),
        output,
        encoder_name: choice.name.clone(),
        video,
        audio,
        frames_dropped: Arc::new(AtomicU64::new(0)),
        audio_dropped: Arc::new(AtomicU64::new(0)),
    })
}

/// Writer thread body. Returns only after the child exited (or was killed).
///
/// Deadlock discipline: ffmpeg opens and PROBES the video pipe before it
/// even attempts the audio TCP connection, so video bytes must flow from the
/// first message — the writer never blocks on the audio accept. A dedicated
/// acceptor thread delivers the connected socket; PCM arriving before the
/// connection is buffered (bounded, oldest dropped) and flushed on arrival.
fn run_writer(
    mut child: Child,
    mut stdin: ChildStdin,
    listener: TcpListener,
    rx: crossbeam_channel::Receiver<WriterMsg>,
    stderr_tail: &Arc<parking_lot::Mutex<Vec<u8>>>,
) -> WriterOutcome {
    let done = Arc::new(AtomicBool::new(false));
    let (audio_tx, audio_rx) = std::sync::mpsc::sync_channel::<std::net::TcpStream>(1);
    let accept_done = done.clone();
    std::thread::Builder::new()
        .name("lenspeak-recorder-accept".to_string())
        .spawn(move || {
            while !accept_done.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        stream.set_nodelay(true).ok();
                        let _ = stream.set_nonblocking(false);
                        let _ = audio_tx.try_send(stream);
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

    let mut audio_stream: Option<std::net::TcpStream> = None;
    // PCM waiting for the audio connection (~5 s of stereo 48 kHz max).
    let mut pending: std::collections::VecDeque<Vec<i16>> = std::collections::VecDeque::new();
    let mut frames_written = 0u64;
    let mut audio_samples = 0u64;

    loop {
        // Opportunistically pick up the accepted connection.
        if audio_stream.is_none() {
            if let Ok(stream) = audio_rx.try_recv() {
                // Flush everything buffered while ffmpeg was probing video.
                let mut stream = stream;
                let mut failed = false;
                while let Some(chunk) = pending.pop_front() {
                    let mut bytes = Vec::with_capacity(chunk.len() * 2);
                    for s in &chunk {
                        bytes.extend_from_slice(&s.to_le_bytes());
                    }
                    if stream.write_all(&bytes).is_err() {
                        failed = true;
                        break;
                    }
                    audio_samples += chunk.len() as u64;
                }
                if !failed {
                    audio_stream = Some(stream);
                } else {
                    break; // socket died on flush; finalize.
                }
            }
        }
        let msg = match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(m) => m,
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                if audio_stream.is_none() {
                    if let Ok(Some(_)) = child.try_wait() {
                        break; // ffmpeg died before connecting audio.
                    }
                }
                continue;
            }
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
        };
        match msg {
            WriterMsg::Video(rgb) => {
                if stdin.write_all(&rgb).is_err() {
                    break; // ffmpeg died; stop feeding, go finalize.
                }
                frames_written += 1;
            }
            WriterMsg::Audio(pcm) => {
                if let Some(stream) = audio_stream.as_mut() {
                    let mut bytes = Vec::with_capacity(pcm.len() * 2);
                    for s in &pcm {
                        bytes.extend_from_slice(&s.to_le_bytes());
                    }
                    if stream.write_all(&bytes).is_err() {
                        break;
                    }
                    audio_samples += pcm.len() as u64;
                } else {
                    pending.push_back(pcm);
                    while pending.len() > 150 {
                        pending.pop_front();
                    }
                }
            }
        }
    }
    done.store(true, Ordering::Relaxed);
    drop(stdin); // EOF video
    drop(audio_stream); // EOF audio (closes the accepted socket)
    let tail = String::from_utf8_lossy(&stderr_tail.lock()).into_owned();
    finalize_child(&mut child, frames_written, audio_samples, tail)
}

fn finalize_child(
    child: &mut Child,
    frames_written: u64,
    audio_samples: u64,
    stderr_tail: String,
) -> WriterOutcome {
    let deadline = Instant::now() + FINALIZE_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                return WriterOutcome {
                    frames_written,
                    audio_samples,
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
                        audio_samples,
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
                    audio_samples,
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
            "-shortest",
            "+faststart",
            "/tmp/out.mp4",
        ] {
            assert!(joined.contains(needle), "missing {needle} in: {joined}");
        }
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

    /// End-to-end recorder smoke test with synthetic inputs (no camera):
    /// 1 s at 160x120/15 fps + 48 kHz sine, forced libx264, then ffprobe the
    /// file for H.264 + AAC, non-zero frames, and aligned A/V durations.
    #[test]
    fn synthetic_record_produces_muxed_mp4() {
        let dir = std::env::var("LENSPEAK_SCRATCH")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir());
        let out = dir.join("lenspeak_m4_recorder_smoke.mp4");
        let _ = std::fs::remove_file(&out);
        let video = VideoParams { width: 160, height: 120, fps: 15 };
        let audio = AudioParams::stereo_48k();
        let rec = start_recording(out.clone(), video, audio, Some(EncoderChoice::software_fallback()))
            .expect("start_recording failed");
        // 15 video frames of gradient + matching sine audio.
        for i in 0..15u32 {
            let mut frame = vec![0u8; 160 * 120 * 3];
            for (p, px) in frame.chunks_exact_mut(3).enumerate() {
                let x = (p % 160) as u8;
                px[0] = x.wrapping_add(i as u8 * 7);
                px[1] = 100;
                px[2] = 200;
            }
            rec.push_video(&frame).expect("push_video");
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
        assert_eq!(stats.audio_samples_written, 15 * 2 * (48_000 / 15) as u64 / 1);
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
}
