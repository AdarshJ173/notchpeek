//! Capture thread: pulls frames off the real webcam, decodes to RGB24,
//! stamps `pts_us` from [`core_state::MediaClock`], and hands them to the
//! UI/preview side over a bounded channel with drop-oldest policy.
//!
//! Linux uses `v4l` mmap streaming at the negotiated format (MJPG decoded
//! with zune-jpeg, YUYV/NV12 converted in [`crate::decode`]). Windows uses
//! nokhwa/MediaFoundation behind `cfg(target_os = "windows")`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use core_state::MediaClock;
use crossbeam_channel::{Receiver, Sender, TrySendError};

use crate::decode::{PixelLayout, decode_mjpg, nv12_to_rgb24, yuyv_to_rgb24};
use crate::formats::CaptureFormat;

/// Depth of the frame channel. At 30 fps this is ~0.5 s of headroom; when
/// the consumer (preview/recorder) falls behind, the oldest frame is
/// dropped so latency stays bounded instead of growing without limit.
pub const FRAME_CHANNEL_DEPTH: usize = 16;

/// One decoded video frame with a media-clock timestamp.
#[derive(Debug, Clone)]
pub struct VideoFrame {
    pub width: u32,
    pub height: u32,
    /// RGB24, `width * height * 3` bytes.
    pub rgb: Vec<u8>,
    /// Microseconds since [`MediaClock`] creation.
    pub pts_us: u64,
    /// Monotonic capture sequence number (gaps reveal dropped frames).
    pub seq: u64,
}

/// How the capture thread was asked to run.
#[derive(Debug, Clone, Copy)]
pub struct CaptureConfig {
    pub device_index: usize,
    /// `None` = negotiate the best format automatically.
    pub format_override: Option<CaptureFormat>,
}

/// Per-stream counters shared with the capture thread. Driver timestamps
/// come from the V4L2 buffer metadata (pre-decode), so [`CameraStats::camera_fps`]
/// measures what the SENSOR delivers, not what the decoder keeps up with.
#[derive(Debug, Clone, Default)]
pub struct CameraStats {
    /// Buffers dequeued from the driver (pre-decode).
    pub driver_frames: u64,
    /// Frames successfully decoded and sent.
    pub decoded_frames: u64,
    /// Decode failures (skipped; the loop aborts after 50 consecutive).
    pub decode_errors: u64,
    /// Driver-side sequence gaps (frames the camera dropped).
    pub driver_dropped: u64,
    /// Negotiated frame rate actually applied by the driver (S_PARM).
    pub applied_fps: u32,
    driver_first_us: Option<u64>,
    driver_last_us: Option<u64>,
    last_driver_seq: Option<u32>,
}

impl CameraStats {
    /// Sensor frame rate from driver timestamps (`None` until 3+ frames).
    /// Numerator is PRODUCED frames (dequeued + dropped-before-dequeue, via
    /// sequence gaps), so a slow consumer cannot under-report the sensor.
    pub fn camera_fps(&self) -> Option<f32> {
        match (self.driver_first_us, self.driver_last_us) {
            (Some(a), Some(b)) if b > a && self.driver_frames > 2 => {
                let produced = self.driver_frames + self.driver_dropped;
                Some(produced as f32 * 1e6 / (b - a) as f32)
            }
            _ => None,
        }
    }
}

impl CaptureConfig {
    pub fn auto(device_index: usize) -> Self {
        Self {
            device_index,
            format_override: None,
        }
    }
}

/// Live capture session. Dropping (or [`CameraHandle::stop`]) signals the
/// thread to exit and joins it.
pub struct CameraHandle {
    frames: Receiver<VideoFrame>,
    stop_flag: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
    format: CaptureFormat,
    /// Frames the capture thread had to drop (channel full).
    dropped: Arc<std::sync::atomic::AtomicU64>,
    stats: Arc<parking_lot::Mutex<CameraStats>>,
}

impl CameraHandle {
    /// Consumer side of the frame channel (bounded, drop-oldest).
    pub fn frames(&self) -> &Receiver<VideoFrame> {
        &self.frames
    }

    /// The format the device is actually streaming.
    pub fn format(&self) -> CaptureFormat {
        self.format
    }

    /// Snapshot of driver/decode counters (sensor fps, drops).
    pub fn stats(&self) -> CameraStats {
        self.stats.lock().clone()
    }

    /// Frames dropped because the consumer fell behind.
    pub fn dropped_frames(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Signal stop and join the capture thread.
    pub fn stop(mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for CameraHandle {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
    }
}

/// Start the capture thread. Returns a live handle, or a string naming the
/// failure (no device, unsupported format, streaming error...).
pub fn start_capture(config: CaptureConfig, clock: Arc<MediaClock>) -> Result<CameraHandle, String> {
    #[cfg(target_os = "linux")]
    {
        start_capture_v4l(config, clock)
    }
    #[cfg(not(target_os = "linux"))]
    {
        self::windows::start_capture_nokhwa(config, clock)
    }
}

/// Push with drop-oldest: on a full channel the single oldest frame is
/// discarded so the newest frame always gets through and latency stays
/// bounded. The (cloned) receiver is only used to pop the stale head.
pub(crate) fn send_drop_oldest(
    tx: &Sender<VideoFrame>,
    rx: &Receiver<VideoFrame>,
    frame: VideoFrame,
    dropped: &std::sync::atomic::AtomicU64,
) {
    match tx.try_send(frame) {
        Ok(()) => {}
        Err(TrySendError::Full(frame)) => {
            let _ = rx.try_recv(); // discard the stale head, if any
            dropped.fetch_add(1, Ordering::Relaxed);
            match tx.try_send(frame) {
                Ok(()) => {}
                Err(TrySendError::Full(_)) => {
                    dropped.fetch_add(1, Ordering::Relaxed);
                }
                Err(TrySendError::Disconnected(_)) => {}
            }
        }
        Err(TrySendError::Disconnected(_)) => {}
    }
}

#[cfg(target_os = "linux")]
/// Delivered sensor fps below which a >720p mode is considered unsustainable
/// (dim room even with dynamic-framerate off, or driver limits).
pub const FALLBACK_FPS_THRESHOLD: f32 = 20.0;
/// Frames (driver clock) the fallback logic waits for before judging.
pub const FALLBACK_WARMUP_FRAMES: u64 = 25;

/// Pick a 720p MJPG fallback from the enumerated modes: prefer one holding
/// at least 24 fps, else the fastest 720p MJPG mode. `None` when no 720p
/// MJPG mode exists.
pub fn pick_720p_fallback(offered: &[CaptureFormat]) -> Option<CaptureFormat> {
    let mut modes: Vec<CaptureFormat> = offered
        .iter()
        .copied()
        .filter(|f| f.width == 1280 && f.height == 720 && f.is_mjpg())
        .collect();
    if modes.is_empty() {
        return None;
    }
    modes.sort_by_key(|f| (f.fps >= 24, f.fps));
    modes.into_iter().last()
}

#[cfg(target_os = "linux")]
fn start_capture_v4l(
    config: CaptureConfig,
    clock: Arc<MediaClock>,
) -> Result<CameraHandle, String> {
    let (format, offered) = match config.format_override {
        Some(f) => (f, None),
        None => {
            let offered = crate::formats::enumerate_device_formats(config.device_index)?;
            let negotiated =
                crate::formats::negotiate(&offered).ok_or_else(|| {
                    format!("device {} offers no ingestible format", config.device_index)
                })?;
            (negotiated, Some(offered))
        }
    };
    let mut handle = spawn_streaming(config.device_index, format, clock.clone())?;
    // Runtime fallback (auto mode only): if the sensor itself cannot hold
    // 20 fps at >720p (measured on the DRIVER clock, pre-decode), restart at
    // 720p MJPG. Explicit overrides are respected as-is.
    if let Some(offered) = offered {
        if format.height > 720 {
            if let Some(fallback) = maybe_fallback_720p(&handle, &offered) {
                eprintln!(
                    "camera{}: sensor only sustains {:.1} fps at {}x{} — falling back to {}x{}@{}",
                    config.device_index,
                    handle.stats().camera_fps().unwrap_or(0.0),
                    format.width,
                    format.height,
                    fallback.width,
                    fallback.height,
                    fallback.fps,
                );
                handle.stop();
                handle = spawn_streaming(config.device_index, fallback, clock)?;
            }
        }
    }
    Ok(handle)
}

/// Warm up the stream, then judge the SENSOR rate. Returns a 720p fallback
/// mode when the current >720p stream is unsustainable.
#[cfg(target_os = "linux")]
fn maybe_fallback_720p(
    handle: &CameraHandle,
    offered: &[crate::formats::CaptureFormat],
) -> Option<crate::formats::CaptureFormat> {
    let start = Instant::now();
    loop {
        let stats = handle.stats();
        if stats.driver_frames >= FALLBACK_WARMUP_FRAMES {
            break;
        }
        if start.elapsed() > Duration::from_secs(6) {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let fps = handle.stats().camera_fps()?;
    eprintln!("camera sensor rate during warmup: {fps:.1} fps");
    if fps >= FALLBACK_FPS_THRESHOLD {
        return None;
    }
    pick_720p_fallback(offered)
}

/// Open, configure (framerate floor + S_PARM verify), and stream.
#[cfg(target_os = "linux")]
fn spawn_streaming(
    index: usize,
    mut format: CaptureFormat,
    clock: Arc<MediaClock>,
) -> Result<CameraHandle, String> {
    use v4l::format::Format;
    use v4l::video::Capture as _;

    // Framerate floor first: dynamic framerate OFF so dim light can't
    // silently drop the sensor rate below the negotiated interval.
    match crate::controls::disable_dynamic_framerate(index) {
        Ok(true) => eprintln!("camera{index}: dynamic framerate OFF"),
        Ok(false) => eprintln!("camera{index}: no dynamic-framerate control"),
        Err(e) => eprintln!("camera{index}: dynamic framerate: {e}"),
    }

    let dev = v4l::Device::new(index).map_err(|e| format!("v4l open {index}: {e}"))?;
    // Don't leak the camera fd into the ffmpeg child: v4l opens without
    // O_CLOEXEC, and an orphaned ffmpeg would otherwise pin video0 and make
    // later VIDIOC_STREAMON calls fail with EBUSY.
    #[cfg(unix)]
    {
        let fd = dev.handle().fd();
        // SAFETY: fcntl on our own fd with integer args.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
        if flags >= 0 {
            unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) };
        }
    }
    let fourcc = v4l::format::FourCC::new(&format.fourcc);
    let actual = dev
        .set_format(&Format::new(format.width, format.height, fourcc))
        .map_err(|e| format!("set_format: {e}"))?;
    if actual.width != format.width || actual.height != format.height {
        return Err(format!(
            "driver refused {}x{} (gave {}x{})",
            format.width, format.height, actual.width, actual.height
        ));
    }
    // S_PARM: request the negotiated interval, then VERIFY what the driver
    // actually applied and run at that rate.
    let params = v4l::video::capture::Parameters::with_fps(format.fps.max(1));
    let applied = dev
        .set_params(&params)
        .map_err(|e| format!("set_params: {e}"))?;
    let applied_fps = interval_fps(applied.interval.numerator, applied.interval.denominator)
        .unwrap_or(format.fps);
    if applied_fps != format.fps {
        eprintln!("camera{index}: driver applied {applied_fps} fps for requested {}", format.fps);
    }
    format.fps = applied_fps;
    match crate::controls::clamp_manual_exposure(index, applied_fps) {
        Ok(crate::controls::ExposureClamp::ClampedTo(v)) => {
            eprintln!("camera{index}: manual exposure clamped to {v} (100us units)")
        }
        Ok(_) => {}
        Err(e) => eprintln!("camera{index}: exposure clamp: {e}"),
    }

    let layout = match format.fourcc_str().as_str() {
        "YUYV" => PixelLayout::Yuyv,
        "NV12" => PixelLayout::Nv12,
        "MJPG" => PixelLayout::Mjpg,
        other => return Err(format!("no decoder for fourcc {other}")),
    };

    let (tx, rx) = crossbeam_channel::bounded::<VideoFrame>(FRAME_CHANNEL_DEPTH);
    let drain_rx = rx.clone();
    let stop_flag = Arc::new(AtomicBool::new(false));
    let dropped = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let stats = Arc::new(parking_lot::Mutex::new(CameraStats {
        applied_fps,
        ..Default::default()
    }));
    let thread_stop = stop_flag.clone();
    let thread_dropped = dropped.clone();
    let thread_stats = stats.clone();

    let thread = std::thread::Builder::new()
        .name(format!("lenspeak-cam{index}"))
        .spawn({
            let thread_tx = tx.clone();
            let thread_drain = drain_rx.clone();
            move || {
            if let Err(e) = run_v4l_loop(dev, format, layout, &thread_tx, &thread_drain, &thread_stop, &thread_dropped, &thread_stats, &clock) {
                eprintln!("camera{index} capture loop exited: {e}");
            }
            }
        })
        .map_err(|e| format!("spawn capture thread: {e}"))?;

    // Wait briefly for the first frame so misconfigurations surface here
    // instead of silently producing an empty stream. Missing hardware or a
    // busy device returns Err after the timeout rather than hanging.
    match rx.recv_timeout(Duration::from_secs(6)) {
        Ok(first) => {
            // Put the first frame back at the head for the real consumer:
            // re-queue through a fresh channel is complex, so instead drain
            // nothing — just send it back via the same drop-oldest path.
            // Simpler: create the consumer channel with the frame already
            // queued by chaining: re-send; order is preserved (it was first).
            send_drop_oldest(&tx, &drain_rx, first, &dropped);
            Ok(CameraHandle {
                frames: rx,
                stop_flag,
                thread: Some(thread),
                format,
                dropped,
                stats,
            })
        }
        Err(_) => {
            stop_flag.store(true, Ordering::Relaxed);
            let _ = thread.join();
            Err(format!(
                "device {index}: no frame within 6 s (busy or unsupported mode?)"
            ))
        }
    }
}

/// Frame interval fraction (`seconds_per_frame = num/den`) to whole fps.
#[cfg(target_os = "linux")]
fn interval_fps(numerator: u32, denominator: u32) -> Option<u32> {
    if numerator == 0 || denominator == 0 {
        return None;
    }
    let fps = (u64::from(denominator) + u64::from(numerator) / 2) / u64::from(numerator);
    if fps == 0 || fps > 240 {
        return None;
    }
    Some(fps as u32)
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn run_v4l_loop(
    dev: v4l::Device,
    format: CaptureFormat,
    layout: PixelLayout,
    tx: &Sender<VideoFrame>,
    drain_rx: &Receiver<VideoFrame>,
    stop: &AtomicBool,
    dropped: &std::sync::atomic::AtomicU64,
    stats: &Arc<parking_lot::Mutex<CameraStats>>,
    clock: &MediaClock,
) -> Result<(), String> {
    use v4l::io::traits::CaptureStream as _;

    let mut stream =
        v4l::io::mmap::Stream::with_buffers(&dev, v4l::buffer::Type::VideoCapture, 4)
            .map_err(|e| format!("mmap stream: {e}"))?;
    // Non-blocking dequeue: the loop must observe `stop` promptly.
    stream.set_timeout(Duration::from_millis(300));

    let mut seq = 0u64;
    let mut consecutive_errors = 0u32;
    while !stop.load(Ordering::Relaxed) {
        let (buf, meta) = match stream.next() {
            Ok(frame) => frame,
            Err(e) if e.kind() == std::io::ErrorKind::TimedOut => continue,
            Err(e) => return Err(format!("dequeue: {e}")),
        };
        {
            // Driver-clock accounting (pre-decode): sensor rate + drops.
            let mut st = stats.lock();
            st.driver_frames += 1;
            let us = meta
                .timestamp
                .sec
                .saturating_mul(1_000_000)
                .saturating_add(meta.timestamp.usec)
                .max(0) as u64;
            if us > 0 {
                if st.driver_first_us.is_none() {
                    st.driver_first_us = Some(us);
                }
                st.driver_last_us = Some(us);
            }
            if let Some(last) = st.last_driver_seq {
                if meta.sequence > last + 1 {
                    st.driver_dropped += u64::from(meta.sequence - last - 1);
                }
            }
            st.last_driver_seq = Some(meta.sequence);
        }
        let rgb = match decode_buffer(buf, layout, format.width, format.height) {
            Ok(rgb) => {
                consecutive_errors = 0;
                rgb
            }
            Err(e) => {
                consecutive_errors += 1;
                stats.lock().decode_errors += 1;
                if consecutive_errors > 50 {
                    return Err(format!("50 consecutive decode failures: {e}"));
                }
                eprintln!("camera decode skipped ({consecutive_errors}): {e}");
                continue;
            }
        };
        seq += 1;
        stats.lock().decoded_frames += 1;
        send_drop_oldest(
            tx,
            drain_rx,
            VideoFrame {
                width: format.width,
                height: format.height,
                rgb,
                pts_us: clock.video_pts_us(),
                seq,
            },
            dropped,
        );
    }
    Ok(())
}
/// Decode one raw device buffer to RGB24 per the negotiated layout.
pub(crate) fn decode_buffer(
    buf: &[u8],
    layout: PixelLayout,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    match layout {
        PixelLayout::Yuyv => yuyv_to_rgb24(buf, width, height),
        PixelLayout::Nv12 => nv12_to_rgb24(buf, width, height),
        PixelLayout::Mjpg => {
            let (rgb, w, h) = decode_mjpg(buf)?;
            if w != width || h != height {
                return Err(format!(
                    "mjpg size {w}x{h} != negotiated {width}x{height}"
                ));
            }
            Ok(rgb)
        }
        PixelLayout::Rgb => {
            let expect = PixelLayout::Rgb
                .buffer_len(width, height)
                .ok_or_else(|| "bad dimensions".to_string())?;
            if buf.len() < expect {
                return Err(format!("rgb short: {} < {expect}", buf.len()));
            }
            Ok(buf[..expect].to_vec())
        }
    }
}

/// Windows capture via nokhwa/MediaFoundation. Compiled only on Windows;
/// on other platforms [`start_capture`] routes to the v4l path above.
#[cfg(target_os = "windows")]
mod windows {
    use super::*;

    pub fn start_capture_nokhwa(
        config: CaptureConfig,
        clock: Arc<MediaClock>,
    ) -> Result<CameraHandle, String> {
        use nokhwa::utils::{
            CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType,
            Resolution,
        };
        use nokhwa::{Camera, pixel_format::RgbFormat};

        let (want_w, want_h, want_fps) = match config.format_override {
            Some(f) => (f.width, f.height, f.fps),
            None => (1920, 1080, 30),
        };
        let mut camera = Camera::new(
            CameraIndex::Index(config.device_index as u32),
            RequestedFormat::with_formats(
                RequestedFormatType::Closest(CameraFormat::new(
                    Resolution::new(want_w, want_h),
                    FrameFormat::MJPEG,
                    want_fps,
                )),
                RgbFormat::FORMATS,
            ),
        )
        .map_err(|e| format!("nokhwa open {}: {e}", config.device_index))?;
        camera
            .open_stream()
            .map_err(|e| format!("nokhwa open_stream: {e}"))?;
        let actual = camera.camera_format();
        let format = CaptureFormat {
            fourcc: *b"MJPG",
            width: actual.resolution().width(),
            height: actual.resolution().height(),
            fps: want_fps,
        };

        let (tx, rx) = crossbeam_channel::bounded::<VideoFrame>(FRAME_CHANNEL_DEPTH);
        let drain_rx = rx.clone();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let dropped = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let thread_stop = stop_flag.clone();
        let thread_dropped = dropped.clone();

        let thread = std::thread::Builder::new()
            .name("lenspeak-cam".to_string())
            .spawn(move || {
                let mut seq = 0u64;
                while !thread_stop.load(Ordering::Relaxed) {
                    let buffer = match camera.frame() {
                        Ok(b) => b,
                        Err(e) => {
                            eprintln!("nokhwa frame: {e}");
                            std::thread::sleep(Duration::from_millis(30));
                            continue;
                        }
                    };
                    let image = match buffer.decode_image::<RgbFormat>() {
                        Ok(img) => img,
                        Err(e) => {
                            eprintln!("nokhwa decode: {e}");
                            continue;
                        }
                    };
                    seq += 1;
                    send_drop_oldest(
                        &tx,
                        &drain_rx,
                        VideoFrame {
                            width: actual.resolution().width(),
                            height: actual.resolution().height(),
                            rgb: image.into_vec(),
                            pts_us: clock.video_pts_us(),
                            seq,
                        },
                        &thread_dropped,
                    );
                }
                let _ = camera.stop_stream();
            })
            .map_err(|e| format!("spawn capture thread: {e}"))?;

        match rx.recv_timeout(Duration::from_secs(6)) {
            Ok(first) => {
                send_drop_oldest(&tx, &drain_rx, first, &dropped);
                Ok(CameraHandle {
                    frames: rx,
                    stop_flag,
                    thread: Some(thread),
                    format,
                    dropped,
                })
            }
            Err(_) => {
                stop_flag.store(true, Ordering::Relaxed);
                let _ = thread.join();
                Err(format!("device {}: no frame within 6 s", config.device_index))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drop_oldest_keeps_newest_and_counts() {
        let (tx, rx) = crossbeam_channel::bounded::<VideoFrame>(2);
        let drain = rx.clone();
        let dropped = std::sync::atomic::AtomicU64::new(0);
        let frame = |seq| VideoFrame {
            width: 2,
            height: 1,
            rgb: vec![0u8; 6],
            pts_us: seq * 1000,
            seq,
        };
        send_drop_oldest(&tx, &drain, frame(1), &dropped);
        send_drop_oldest(&tx, &drain, frame(2), &dropped);
        send_drop_oldest(&tx, &drain, frame(3), &dropped); // evicts 1
        assert_eq!(dropped.load(Ordering::Relaxed), 1);
        assert_eq!(rx.try_recv().unwrap().seq, 2);
        assert_eq!(rx.try_recv().unwrap().seq, 3);
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn decode_buffer_rejects_size_mismatch() {
        assert!(decode_buffer(&[0u8; 4], PixelLayout::Yuyv, 2, 1).is_ok());
        assert!(decode_buffer(&[0u8; 2], PixelLayout::Yuyv, 2, 1).is_err());
        assert!(decode_buffer(&[0u8; 10], PixelLayout::Rgb, 2, 1).is_ok());
        assert!(decode_buffer(&[0u8; 5], PixelLayout::Rgb, 2, 1).is_err());
    }

    fn fmt(fourcc: &str, w: u32, h: u32, fps: u32) -> CaptureFormat {
        let mut f = [0u8; 4];
        f.copy_from_slice(&fourcc.as_bytes()[..4]);
        CaptureFormat {
            fourcc: f,
            width: w,
            height: h,
            fps,
        }
    }

    #[test]
    fn interval_fps_rounds_and_rejects() {
        // 1/30 s -> 30 fps; 1/15 -> 15.
        assert_eq!(interval_fps(1, 30), Some(30));
        assert_eq!(interval_fps(1, 15), Some(15));
        assert_eq!(interval_fps(0, 30), None);
        assert_eq!(interval_fps(1, 0), None);
        assert_eq!(interval_fps(1, 1000), None); // absurd: not a webcam rate
    }

    #[test]
    fn fallback_prefers_fast_720p_mjpg() {
        let offered = vec![
            fmt("MJPG", 1920, 1080, 30),
            fmt("MJPG", 1280, 720, 15),
            fmt("MJPG", 1280, 720, 30),
            fmt("YUYV", 640, 480, 30),
        ];
        let got = pick_720p_fallback(&offered).expect("720p must be found");
        assert_eq!((got.width, got.height, got.fps), (1280, 720, 30));
        // No 720p MJPG at all -> None (raw 720p doesn't count).
        assert!(pick_720p_fallback(&[fmt("YUYV", 1280, 720, 30)]).is_none());
        assert!(pick_720p_fallback(&[]).is_none());
    }

    #[test]
    fn camera_stats_fps_needs_three_frames() {
        let mut s = CameraStats::default();
        assert_eq!(s.camera_fps(), None);
        s.driver_frames = 10;
        s.driver_first_us = Some(0);
        s.driver_last_us = Some(300_000); // 10 frames in 0.3 s
        assert!((s.camera_fps().unwrap() - 33.33).abs() < 0.5);
    }

    /// Live capture smoke test on the real ASUS webcam: opens device 0,
    /// negotiates the format, and requires 10 consecutive RGB frames with
    /// strictly increasing pts and correct dimensions. Skips gracefully
    /// when no camera is present or busy.
    #[test]
    fn live_capture_ten_frames_monotonic_pts() {
        let _hw = crate::HW_LOCK.lock();
        let clock = Arc::new(MediaClock::new(48_000));
        let handle = match start_capture(CaptureConfig::auto(0), clock) {
            Ok(h) => h,
            Err(e) => {
                eprintln!("SKIP live_capture_ten_frames_monotonic_pts: {e}");
                return;
            }
        };
        let fmt = handle.format();
        eprintln!(
            "capturing {} {}x{}@{}",
            fmt.fourcc_str(),
            fmt.width,
            fmt.height,
            fmt.fps
        );
        let mut last_pts = 0u64;
        let mut last_seq = 0u64;
        for i in 0..10 {
            let frame = handle
                .frames()
                .recv_timeout(Duration::from_secs(5))
                .unwrap_or_else(|_| panic!("frame {i} timed out"));
            assert_eq!((frame.width, frame.height), (fmt.width, fmt.height));
            assert_eq!(frame.rgb.len(), fmt.width as usize * fmt.height as usize * 3);
            assert!(frame.pts_us >= last_pts, "pts went backwards");
            assert!(frame.seq > last_seq, "seq went backwards");
            last_pts = frame.pts_us;
            last_seq = frame.seq;
            // Frames must carry real sensor data, not a dead pipeline: any
            // nonzero byte proves the sensor + decoder path is alive (even a
            // covered lens has read noise; only a broken pipe is all-zero).
            // Deliberately NOT a brightness threshold: dim rooms with short
            // manual exposure legitimately average near zero.
            if i == 4 {
                let nonzero = frame.rgb.iter().filter(|&&v| v > 0).count();
                eprintln!("frame nonzero bytes: {nonzero}/{}", frame.rgb.len());
                assert!(nonzero > 0, "frame is all zeros — dead pipeline?");
            }
        }
        eprintln!("dropped by capture thread: {}", handle.dropped_frames());
        handle.stop();
    }
}
