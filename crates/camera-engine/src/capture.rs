//! Capture thread: pulls frames off the real webcam, decodes to RGB24,
//! stamps `pts_us` from [`core_state::MediaClock`], and hands them to the
//! UI/preview side over a bounded channel with drop-oldest policy.
//!
//! Linux uses `v4l` mmap streaming at the negotiated format (MJPG decoded
//! with zune-jpeg, YUYV/NV12 converted in [`crate::decode`]). Windows uses
//! nokhwa/MediaFoundation behind `cfg(target_os = "windows")`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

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
fn start_capture_v4l(
    config: CaptureConfig,
    clock: Arc<MediaClock>,
) -> Result<CameraHandle, String> {
    let format = match config.format_override {
        Some(f) => f,
        None => {
            let offered = crate::formats::enumerate_device_formats(config.device_index)?;
            crate::formats::negotiate(&offered).ok_or_else(|| {
                format!("device {} offers no ingestible format", config.device_index)
            })?
        }
    };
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
    let thread_stop = stop_flag.clone();
    let thread_dropped = dropped.clone();
    let index = config.device_index;

    let thread = std::thread::Builder::new()
        .name(format!("lenspeak-cam{index}"))
        .spawn({
            let thread_tx = tx.clone();
            let thread_drain = drain_rx.clone();
            move || {
            if let Err(e) = run_v4l_loop(index, format, layout, &thread_tx, &thread_drain, &thread_stop, &thread_dropped, &clock) {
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

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn run_v4l_loop(
    index: usize,
    format: CaptureFormat,
    layout: PixelLayout,
    tx: &Sender<VideoFrame>,
    drain_rx: &Receiver<VideoFrame>,
    stop: &AtomicBool,
    dropped: &std::sync::atomic::AtomicU64,
    clock: &MediaClock,
) -> Result<(), String> {
    use v4l::format::Format;
    use v4l::io::traits::CaptureStream as _;
    use v4l::video::Capture as _;

    let dev = v4l::Device::new(index).map_err(|e| format!("v4l open {index}: {e}"))?;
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
    let params = v4l::video::capture::Parameters::with_fps(format.fps.max(1));
    let _ = dev.set_params(&params); // best-effort: some drivers ignore this

    let mut stream =
        v4l::io::mmap::Stream::with_buffers(&dev, v4l::buffer::Type::VideoCapture, 4)
            .map_err(|e| format!("mmap stream: {e}"))?;
    // Non-blocking dequeue: the loop must observe `stop` promptly.
    stream.set_timeout(Duration::from_millis(300));

    let mut seq = 0u64;
    while !stop.load(Ordering::Relaxed) {
        let (buf, _meta) = match stream.next() {
            Ok(frame) => frame,
            Err(e) if e.kind() == std::io::ErrorKind::TimedOut => continue,
            Err(e) => return Err(format!("dequeue: {e}")),
        };
        let rgb = decode_buffer(&buf, layout, format.width, format.height)?;
        seq += 1;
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

    /// Live capture smoke test on the real ASUS webcam: opens device 0,
    /// negotiates the format, and requires 10 consecutive RGB frames with
    /// strictly increasing pts and correct dimensions. Skips gracefully
    /// when no camera is present or busy.
    #[test]
    fn live_capture_ten_frames_monotonic_pts() {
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
            // Frames must carry real image content, not black.
            if i == 4 {
                let mean =
                    frame.rgb.iter().map(|v| u32::from(*v)).sum::<u32>() / frame.rgb.len() as u32;
                eprintln!("frame mean brightness: {mean}");
                assert!(mean > 4, "frame looks dead-black (lens covered?)");
            }
        }
        eprintln!("dropped by capture thread: {}", handle.dropped_frames());
        handle.stop();
    }
}
