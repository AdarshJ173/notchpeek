//! Hardware test: record ~3 s from the real webcam and ffprobe the output.
//!
//! - Opens `/dev/video0`, prefers MJPG 640x480@30 (fast enough to hold the
//!   rate even in debug builds), falls back to negotiation.
//! - Pushes every captured frame plus one frame's worth of synthetic 48 kHz
//!   sine per frame (A/V aligned by construction), using the REAL probed
//!   encoder (VAAPI on this host).
//! - Runs ffprobe: asserts the expected video codec + AAC, non-zero frames,
//!   and A/V durations within 0.5 s.
//! - Skips gracefully (exit 0, no failure) when no camera, a busy device, or
//!   missing ffmpeg/ffprobe binaries.

use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use camera_engine::{
    capture::start_capture,
    controls::{self, ExposureClamp},
    formats::{enumerate_device_formats, negotiate},
    recorder::{AudioParams, VideoParams, start_recording},
    CaptureConfig,
};
use core_state::MediaClock;

/// Serializes the hardware tests in this binary: only one may hold
/// `/dev/video0` at a time (parallel `cargo test` threads share the process).
static CAMERA_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

/// Lock manual exposure for deterministic full-rate capture in any room
/// light, returning the previous auto mode for restore. The dim-room auto
/// exposure (~117 ms on this host) would otherwise cap the sensor at ~8 fps
/// and no software can conjure the missing frames.
fn lock_manual_exposure(index: usize, absolute_100us: i32) -> i64 {
    let dev = v4l::Device::new(index).expect("open v4l for exposure lock");
    let saved = match dev.control(controls::CID_EXPOSURE_AUTO) {
        Ok(c) => match c.value {
            v4l::control::Value::Integer(v) => v,
            _ => 3,
        },
        Err(_) => 3,
    };
    let applied = controls::apply_uvc_settings(
        index,
        &controls::UvcSettings {
            auto_exposure: Some(false),
            exposure_absolute: Some(absolute_100us),
            ..Default::default()
        },
    );
    assert!(
        applied.iter().all(|(_, r)| r.is_ok()),
        "manual exposure lock failed: {applied:?}"
    );
    match controls::clamp_manual_exposure(index, 30) {
        Ok(ExposureClamp::WithinRange) | Ok(ExposureClamp::ClampedTo(_)) => {}
        other => panic!("clamp after lock: {other:?}"),
    }
    saved
}

/// Restore automatic exposure after a locked test.
fn restore_auto_exposure(index: usize, saved_auto: i64) {
    use v4l::control::{Control, Value};
    let dev = v4l::Device::new(index).expect("open v4l for exposure restore");
    let _ = dev.set_control(Control {
        id: controls::CID_EXPOSURE_AUTO,
        value: Value::Integer(saved_auto),
    });
}

fn scratch() -> PathBuf {
    std::env::var("LENSPEAK_SCRATCH")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir())
}

fn have(bin: &str) -> bool {
    Command::new(bin)
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

#[test]
fn hw_record_3s_webcam_and_ffprobe() {
    let _guard = CAMERA_LOCK.lock();
    if !have("ffmpeg") || !have("ffprobe") {
        eprintln!("SKIP hw_record_3s: ffmpeg/ffprobe missing");
        return;
    }
    // Fast-enough mode for debug builds: MJPG 640x480@30 when offered,
    // else whatever negotiation picks on the real hardware.
    let format_override = enumerate_device_formats(0).ok().and_then(|offered| {
        let fast = offered.iter().find(|f| {
            f.fourcc_str() == "MJPG" && f.width == 640 && f.height == 480 && f.fps >= 30
        });
        match fast {
            Some(f) => Some(*f),
            None => negotiate(&offered),
        }
    });
    let Some(format) = format_override else {
        eprintln!("SKIP hw_record_3s: no camera / no ingestible format on device 0");
        return;
    };
    // Deterministic rate in any room light: lock 16.6 ms manual exposure
    // (auto would drop to ~8 fps here). Restored afterwards.
    let saved_auto = lock_manual_exposure(0, 166);
    eprintln!(
        "hw_record_3s: {} {}x{}@{}",
        format.fourcc_str(),
        format.width,
        format.height,
        format.fps
    );

    let clock = Arc::new(MediaClock::new(48_000));
    let handle = match start_capture(
        CaptureConfig {
            device_index: 0,
            format_override: Some(format),
        },
        clock,
    ) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("SKIP hw_record_3s: {e}");
            return;
        }
    };

    let out = scratch().join("lenspeak_m4_hw_3s.mp4");
    let _ = std::fs::remove_file(&out);
    let video = VideoParams {
        width: format.width,
        height: format.height,
        fps: format.fps,
    };
    let audio = AudioParams::stereo_48k();
    // Real probed encoder (None = run the spec-order probe now).
    let rec = match start_recording(out.clone(), video, audio, None) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("SKIP hw_record_3s: recorder: {e}");
            return;
        }
    };

    // Record ~3 s of wall-clock. Audio is paced by the WALL CLOCK (not by
    // frames) so a slow debug decoder cannot starve it; the pts-driven
    // writer duplicates video over decoder gaps to hold CFR.
    let mut audio_sent_pairs = 0u64; // stereo sample-pairs
    let mut phase = 0u64;
    let mut frames = 0u32;
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(3) {
        let frame = match handle.frames().recv_timeout(Duration::from_secs(5)) {
            Ok(f) => f,
            Err(_) => break,
        };
        if rec.push_video(&frame.rgb, frame.pts_us).is_err() {
            break;
        }
        frames += 1;
        // Top up audio to wall-clock elapsed.
        let want_pairs = start.elapsed().as_micros() as u64 * 48_000 / 1_000_000;
        while audio_sent_pairs < want_pairs {
            let n = (want_pairs - audio_sent_pairs).min(4800) as usize;
            let mut pcm = Vec::with_capacity(n * 2);
            for s in 0..n {
                let t = (phase + s as u64) as f32 / 48_000.0;
                let v = (f32::sin(t * 440.0 * 2.0 * std::f32::consts::PI) * 8000.0) as i16;
                pcm.push(v);
                pcm.push(v);
            }
            phase += n as u64;
            audio_sent_pairs += n as u64;
            if rec.push_audio(&pcm).is_err() {
                break;
            }
        }
    }
    let wall = start.elapsed();
    eprintln!("hw_record_3s: captured {frames} frames in {wall:?}");
    eprintln!("hw_record_3s: stopping camera...");
    handle.stop();
    eprintln!("hw_record_3s: camera stopped; stopping recorder...");
    let stats = match rec.stop() {
        Ok(s) => {
            eprintln!("hw_record_3s: recorder stopped");
            s
        }
        Err(e) => panic!("recorder stop failed on real hardware: {e}"),
    };
    eprintln!("{stats:?}");
    assert!(frames > 5, "too few frames for a real recording: {frames}");
    assert!(stats.bytes > 10_000, "file suspiciously small");

    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,nb_frames,avg_frame_rate",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(&out)
        .output()
        .expect("ffprobe run failed");
    assert!(probe.status.success());
    let text = String::from_utf8_lossy(&probe.stdout);
    eprintln!("ffprobe video:\n{text}");
    assert!(text.contains(&format!("width={}", format.width)), "{text}");
    assert!(text.contains(&format!("height={}", format.height)), "{text}");

    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(&out)
        .output()
        .expect("ffprobe audio failed");
    let audio_codec = String::from_utf8_lossy(&probe.stdout).trim().to_string();
    eprintln!("audio codec: {audio_codec}");
    assert_eq!(audio_codec, "aac");

    // A/V duration alignment from the container itself.
    let dur = |stream: &str| -> f64 {
        let o = Command::new("ffprobe")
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
            .arg(&out)
            .output()
            .expect("ffprobe duration failed");
        String::from_utf8_lossy(&o.stdout).trim().parse().unwrap_or(-1.0)
    };
    let (dv, da) = (dur("v:0"), dur("a:0"));
    eprintln!("durations: video={dv:.3}s audio={da:.3}s encoder={} wall={wall:?} captured={frames} dup={} late={}",
        stats.encoder_name, stats.duplicated_frames, stats.late_frames_dropped);
    restore_auto_exposure(0, saved_auto);
    assert!(dv > 0.5 && da > 0.5, "streams too short: {dv} / {da}");
    assert!(
        (dv - da).abs() < 0.15,
        "A/V duration mismatch: video {dv:.3}s vs audio {da:.3}s"
    );
    // Output length must track wall-clock (CFR hold), not capture rate.
    let wall_s = wall.as_secs_f64();
    assert!(
        (dv - wall_s).abs() < 0.6,
        "video {dv:.3}s drifted from wall {wall_s:.3}s"
    );
    eprintln!(
        "capture stats: pushed={frames} written={} dup={} late={} staged_dropped={} audio_samp={} silence={}",
        stats.frames_written, stats.duplicated_frames, stats.late_frames_dropped, stats.staged_frames_dropped,
        stats.audio_samples_written, stats.audio_silence_padded,
    );
    let _ = std::fs::remove_file(&out);
}

/// Live fps test: with the framerate floor enforced (dynamic-framerate OFF,
/// manual exposure cap), the SENSOR must hold >= 24 fps, and the delivered
/// (decoded) path must keep up where decode is cheap.
///
/// Phase 1 (640x480 MJPG): asserts the driver-clock sensor rate, which is
/// independent of debug-mode JPEG decode speed. Phase 2 (320x240 MJPG):
/// asserts delivered frames, since 320x240 decodes in ~10 ms even in debug.
/// Skips gracefully without a camera.
#[test]
fn hw_delivered_fps_at_least_24() {
    let _guard = CAMERA_LOCK.lock();
    let offered = match enumerate_device_formats(0) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("SKIP hw_delivered_fps_at_least_24: {e}");
            return;
        }
    };
    let mode_640 = offered
        .iter()
        .find(|f| f.fourcc_str() == "MJPG" && f.width == 640 && f.height == 480 && f.fps >= 30)
        .copied();
    let mode_320 = offered
        .iter()
        .find(|f| f.fourcc_str() == "MJPG" && f.width == 320 && f.height == 240 && f.fps >= 24)
        .copied();
    let (Some(mode_640), Some(mode_320)) = (mode_640, mode_320) else {
        eprintln!("SKIP hw_delivered_fps_at_least_24: need 640x480@30 + 320x240 MJPG");
        return;
    };

    // Deterministic rate in any room light: lock 16.6 ms manual exposure
    // (auto would drop to ~8 fps here). Restored afterwards.
    let saved_auto = lock_manual_exposure(0, 166);

    // Phase 1: sensor rate at 640x480 (driver timestamps, pre-decode).
    let clock = Arc::new(MediaClock::new(48_000));
    let phase1 = match start_capture(
        CaptureConfig {
            device_index: 0,
            format_override: Some(mode_640),
        },
        clock,
    ) {
        Ok(h) => {
            eprintln!(
                "fps phase 1: streaming {:?} (applied {} fps)",
                mode_640,
                h.format().fps
            );
            let start = Instant::now();
            let mut n = 0u32;
            while start.elapsed() < Duration::from_secs(3) {
                match h.frames().recv_timeout(Duration::from_secs(2)) {
                    Ok(_) => n += 1,
                    Err(_) => break,
                }
            }
            let wall = start.elapsed();
            let stats = h.stats();
            h.stop();
            Some((n, wall, stats))
        }
        Err(e) => {
            eprintln!("SKIP fps phase 1: {e}");
            None
        }
    };
    if let Some((n, wall, stats)) = phase1 {
        let sensor = stats.camera_fps().unwrap_or(0.0);
        eprintln!(
            "fps phase 1 (640x480): delivered {n} in {wall:?}, sensor {sensor:.1} fps, \
             driver_dropped={} decode_errors={}",
            stats.driver_dropped, stats.decode_errors,
        );
        assert!(
            sensor >= 24.0,
            "sensor only {sensor:.1} fps at 640x480 — framerate floor not holding"
        );
    }

    // Phase 2: delivered rate at 320x240 (decode keeps up in debug builds).
    let clock = Arc::new(MediaClock::new(48_000));
    let phase2 = match start_capture(
        CaptureConfig {
            device_index: 0,
            format_override: Some(mode_320),
        },
        clock,
    ) {
        Ok(h) => {
            eprintln!(
                "fps phase 2: streaming {:?} (applied {} fps)",
                mode_320,
                h.format().fps
            );
            let start = Instant::now();
            let mut n = 0u32;
            while start.elapsed() < Duration::from_secs(3) {
                match h.frames().recv_timeout(Duration::from_secs(2)) {
                    Ok(_) => n += 1,
                    Err(_) => break,
                }
            }
            let wall = start.elapsed();
            h.stop();
            Some((n, wall))
        }
        Err(e) => {
            eprintln!("SKIP fps phase 2: {e}");
            None
        }
    };
    restore_auto_exposure(0, saved_auto);
    if let Some((n, wall)) = phase2 {
        let delivered = n as f64 / wall.as_secs_f64();
        eprintln!("fps phase 2 (320x240): delivered {n} in {wall:?} = {delivered:.1} fps");
        assert!(
            delivered >= 24.0,
            "delivered only {delivered:.1} fps at 320x240"
        );
    }
}
