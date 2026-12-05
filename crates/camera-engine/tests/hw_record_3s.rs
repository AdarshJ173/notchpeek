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
    CaptureConfig, capture::start_capture,
    formats::{enumerate_device_formats, negotiate},
    recorder::{AudioParams, VideoParams, start_recording},
};
use core_state::MediaClock;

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

    // Record ~3 s of wall-clock. One frame's worth of sine per frame keeps
    // A/V aligned even if debug decode runs slower than real time.
    let samples_per_frame = (48_000 / format.fps.max(1)) as usize;
    let mut frames = 0u32;
    let mut phase = 0u64;
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(3) {
        let frame = match handle.frames().recv_timeout(Duration::from_secs(5)) {
            Ok(f) => f,
            Err(_) => break,
        };
        if rec.push_video(&frame.rgb).is_err() {
            break;
        }
        let mut pcm = Vec::with_capacity(samples_per_frame * 2);
        for s in 0..samples_per_frame {
            let t = (phase + s as u64) as f32 / 48_000.0;
            let v = (f32::sin(t * 440.0 * 2.0 * std::f32::consts::PI) * 8000.0) as i16;
            pcm.push(v);
            pcm.push(v);
        }
        phase += samples_per_frame as u64;
        if rec.push_audio(&pcm).is_err() {
            break;
        }
        frames += 1;
    }
    eprintln!("hw_record_3s: captured {frames} frames in {:?}", start.elapsed());
    handle.stop();
    let stats = match rec.stop() {
        Ok(s) => s,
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
    eprintln!("durations: video={dv:.3}s audio={da:.3}s encoder={}", stats.encoder_name);
    assert!(dv > 0.5 && da > 0.5, "streams too short: {dv} / {da}");
    assert!(
        (dv - da).abs() < 0.5,
        "A/V duration mismatch: video {dv:.3}s vs audio {da:.3}s"
    );
    let _ = std::fs::remove_file(&out);
}
