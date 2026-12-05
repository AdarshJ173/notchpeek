//! Zero-model end-to-end: ffmpeg generates a noisy 720p clip + noisy
//! speech-like WAV, the REAL [`cinema_master::MasterJob`] pipeline masters
//! it with no models on disk, and ffprobe + ffmpeg-ebur128 verify the
//! result. Fixtures live in `/home/aaj7/scratch-m5/m5it` (never /tmp).

use std::process::Command;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use cinema_master::{
    BokehMode, CinemaOptions, MasterJob, LutChoice, ffmpeg_integrated_lufs, probe_streams,
    probe_video, write_wav_stereo_48k,
};

fn scratch() -> std::path::PathBuf {
    let d = std::path::PathBuf::from("/home/aaj7/scratch-m5/m5it");
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run_ffmpeg(args: &[&str]) {
    let st = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(args)
        .status()
        .expect("ffmpeg failed to start");
    assert!(st.success(), "ffmpeg args failed: {args:?}");
}

/// Deterministic noisy 720p/30fps/3 s clip (90 frames).
fn make_video(path: &std::path::Path) {
    run_ffmpeg(&[
        "-f", "lavfi",
        "-i", "testsrc2=size=1280x720:rate=30:duration=3",
        "-vf", "noise=alls=14:allf=t",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
        "-pix_fmt", "yuv420p",
        &path.to_string_lossy(),
    ]);
}

/// Deterministic noisy speech-like stereo WAV via the crate's own synth.
fn make_audio(path: &std::path::Path) {
    let stereo = cinema_master::synthetic_noisy_speech_secs(3, -26.0, -14.0);
    write_wav_stereo_48k(path, &stereo).unwrap();
}

#[test]
fn zero_model_pipeline_produces_verified_master() {
    let dir = scratch();
    let video = dir.join("noisy720p.mp4");
    let wav = dir.join("noisy_speech.wav");
    if !video.exists() {
        make_video(&video);
    }
    if !wav.exists() {
        make_audio(&wav);
    }

    // Sanity on the fixtures themselves.
    let (w, h, fps, frames, dur) = probe_video(&video).unwrap();
    assert_eq!((w, h), (1280, 720));
    assert!((fps - 30.0).abs() < 0.5, "{fps}");
    assert!((frames as i64 - 90).abs() <= 2, "{frames}");
    assert!((dur - 3.0).abs() < 0.3, "{dur}");

    let job = MasterJob {
        input_video: video.clone(),
        input_wav: wav.clone(),
        options: CinemaOptions {
            lut: LutChoice::Kodak2383Warm,
            bokeh: BokehMode::F28, // no depth model: must skip with notice
            superres: cinema_master::SuperRes::Off,
            face_strength: 0.2, // no detector: must skip with notice
            grain: 0.03,
            df3_models: None, // nnnoiseless path
            target_lufs: -14.0,
            output_path: Some(dir.join("master.mp4")),
        },
    };
    let (tx, rx) = crossbeam_channel::bounded::<cinema_master::ProgressEvent>(256);
    // Drain concurrently: the pipeline try_sends (never stalls for a slow
    // UI), so a post-run try_iter would miss the overflowed tail.
    let drain = std::thread::spawn(move || rx.iter().collect::<Vec<_>>());
    let cancel = AtomicBool::new(false);
    let t0 = Instant::now();
    let report = job.run(&tx, &cancel).expect("zero-model run must succeed");
    drop(tx);
    let events = drain.join().expect("drain thread");
    eprintln!("M5 zero-model run: {:?} for {} frames", t0.elapsed(), report.frames);
    for (stage, ms) in &report.timings_ms {
        eprintln!("  timing {stage}: {ms} ms");
    }
    eprintln!("  notices ({}):", report.notices.len());
    for n in &report.notices {
        eprintln!("    - {n}");
    }

    // Progress contract: events flow, stages named, ends with done.
    assert!(!events.is_empty(), "no progress events");
    assert!(events.iter().any(|e| e.stage_name == "done"), "{events:?}");
    assert!(events.iter().any(|e| e.stage_name == "1/5 denoise"));
    assert!(events.iter().any(|e| e.stage_name == "5/5 finish"));

    // Frame/geometry contract.
    assert!((report.frames as i64 - 90).abs() <= 2, "{}", report.frames);
    assert_eq!((report.width, report.height), (1280, 720));

    // Container contract (ffprobe, independent of our mux code).
    let (vcodec, acodec) = probe_streams(&report.output_path).unwrap();
    assert!(vcodec == "h264" || vcodec == "hevc", "{vcodec}");
    assert_eq!(acodec, "aac");
    assert_eq!(report.video_codec, vcodec);
    assert_eq!(report.audio_codec, acodec);
    let (_, _, _, out_frames, out_dur) = probe_video(&report.output_path).unwrap();
    assert!(out_frames >= 85, "{out_frames}");
    assert!((out_dur - 3.0).abs() < 0.6, "{out_dur}");

    // Loudness contract: ffmpeg's own ebur128 says ≈ −14 LUFS.
    let lufs = ffmpeg_integrated_lufs(&report.output_path).unwrap();
    eprintln!("M5 output integrated loudness (ffmpeg ebur128): {lufs:.2} LUFS");
    assert!((lufs - -14.0).abs() <= 1.0, "{lufs}");
    assert!((report.lufs - -14.0).abs() <= 1.0, "report {}", report.lufs);
    assert!(report.peak_db <= -0.9, "peak {}", report.peak_db);

    // Graceful-degradation contract: missing models are named, not silent.
    assert!(!report.notices.is_empty());
    let joined = report.notices.join("\n");
    assert!(joined.contains("depth") || joined.contains("bokeh"), "{joined}");
    assert!(report.notices.iter().any(|n| n.contains("not downloaded")));

    // Encoder actually ran (temp files cleaned up).
    assert!(!dir.join("master.m5video.mp4").exists());
    assert!(!dir.join("master.m5audio.wav").exists());
}

#[test]
fn cancel_flag_aborts_before_heavy_work() {
    let dir = scratch();
    let video = dir.join("noisy720p.mp4");
    let wav = dir.join("noisy_speech.wav");
    if !video.exists() {
        make_video(&video);
    }
    if !wav.exists() {
        make_audio(&wav);
    }
    let job = MasterJob {
        input_video: video,
        input_wav: wav,
        options: CinemaOptions {
            output_path: Some(dir.join("cancelled.mp4")),
            ..Default::default()
        },
    };
    let (tx, _rx) = crossbeam_channel::bounded::<cinema_master::ProgressEvent>(8);
    let cancel = AtomicBool::new(true);
    let err = job.run(&tx, &cancel).expect_err("cancelled run must fail");
    assert!(err.contains("cancel"), "{err}");
    assert!(!dir.join("cancelled.mp4").exists());
}
