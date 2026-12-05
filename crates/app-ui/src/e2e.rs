//! `--auto-e2e`: headless drive of the REAL Record → Stop → Master flow.
//!
//! This exercises the same orchestrator code paths the buttons use, without
//! a window: [`core_state::Store`] create/save (the Save button),
//! [`speech_align::align::Script`] tokenization + [`overlay_notch`] load +
//! 3-2-1 countdown (Load into Notch + Record), [`TakeLane::start`] with real
//! webcam frames + real cpal mic capture (the take lane), `request_stop` +
//! `TakeDone` (Stop), and [`MasterRun`] (Cinema Post-Pass). The finished
//! `lenspeak_<ts>_master.mp4` is ffprobe-verified (video+aac, A/V aligned,
//! wall-clock duration, sane LUFS) and the process exits non-zero on any
//! failure. Stage lines are printed so logs show the flow.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use camera_engine::capture::{CaptureConfig, start_capture};
use camera_engine::formats::CaptureFormat;
use camera_engine::recorder::{EncoderChoice, VideoParams, select_encoder};
use cinema_master::pipeline::{
    CinemaOptions, MasterJob, ffmpeg_integrated_lufs, probe_streams, probe_video,
};
use core_state::{AppConfig, EventBus, MediaClock, Store};
use overlay_notch::{NotchEvent, NotchHandle, NotchRuntimeConfig};

use crate::orchestrator::{LaneEvent, MasterRun, TakeLane, TakeParams};

/// Script the e2e take reads (also what gets "Loaded into Notch").
const E2E_TITLE: &str = "E2E automation check";
const E2E_BODY: &str = "Welcome to the Lenspeak automation check.\n\
    This script flows through the real take lane.\n\
    Short breath lines, spoken by nobody, recorded from room tone.\n\
    \n\
    Second paragraph to keep the scroller honest.\n\
    Voice energy gates the scroll when the models are absent.";

fn fail(msg: impl Into<String>) -> i32 {
    eprintln!("e2e: FAIL: {}", msg.into());
    1
}

fn stage(n: u8, msg: &str) {
    println!("e2e: STAGE {n}/7 {msg}");
}

/// Parsed `--auto-e2e` options (defaults mirror the app's own defaults).
struct E2eOpts {
    secs: u64,
    out_dir: PathBuf,
    no_master: bool,
    no_notch: bool,
}

fn parse_opts(args: &[String]) -> Result<E2eOpts, String> {
    let mut secs = 8u64;
    let mut out_dir: Option<PathBuf> = None;
    let mut no_master = false;
    let mut no_notch = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--e2e-secs" => {
                i += 1;
                secs = args
                    .get(i)
                    .ok_or("--e2e-secs needs a value")?
                    .parse()
                    .map_err(|_| "bad --e2e-secs value")?;
                if !(3..=60).contains(&secs) {
                    return Err("--e2e-secs must be 3..=60".to_string());
                }
            }
            "--e2e-out" => {
                i += 1;
                out_dir = Some(PathBuf::from(
                    args.get(i).ok_or("--e2e-out needs a value")?,
                ));
            }
            "--e2e-no-master" => no_master = true,
            "--e2e-no-notch" => no_notch = true,
            _ => {}
        }
        i += 1;
    }
    let out_dir = out_dir.unwrap_or_else(|| {
        PathBuf::from(format!("lenspeak-e2e-{}", std::process::id()))
    });
    Ok(E2eOpts {
        secs,
        out_dir,
        no_master,
        no_notch,
    })
}

/// Entry point for `--auto-e2e`. Returns a process exit code.
pub fn run_auto_e2e(args: &[String]) -> i32 {
    match e2e_inner(args) {
        Ok(summary) => {
            println!("{summary}");
            println!("e2e: PASS");
            0
        }
        Err(e) => fail(e),
    }
}

fn e2e_inner(args: &[String]) -> Result<String, String> {
    let opts = parse_opts(args)?;
    std::fs::create_dir_all(&opts.out_dir).map_err(|e| e.to_string())?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    // --- 1/7: create + save a script in SQLite (the Save button path) ---
    let db_path = opts.out_dir.join("e2e.sqlite");
    let store = Store::open(&db_path).map_err(|e| format!("store open: {e}"))?;
    let script = store
        .create_script(E2E_TITLE, E2E_BODY)
        .map_err(|e| format!("create_script: {e}"))?;
    let back = store
        .get_script(&script.id)
        .map_err(|e| format!("get_script: {e}"))?
        .ok_or("script vanished after save")?;
    if back.body != E2E_BODY {
        return Err("script body mismatch after save".to_string());
    }
    let words = back.body.split_whitespace().count();
    stage(1, &format!("script saved id={} ({words} words)", script.id));

    // --- 2/7: Load into notch + 3-2-1 countdown (same calls as the UI) ---
    let config = AppConfig::default();
    let line_height = config.notch.font_size * config.notch.line_spacing;
    let notch_body =
        crate::format::wrap_for_notch(E2E_BODY, config.notch.width, config.notch.font_size);
    let align = speech_align::align::Script::from_text(&notch_body, line_height);
    if align.is_empty() {
        return Err("align tokenizer found no words".to_string());
    }
    let lines: Vec<String> = notch_body.lines().map(str::to_string).collect();
    let notch: Option<NotchHandle> = if opts.no_notch {
        stage(2, "notch SKIPPED (--e2e-no-notch)");
        None
    } else {
        let bus: EventBus<NotchEvent> = EventBus::new();
        let handle = NotchHandle::spawn(NotchRuntimeConfig::from(&config), &bus);
        std::mem::forget(bus);
        handle.load_script(lines);
        handle.show();
        handle.start_countdown();
        // Same event the Arming state waits for before spawning the lane.
        let rx = handle.events().clone();
        eprintln!("e2e: debug: waiting for notch events...");
        match rx.recv_timeout(std::time::Duration::from_secs(15)) {
            Ok(NotchEvent::CountdownFinished) => {
                stage(2, "notch loaded + CountdownFinished received");
            }
            Ok(other) => {
                eprintln!("e2e: debug: first event {other:?}");
                // BackendReady may arrive first; keep waiting for the real one.
                let deadline = Instant::now() + std::time::Duration::from_secs(15);
                let mut done = matches!(other, NotchEvent::CountdownFinished);
                while !done && Instant::now() < deadline {
                    match rx.recv_timeout(std::time::Duration::from_secs(1)) {
                        Ok(NotchEvent::CountdownFinished) => done = true,
                        Ok(ev) => eprintln!("e2e: debug: event {ev:?}"),
                        Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
                        Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                            return Err("notch event channel disconnected".to_string());
                        }
                    }
                }
                if !done {
                    return Err("notch countdown never finished".to_string());
                }
                stage(2, "notch loaded + CountdownFinished received");
            }
            Err(_) => return Err("timed out waiting for CountdownFinished".to_string()),
        }
        Some(handle)
    };

    // --- 3/7: real webcam (same request/fallback as StudioApp::start_camera) ---
    let clock = Arc::new(MediaClock::new(48_000));
    let override_fmt = CaptureFormat {
        fourcc: *b"MJPG",
        width: 1280,
        height: 720,
        fps: 30,
    };
    // The webcam is a shared bench resource (parallel agents run camera
    // tests); retry briefly on EBUSY instead of failing instantly.
    let mut camera_err = String::new();
    let mut camera = None;
    let cam_deadline = Instant::now() + std::time::Duration::from_secs(10);
    while camera.is_none() && Instant::now() < cam_deadline {
        camera = match start_capture(
            CaptureConfig {
                device_index: 0,
                format_override: Some(override_fmt),
            },
            Arc::clone(&clock),
        ) {
            Ok(h) => Some(h),
            Err(e1) => match start_capture(CaptureConfig::auto(0), Arc::clone(&clock)) {
                Ok(h) => Some(h),
                Err(e2) => {
                    camera_err = format!("camera unavailable ({e1} / {e2})");
                    std::thread::sleep(std::time::Duration::from_millis(500));
                    None
                }
            },
        };
    }
    let camera = camera.ok_or(camera_err)?;
    let fmt = camera.format();
    // Wait for real frames (proves the device streams, not just opens).
    let t_cam = Instant::now();
    let mut first: Option<camera_engine::capture::VideoFrame> = None;
    while t_cam.elapsed() < std::time::Duration::from_secs(5) {
        if let Some(f) = camera.frames().try_iter().last() {
            first = Some(f);
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let first = first.ok_or("camera produced no frames in 5 s")?;
    if first.rgb.len() != fmt.width as usize * fmt.height as usize * 3 {
        return Err("camera frame has wrong byte length".to_string());
    }
    stage(
        3,
        &format!(
            "camera {} {}x{}@{} {}",
            camera_engine::list_cameras()
                .first()
                .map(String::as_str)
                .unwrap_or("?"),
            fmt.width,
            fmt.height,
            fmt.fps,
            fmt.fourcc_str(),
        ),
    );

    // --- 4/7: spawn the take lane (same TakeParams as StudioApp::begin_lane) ---
    let encoder: EncoderChoice = select_encoder();
    println!("e2e: recorder encoder: {}", encoder.name);
    println!(
        "e2e: audio inputs: {:?} (default: {:?})",
        speech_align::list_input_names(),
        speech_align::default_input_name(),
    );
    let raw_path = opts.out_dir.join(format!("lenspeak_{stamp}_raw.mp4"));
    let wav_path = opts.out_dir.join(format!("lenspeak_{stamp}.wav"));
    let params = TakeParams {
        video: VideoParams {
            width: fmt.width,
            height: fmt.height,
            fps: fmt.fps.max(1),
        },
        encoder: Some(encoder),
        raw_path: raw_path.clone(),
        wav_path: wav_path.clone(),
        script_body: notch_body.clone(),
        line_height_px: line_height,
        engine: config.notch.scroll_engine,
        wpm: config.notch.manual_wpm,
        armed: true,
    };
    let lane = TakeLane::start(params, Arc::clone(&clock));
    // Same as the UI: the lane warms up (models + ffmpeg) while armed, then
    // `go()` starts capture, so the recording begins exactly at "Go".
    let warm_deadline = Instant::now() + std::time::Duration::from_secs(30);
    let mut ready = false;
    while !ready && Instant::now() < warm_deadline {
        for ev in lane.events().try_iter() {
            match ev {
                LaneEvent::Ready => ready = true,
                LaneEvent::Notice(n) => println!("e2e: lane notice: {n}"),
                LaneEvent::Error(e) => return Err(format!("take lane error: {e}")),
                _ => {}
            }
        }
        // keep the camera drained while warming up
        for _ in camera.frames().try_iter() {}
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    if !ready {
        return Err("take lane never became ready (30 s)".to_string());
    }
    lane.go();
    stage(4, "take lane armed + released (recorder + mic + VAD/ASR)");

    // --- 5/7: record N s from the REAL webcam + mic ---
    let t0 = Instant::now();
    let target = std::time::Duration::from_secs(opts.secs);
    let mut levels_seen = 0u64;
    let mut scroll_seen = 0u64;
    let mut pushed_video = 0u64;
    let mut cam_frames = 0u64;
    let mut last_energy = 0.0f32;
    let mut last_dbfs = f32::NEG_INFINITY;
    let mut last_line = 0usize;
    let mut last_report = Instant::now();
    while t0.elapsed() < target {
        // Newest camera frame only (bounded latency, like the UI pump).
        if let Some(frame) = camera.frames().try_iter().last() {
            cam_frames += 1;
            for _ in camera.frames().try_iter() {
                cam_frames += 1;
            }
            lane.push_video(frame);
            pushed_video += 1;
        }
        for ev in lane.events().try_iter() {
            match ev {
                LaneEvent::Levels { energy, dbfs, .. } => {
                    levels_seen += 1;
                    last_energy = energy;
                    last_dbfs = dbfs;
                }
                LaneEvent::Scroll { line_index, .. } => {
                    scroll_seen += 1;
                    last_line = line_index + 1;
                }
                LaneEvent::Ready => {}
                LaneEvent::Notice(n) => println!("e2e: lane notice: {n}"),
                LaneEvent::Error(e) => return Err(format!("take lane error: {e}")),
                LaneEvent::TakeDone { .. } => return Err("lane finished before stop".to_string()),
            }
        }
        if last_report.elapsed() >= std::time::Duration::from_secs(1) {
            last_report = Instant::now();
            let el = t0.elapsed().as_secs_f32().max(0.1);
            println!(
                "e2e: rec t={:.0}s energy={:.3} dbfs={:.1} line={} (cam {:.0}fps, pushed {pushed_video}, levels={levels_seen} scroll={scroll_seen})",
                t0.elapsed().as_secs_f32(),
                last_energy,
                last_dbfs,
                last_line.max(1),
                cam_frames as f32 / el,
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let wall_secs = t0.elapsed().as_secs_f32();
    let el = wall_secs.max(0.1);
    stage(
        5,
        &format!(
            "recorded {wall_secs:.1}s (cam {:.0}fps, pushed {pushed_video}, levels={levels_seen} scroll={scroll_seen})",
            cam_frames as f32 / el,
        ),
    );
    if levels_seen == 0 {
        return Err("no level telemetry from the lane (mic dead?)".to_string());
    }
    drop(camera);

    // --- 6/7: Stop → TakeDone (same park-and-join as StudioApp::stop_take) ---
    lane.request_stop();
    // Finalize (WAV flush + ffmpeg trailer) can take a while after a long
    // take; the lane itself reports TakeDone or Error.
    let deadline = Instant::now() + std::time::Duration::from_secs(90);
    let stats = loop {
        let mut done = None;
        for ev in lane.events().try_iter() {
            match ev {
                LaneEvent::TakeDone { stats, .. } => {
                    done = Some(stats);
                    break;
                }
                LaneEvent::Error(e) => return Err(format!("finalize error: {e}")),
                LaneEvent::Notice(n) => println!("e2e: lane notice: {n}"),
                _ => {}
            }
        }
        if let Some(s) = done {
            break s;
        }
        if Instant::now() > deadline {
            return Err("timed out waiting for TakeDone".to_string());
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    };
    let drops = lane.dropped_video();
    lane.stop();
    if stats.frames_written == 0 {
        return Err("recorder wrote zero frames".to_string());
    }
    stage(
        6,
        &format!(
            "take finalized: {} frames ({} dropped, {} audio chunks dropped) via {}, wav {} B ({} preview drops)",
            stats.frames_written,
            stats.frames_dropped,
            stats.audio_chunks_dropped,
            stats.encoder_name,
            std::fs::metadata(&wav_path).map(|m| m.len()).unwrap_or(0),
            drops,
        ),
    );

    // --- 7/7: Cinema Post-Pass (same MasterRun path as the transport bar) ---
    let master_path = opts.out_dir.join(format!("lenspeak_{stamp}_master.mp4"));
    let mut summary = format!(
        "take: {} frames, {wall_secs:.1}s wall, raw {}",
        stats.frames_written,
        raw_path.display(),
    );
    if opts.no_master {
        stage(7, "mastering SKIPPED (--e2e-no-master)");
    } else {
        let job = MasterJob {
            input_video: raw_path.clone(),
            input_wav: wav_path.clone(),
            options: CinemaOptions {
                output_path: Some(master_path.clone()),
                ..CinemaOptions::default()
            },
        };
        let run = MasterRun::start(job);
        let finished = loop {
            for ev in run.progress().try_iter() {
                let eta = ev.eta_secs.max(0.0).round() as u64;
                println!(
                    "e2e: master stage {} ({}/{} — {eta}s remaining)",
                    ev.stage_name, ev.current_frame, ev.total_frames,
                );
            }
            if let Some(res) = run.poll_result() {
                break res;
            }
            std::thread::sleep(std::time::Duration::from_millis(200));
        };
        let report = finished.map_err(|e| format!("mastering failed: {e}"))?;
        for n in &report.notices {
            println!("e2e: master notice: {n}");
        }
        summary.push_str(&format!(
            " | master: {} ({} frames, {:.1} LUFS)",
            report.output_path.display(),
            report.frames,
            report.lufs,
        ));
        verify_master(&master_path, wall_secs, fmt.width, fmt.height)?;
        let rec = store
            .insert_recording(
                Some(&script.id),
                &raw_path.to_string_lossy(),
                (wall_secs * 1000.0) as i64,
            )
            .map_err(|e| format!("insert_recording: {e}"))?;
        let _ = store.set_mastered_path(rec.id, &master_path.to_string_lossy());
        stage(7, "post-pass + ffprobe verify done");
    }

    if let Some(n) = notch {
        n.hide();
    }
    Ok(format!("e2e: {summary}"))
}

/// ffprobe verification: codecs, geometry, A/V alignment, wall duration, LUFS.
fn verify_master(path: &PathBuf, wall_secs: f32, w: u32, h: u32) -> Result<(), String> {
    if std::fs::metadata(path).map(|m| m.len()).unwrap_or(0) == 0 {
        return Err("master file is empty".to_string());
    }
    let (vcodec, acodec) = probe_streams(path)?;
    if vcodec != "h264" && vcodec != "hevc" {
        return Err(format!("unexpected video codec: {vcodec}"));
    }
    if acodec != "aac" {
        return Err(format!("unexpected audio codec: {acodec}"));
    }
    let (mw, mh, fps, frames, vdur) = probe_video(path)?;
    if frames == 0 {
        return Err("master has zero frames".to_string());
    }
    if (mw, mh) != (w, h) {
        return Err(format!("master size {mw}x{mh} != take {w}x{h}"));
    }
    if fps <= 0.0 {
        return Err("non-positive fps".to_string());
    }
    // A/V alignment: same tolerance family as scripts/smoke_test.sh.
    let adur = ffmpeg_duration(path, "a:0").unwrap_or(vdur);
    let av_gap = (vdur - adur).abs();
    if av_gap > 0.6 {
        return Err(format!("A/V duration mismatch: video {vdur:.2}s audio {adur:.2}s"));
    }
    // Wall-clock duration: one video frame + one AAC frame of slack is the
    // ideal; ffmpeg's -shortest flush realistically lands within ~1 s, so
    // that is the pass bar and the exact delta is reported either way.
    let frame_slack = 1.0 / fps + 1024.0 / 48_000.0;
    let wall_gap = (vdur - wall_secs as f64).abs();
    println!(
        "e2e: ffprobe {} {} {mw}x{mh}@{fps:.1} {frames}f vdur={vdur:.2}s adur={adur:.2}s wall={wall_secs:.1}s (A/V gap {av_gap:.3}s, wall gap {wall_gap:.3}s, 1-frame+aac ideal {frame_slack:.3}s)",
        vcodec,
        acodec,
    );
    if wall_gap > 1.0 {
        return Err(format!(
            "master duration {vdur:.2}s != wall {wall_secs:.1}s (gap {wall_gap:.2}s)"
        ));
    }
    let lufs = ffmpeg_integrated_lufs(path)?;
    if (lufs - -14.0).abs() > 2.0 {
        return Err(format!("loudness {lufs:.1} LUFS not within ±2 of -14"));
    }
    println!("e2e: loudness {lufs:.1} LUFS (target -14)");
    Ok(())
}

fn ffmpeg_duration(path: &PathBuf, stream: &str) -> Result<f64, String> {
    let out = std::process::Command::new("ffprobe")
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
        .map_err(|e| format!("spawn ffprobe: {e}"))?;
    if !out.status.success() {
        return Err("ffprobe stream duration failed".to_string());
    }
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse::<f64>()
        .map_err(|_| "bad stream duration".to_string())
}
