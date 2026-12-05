//! `--smoke-test`: headless end-to-end run of the real cinema pipeline.
//!
//! Generates a noisy 720p clip + noisy speech WAV with ffmpeg, runs
//! [`MasterJob`] (zero models → graceful CPU path), then ffprobe-verifies
//! codecs, frame count, A/V duration match, and −14 LUFS loudness. Exits
//! non-zero (via the returned code) on any failure.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::AtomicBool;

use cinema_master::pipeline::{
    CinemaOptions, MasterJob, ffmpeg_integrated_lufs, probe_streams, probe_video,
};

fn run(cmd: &str, args: &[&str]) -> Result<String, String> {
    let out = Command::new(cmd)
        .args(args)
        .output()
        .map_err(|e| format!("spawn {cmd}: {e}"))?;
    if out.status.success() {
        return Ok(String::from_utf8_lossy(&out.stdout).to_string());
    }
    Err(format!(
        "{cmd} failed: {}",
        String::from_utf8_lossy(&out.stderr).trim()
    ))
}

fn ffprobe_duration(path: &Path, stream: &str) -> Result<f64, String> {
    let out = run(
        "ffprobe",
        &[
            "-v",
            "error",
            "-select_streams",
            stream,
            "-show_entries",
            "stream=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            &path.to_string_lossy(),
        ],
    )?;
    out.trim()
        .parse::<f64>()
        .map_err(|_| format!("bad {stream} duration: {out:?}"))
}

fn wav_duration_secs(path: &Path) -> Result<f64, String> {
    let reader = hound::WavReader::open(path).map_err(|e| format!("wav open: {e}"))?;
    let spec = reader.spec();
    let samples = reader.len() as f64 / spec.channels as f64;
    if spec.sample_rate == 0 {
        return Err("wav sample rate is zero".to_string());
    }
    Ok(samples / spec.sample_rate as f64)
}

/// Run the full smoke test. Returns a process exit code (0 = pass).
pub fn run_smoke_test() -> i32 {
    match smoke_inner() {
        Ok(summary) => {
            println!("{summary}");
            println!("smoke-test: PASS");
            0
        }
        Err(e) => {
            eprintln!("smoke-test: FAIL: {e}");
            1
        }
    }
}

fn smoke_inner() -> Result<String, String> {
    let dir: PathBuf = std::env::temp_dir().join(format!("lenspeak-smoke-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let input_video = dir.join("smoke_in.mp4");
    let input_wav = dir.join("smoke_in.wav");

    // Noisy 720p clip, 3 s @ 30 fps.
    run(
        "ffmpeg",
        &[
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=1280x720:rate=30:duration=3",
            "-vf",
            "noise=alls=30:allf=t",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            &input_video.to_string_lossy(),
        ],
    )?;
    // Noisy speech-ish WAV at a sane level: 220 Hz tone + pink noise,
    // mixed dry then single-pass normalized to -20 LUFS / -2 dBTP. (A
    // clipped/hot input would fight the mastering compressor + true-peak
    // limiter and prove nothing.)
    run(
        "ffmpeg",
        &[
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:duration=3",
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=color=pink:duration=3:seed=7",
            "-filter_complex",
            "[0:a][1:a]amix=inputs=2:normalize=0,loudnorm=I=-20:TP=-2:LRA=7",
            "-ar",
            "48000",
            "-ac",
            "2",
            &input_wav.to_string_lossy(),
        ],
    )?;

    let job = MasterJob {
        input_video: input_video.clone(),
        input_wav: input_wav.clone(),
        options: CinemaOptions {
            target_lufs: -14.0,
            ..CinemaOptions::default()
        },
    };
    let (progress_tx, progress_rx): (
        crossbeam_channel::Sender<cinema_master::pipeline::ProgressEvent>,
        crossbeam_channel::Receiver<cinema_master::pipeline::ProgressEvent>,
    ) = crossbeam_channel::unbounded();
    // Drain progress so the bounded... (unbounded here) pipe never blocks.
    let drain = std::thread::spawn(move || {
        let mut stages = Vec::new();
        for ev in progress_rx {
            stages.push(ev.stage_name);
        }
        stages
    });
    let cancel = AtomicBool::new(false);
    let report = job.run(&progress_tx, &cancel)?;
    drop(progress_tx);
    let stages = drain.join().unwrap_or_default();

    // --- ffprobe verification ---
    let (vcodec, acodec) = probe_streams(&report.output_path)?;
    if vcodec != "h264" && vcodec != "hevc" {
        return Err(format!("unexpected video codec: {vcodec}"));
    }
    if acodec != "aac" {
        return Err(format!("unexpected audio codec: {acodec}"));
    }
    if report.frames == 0 {
        return Err("master has zero frames".to_string());
    }
    let (w, h, fps, _frames, vdur) = probe_video(&report.output_path)?;
    if (w, h) != (1280, 720) {
        return Err(format!("unexpected master size: {w}x{h}"));
    }
    if fps <= 0.0 {
        return Err("non-positive fps".to_string());
    }
    let adur = ffprobe_duration(&report.output_path, "a:0").unwrap_or(vdur);
    if (vdur - adur).abs() > 0.6 {
        return Err(format!("A/V duration mismatch: video {vdur:.2}s audio {adur:.2}s"));
    }
    let wav_dur = wav_duration_secs(&input_wav)?;
    if (vdur - wav_dur).abs() > 0.6 {
        return Err(format!(
            "master duration {vdur:.2}s != input {wav_dur:.2}s"
        ));
    }
    let lufs = ffmpeg_integrated_lufs(&report.output_path)?;
    if (lufs - -14.0).abs() > 2.0 {
        return Err(format!("loudness {lufs:.1} LUFS not within ±2 of -14"));
    }

    Ok(format!(
        "master: {} | video {vcodec} {w}x{h}@{fps:.1} {} frames {vdur:.2}s | audio {acodec} {adur:.2}s | loudness {lufs:.1} LUFS (report {:.1}) | stages seen: {} | notices: {}",
        report.output_path.display(),
        report.frames,
        report.lufs,
        stages.len(),
        report.notices.len(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_duration_math() {
        // 48000 Hz stereo, 96000 frames total → 1.0 s... via len()/channels.
        let dir = std::env::temp_dir().join("lenspeak-smoke-test");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("d.wav");
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(&p, spec).unwrap();
        for _ in 0..96_000 {
            w.write_sample(0i16).unwrap();
        }
        w.finalize().unwrap();
        let d = wav_duration_secs(&p).unwrap();
        assert!((d - 1.0).abs() < 1e-6, "{d}");
        std::fs::remove_file(&p).ok();
    }
}
