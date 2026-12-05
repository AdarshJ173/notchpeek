//! Live voice-following demo: capture -> VAD -> Moonshine ASR -> aligner.
//!
//! ```sh
//! cargo run -p speech-align --example live_follow -- script.txt [--wav speech16k.wav] [--models DIR] [--secs N]
//! ```
//!
//! * Without `--wav`, opens the real default microphone (`start_capture`),
//!   writes the lossless WAV to the temp dir, and follows for `--secs`
//!   (default 30).
//! * With `--wav`, a 16 kHz mono WAV stands in for the mic (deterministic
//!   testing of the identical downstream chain), paced at real time.
//! * `--models` overrides the shared `<data_dir>/lenspeak/models` dir for
//!   both VAD and ASR (hermetic runs / CI fixtures).
//!
//! Prints each ASR partial plus every cursor move (`word i/N`, speaking
//! flag, trailing context). Requires the Moonshine triple; exits 2 with
//! the searched paths when it is absent.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use speech_align::{
    AsrRunner, AsrStatus, Script, ScrollDriver, StableTokenFilter, VAD_FRAME_SAMPLES, VadEngine,
    dbfs_of_rms, energy_of_dbfs, rms_of,
};

const LINE_HEIGHT_PX: f32 = 24.0;

fn usage() -> ! {
    eprintln!(
        "usage: live_follow <script.txt> [--wav speech16k.wav] [--models DIR] [--secs N]"
    );
    std::process::exit(2);
}

fn main() {
    let mut script_path: Option<PathBuf> = None;
    let mut wav_path: Option<PathBuf> = None;
    let mut models_dir: Option<PathBuf> = None;
    let mut secs: u64 = 30;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--wav" => wav_path = args.next().map(PathBuf::from),
            "--models" => models_dir = args.next().map(PathBuf::from),
            "--secs" => {
                secs = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--secs needs a number");
                    std::process::exit(2);
                })
            }
            other if other.starts_with("--") => {
                eprintln!("unknown flag {other}");
                usage();
            }
            other => {
                if script_path.is_some() {
                    usage();
                }
                script_path = Some(PathBuf::from(other));
            }
        }
    }
    let Some(script_path) = script_path else { usage() };

    let body = std::fs::read_to_string(&script_path).unwrap_or_else(|e| {
        eprintln!("read {}: {e}", script_path.display());
        std::process::exit(2);
    });
    let script = Script::from_text(&body, LINE_HEIGHT_PX);
    if script.is_empty() {
        eprintln!("script {} holds no words", script_path.display());
        std::process::exit(2);
    }

    let mut vad = match &models_dir {
        Some(dir) => VadEngine::load_from_dir(dir, Default::default()),
        None => VadEngine::load(),
    };
    println!("VAD: {:?}", vad.status());
    let asr = match &models_dir {
        Some(dir) => AsrRunner::try_load_from(dir),
        None => AsrRunner::try_load(),
    };
    match asr.status() {
        AsrStatus::Ready { model_path, backend } => {
            println!("ASR: ready ({backend:?}) via {}", model_path.display());
        }
        AsrStatus::Unavailable { reason, searched } => {
            eprintln!("ASR unavailable: {reason}");
            eprintln!("looked for:");
            for p in searched {
                eprintln!("  {}", p.display());
            }
            std::process::exit(2);
        }
    }
    let mut driver = ScrollDriver::new(
        script,
        core_state::config::ScrollEngine::VoiceLockedAsr,
        145.0,
    );
    let total = driver.aligner_mut().script().len();
    println!("script: {total} words — speak now");

    let mut stable = StableTokenFilter::new();
    if let Some(wav) = wav_path {
        drive_wav(&wav, &mut vad, &asr, &mut stable, &mut driver, total);
    } else {
        drive_mic(secs, &mut vad, &asr, &mut stable, &mut driver, total);
    }
    println!("\nfinal cursor: word {}/{}", driver.word_index(), total);
    asr.shutdown();
}

/// Shared per-frame pump: VAD gate + ASR feed + stable-token filter +
/// cursor ticks. Returns the number of fresh STABLE tokens consumed.
fn pump_frame(
    frame: &[f32; VAD_FRAME_SAMPLES],
    vad: &mut VadEngine,
    asr: &AsrRunner,
    stable: &mut StableTokenFilter,
    driver: &mut ScrollDriver,
    total: usize,
    elapsed_s: f32,
) -> usize {
    let decision = vad.process_frame(frame).unwrap_or_else(|e| {
        eprintln!("vad error: {e}");
        std::process::exit(1);
    });
    let energy = energy_of_dbfs(dbfs_of_rms(rms_of(frame)));
    asr.push_audio(frame);
    let mut tokens: Vec<String> = Vec::new();
    for ev in asr.drain_events() {
        println!("  ASR @ {elapsed_s:5.1}s: {:?} (conf {:.2})", ev.text, ev.confidence);
        tokens.extend(stable.push(
            &ev.text.split_whitespace().map(|s| s.to_string()).collect::<Vec<_>>(),
            ev.confidence,
            ev.is_final,
        ));
    }
    if let Some(err) = asr.take_last_error() {
        eprintln!("  asr worker: {err}");
    }
    if let Some(cmd) =
        driver.update(VAD_FRAME_SAMPLES as f32 / 16_000.0, energy, decision.speaking, &tokens)
    {
        let pace = driver.measured_wpm();
        let words = driver.aligner_mut().script().words();
        // Trailing context: the words just spoken (cursor = next expected).
        let start = cmd.word_index.saturating_sub(6);
        let end = cmd.word_index.min(words.len());
        let ctx: Vec<&str> = words[start..end].iter().map(|w| w.original.as_str()).collect();
        println!(
            "  CURSOR @ {elapsed_s:5.1}s: word {}/{} speaking={} pace={:.0}wpm ctx={:?}",
            cmd.word_index,
            total,
            decision.speaking,
            pace,
            ctx
        );
    }
    tokens.len()
}

fn drive_wav(path: &Path, vad: &mut VadEngine, asr: &AsrRunner, stable: &mut StableTokenFilter, driver: &mut ScrollDriver, total: usize) {
    let mut reader = hound::WavReader::open(path).unwrap_or_else(|e| {
        eprintln!("open {}: {e}", path.display());
        std::process::exit(2);
    });
    let spec = reader.spec();
    if spec.sample_rate != 16_000 || spec.channels != 1 {
        eprintln!(
            "need 16 kHz mono wav, got {spec:?} (convert: ffmpeg -i in.wav -ar 16000 -ac 1 out.wav)"
        );
        std::process::exit(2);
    }
    let pcm: Vec<f32> = reader.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect();
    println!("source: {} ({} samples, {:.1}s)", path.display(), pcm.len(), pcm.len() as f32 / 16_000.0);
    let frame_dt = std::time::Duration::from_secs_f32(VAD_FRAME_SAMPLES as f32 / 16_000.0);
    let t0 = std::time::Instant::now();
    let mut elapsed = 0.0f32;
    for chunk in pcm.chunks(VAD_FRAME_SAMPLES) {
        if chunk.len() < VAD_FRAME_SAMPLES {
            break;
        }
        let mut frame = [0.0f32; VAD_FRAME_SAMPLES];
        frame.copy_from_slice(chunk);
        let tick = std::time::Instant::now();
        pump_frame(&frame, vad, asr, stable, driver, total, elapsed);
        elapsed += VAD_FRAME_SAMPLES as f32 / 16_000.0;
        // Best-effort real-time pacing (ASR hops block, so this drifts).
        let spent = tick.elapsed();
        if spent < frame_dt {
            std::thread::sleep(frame_dt - spent);
        }
    }
    // Flush: the last in-audio hop lands ~2 s after the final frame and
    // its transcript is the definitive full-window result. Trailing silence
    // decodes to empty (EOS first, correctly not emitted), so one post-audio
    // event — or an 8 s hard cap when the tail is pure silence — ends it.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(8);
    while std::time::Instant::now() < deadline {
        let frame = [0.0f32; VAD_FRAME_SAMPLES];
        if pump_frame(&frame, vad, asr, stable, driver, total, elapsed) > 0 {
            // First post-audio transcript: the definitive final window (the
            // worker is sequential, so nothing newer is in flight).
            for _ in 0..4 {
                let frame = [0.0f32; VAD_FRAME_SAMPLES];
                pump_frame(&frame, vad, asr, stable, driver, total, elapsed);
            }
            break;
        }
        elapsed += VAD_FRAME_SAMPLES as f32 / 16_000.0;
        std::thread::sleep(frame_dt);
    }
    eprintln!("wall time: {:?}", t0.elapsed());
}

fn drive_mic(secs: u64, vad: &mut VadEngine, asr: &AsrRunner, stable: &mut StableTokenFilter, driver: &mut ScrollDriver, total: usize) {
    use ringbuf::traits::Consumer as _;
    let clock = Arc::new(core_state::MediaClock::new(48_000));
    let wav_out = std::env::temp_dir().join("lenspeak-live-follow.wav");
    let cfg = speech_align::CaptureConfig::default();
    let (capture, mut vad_cons) = speech_align::start_capture(&cfg, clock, &wav_out)
        .unwrap_or_else(|e| {
            eprintln!("mic capture: {e}");
            eprintln!("hint: pass --wav <16k-mono.wav> to run without a microphone");
            std::process::exit(2);
        });
    println!(
        "mic: {} Hz, {} ch — recording {}s to {}",
        capture.sample_rate,
        capture.channels,
        secs,
        wav_out.display()
    );
    let t0 = std::time::Instant::now();
    let mut buf = vec![0.0f32; VAD_FRAME_SAMPLES];
    let mut elapsed = 0.0f32;
    while t0.elapsed() < std::time::Duration::from_secs(secs) {
        let n = vad_cons.pop_slice(&mut buf);
        if n == 0 {
            std::thread::sleep(std::time::Duration::from_millis(2));
            continue;
        }
        // Partial ring reads are zero-padded (VAD tolerates one padded
        // frame; the ASR window absorbs it).
        for s in &mut buf[n..] {
            *s = 0.0;
        }
        let mut frame = [0.0f32; VAD_FRAME_SAMPLES];
        frame.copy_from_slice(&buf);
        pump_frame(&frame, vad, asr, stable, driver, total, elapsed);
        elapsed += n as f32 / 16_000.0;
    }
    capture.stop();
}
