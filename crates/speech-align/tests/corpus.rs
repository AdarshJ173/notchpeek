//! Long-form streaming conformance: ~150-word script over 3 paragraphs,
//! synthesized with espeak-ng at two speeds with pauses, ad-lib insertions
//! (spoken but NOT in the script), a repeated sentence (restart), and
//! seeded background noise at 10 dB SNR — streamed through the REAL
//! pipeline (Silero VAD -> Moonshine worker -> StableTokenFilter ->
//! ScrollDriver) paced at real time.
//!
//! Gated: needs `LENSPEAK_TEST_MODELS_DIR` (Moonshine triple + Silero) plus
//! `espeak-ng` and `ffmpeg` on PATH, else skips cleanly. Run it, don't just
//! trust it:
//! `LENSPEAK_TEST_MODELS_DIR=... cargo test --release -p speech-align --test corpus -- --nocapture`
//!
//! Metrics per config: cursor error (words) over time, max lag (ms) from a
//! word's spoken time to confirmation, false-jump count (must be 0).

use std::path::{Path, PathBuf};

use speech_align::{
    AsrRunner, MoonshineStreamConfig, Script, ScrollDriver, StableTokenFilter, VAD_FRAME_SAMPLES,
    VadEngine, dbfs_of_rms, energy_of_dbfs, rms_of,
};

/// One synthesized sentence and where its words live in the script.
struct Sentence {
    text: &'static str,
    /// espeak-ng `-s` speed.
    speed: u32,
    /// Script word range, or `None` for ad-libs (unscripted speech).
    script_range: Option<std::ops::Range<usize>>,
    /// True when this re-speaks an earlier range (restart, not new words).
    repeat_of: Option<std::ops::Range<usize>>,
}

/// The corpus: (script body for the driver, sentences in spoken order).
fn corpus() -> (String, Vec<Sentence>) {
    // Paragraphs: P1 @130, P2 @175, P3 @130. Ad-libs @150 (unscripted).
    // P1's last sentence is spoken twice (restart).
    let p1: &[(&str, u32)] = &[
        ("Welcome back to the workshop.", 130),
        ("Today we build a voice locked teleprompter from scratch.", 130),
        ("The notch listens while you speak.", 130),
        ("Every word you say moves the text.", 130),
        ("Pause anytime and the display holds still.", 130),
        ("Let us begin with a simple calibration line.", 130),
        ("Read each line slowly and clearly for the best tracking.", 130),
    ];
    let p1_repeat: &[(&str, u32)] =
        &[("Read each line slowly and clearly for the best tracking.", 130)];
    let adlib1: &[(&str, u32)] =
        &[("By the way, the coffee machine is broken again.", 150)];
    let p2: &[(&str, u32)] = &[
        ("The decoder runs every half second.", 175),
        ("Short tails keep latency low.", 175),
        ("Agreement across partials removes the garbage.", 175),
        ("Confidence gates the noise.", 175),
        ("Endpoints flush at phrase pauses.", 175),
        ("Prediction bridges the gaps between hops.", 175),
        ("The cursor follows your voice smoothly.", 175),
        ("Measure the lag on every word and keep false jumps at zero.", 175),
    ];
    let adlib2: &[(&str, u32)] = &[("Someone left the studio door open.", 150)];
    let p3: &[(&str, u32)] = &[
        ("Thanks for listening to this demonstration.", 130),
        ("The system tracked every sentence.", 130),
        ("Pauses never moved the cursor.", 130),
        ("Repeats snapped back cleanly.", 130),
        ("Noise never broke the lock.", 130),
        ("This is the end of the test script.", 130),
        ("Speak the final line with steady pace and clear voice.", 130),
        ("Good luck and goodbye.", 130),
    ];

    let mut body = String::new();
    let mut sentences: Vec<Sentence> = Vec::new();
    let mut next_idx = 0usize;
    push_para(&mut body, &mut sentences, &mut next_idx, p1);
    // Restart: last P1 sentence re-spoken, mapped to its original indices.
    let p1_last_start = next_idx - p1.last().unwrap().0.split_whitespace().count();
    for (text, speed) in p1_repeat {
        sentences.push(Sentence {
            text,
            speed: *speed,
            script_range: None,
            repeat_of: Some(p1_last_start..next_idx),
        });
    }
    for (text, speed) in adlib1 {
        sentences.push(Sentence {
            text,
            speed: *speed,
            script_range: None,
            repeat_of: None,
        });
    }
    push_para(&mut body, &mut sentences, &mut next_idx, p2);
    for (text, speed) in adlib2 {
        sentences.push(Sentence {
            text,
            speed: *speed,
            script_range: None,
            repeat_of: None,
        });
    }
    push_para(&mut body, &mut sentences, &mut next_idx, p3);
    assert!(next_idx >= 145 && next_idx <= 155, "script words: {next_idx}");
    (body, sentences)
}

/// Append one script paragraph: words join the script body and the spoken
/// order, with contiguous script indices.
fn push_para(
    body: &mut String,
    sentences: &mut Vec<Sentence>,
    next_idx: &mut usize,
    lines: &[(&'static str, u32)],
) {
    for (i, (text, speed)) in lines.iter().enumerate() {
        let n = text.split_whitespace().count();
        let range = *next_idx..*next_idx + n;
        *next_idx += n;
        if i > 0 {
            body.push(' ');
        }
        body.push_str(text);
        sentences.push(Sentence {
            text,
            speed: *speed,
            script_range: Some(range),
            repeat_of: None,
        });
    }
    body.push('\n');
}

/// Deterministic PRNG (LCG) for seeded noise.
struct Lcg(u64);

impl Lcg {
    /// Uniform in [-1, 1): high 24 bits of the state, scaled exactly.
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        ((self.0 >> 40) & 0xFF_FFFF) as f32 / 16_777_216.0 * 2.0 - 1.0
    }
}

/// Synthesize one sentence to 16 kHz mono f32. Returns `None` when the
/// toolchain is missing (caller skips).
fn synth_sentence(workdir: &Path, idx: usize, text: &str, speed: u32) -> Option<Vec<f32>> {
    let raw = workdir.join(format!("s{idx}.wav"));
    let out = workdir.join(format!("s{idx}_16k.wav"));
    let espeak = std::process::Command::new("espeak-ng")
        .args(["-v", "en-us", "-s", &speed.to_string(), "-a", "100", text, "-w"])
        .arg(&raw)
        .output()
        .ok()?;
    if !espeak.status.success() {
        return None;
    }
    let conv = std::process::Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-i"])
        .arg(&raw)
        .args(["-ar", "16000", "-ac", "1"])
        .arg(&out)
        .output()
        .ok()?;
    if !conv.status.success() {
        return None;
    }
    let mut reader = hound::WavReader::open(&out).ok()?;
    let spec = reader.spec();
    if spec.sample_rate != 16_000 || spec.channels != 1 {
        return None;
    }
    Some(reader.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect())
}

/// Build the corpus mix + word-level ground truth.
/// Returns (audio, word_times, script_len) where word_times holds
/// (sample, script_idx) per spoken script word in spoken order.
fn build_corpus(
    workdir: &Path,
    sentences: &[Sentence],
) -> Option<(Vec<f32>, Vec<(u32, usize)>, usize)> {
    const PARA_GAP: usize = 24_000; // 1.5 s between paragraphs/ad-libs
    const SENT_GAP: usize = 3_200; // 0.2 s between sentences
    let mut audio: Vec<f32> = Vec::new();
    let mut word_times: Vec<(u32, usize)> = Vec::new();
    let mut speech_sq = 0.0f64;
    let mut speech_n = 0u64;
    let mut para_break = true;
    for (idx, s) in sentences.iter().enumerate() {
        let pcm = synth_sentence(workdir, idx, s.text, s.speed)?;
        if !para_break {
            audio.extend(vec![0.0; SENT_GAP]);
        }
        if matches!(s.script_range, None) && s.repeat_of.is_none() {
            // Ad-lib: gap it off like a paragraph so the driver sees pauses.
            audio.extend(vec![0.0; PARA_GAP]);
        }
        let start = audio.len() as u32;
        let words: Vec<&str> = s.text.split_whitespace().collect();
        // Map to script indices: fresh range, repeated range, or none.
        let idx_of = |i: usize| -> Option<usize> {
            if let Some(r) = &s.script_range {
                Some(r.start + i)
            } else if let Some(r) = &s.repeat_of {
                Some(r.start + i)
            } else {
                None
            }
        };
        for (i, w) in words.iter().enumerate() {
            if let Some(si) = idx_of(i) {
                let t = start + ((i as u64 * pcm.len() as u64) / words.len() as u64) as u32;
                word_times.push((t, si));
            }
            let _ = w;
        }
        for v in &pcm {
            speech_sq += (*v as f64) * (*v as f64);
        }
        speech_n += pcm.len() as u64;
        audio.extend_from_slice(&pcm);
        para_break = false;
        // Paragraph gaps after ad-libs and at paragraph ends are handled by
        // the next iteration's leading gap; mark them here.
        if s.script_range.is_none() {
            para_break = true;
            audio.extend(vec![0.0; PARA_GAP]);
        }
    }
    if audio.is_empty() {
        return None;
    }
    // Trailing pad: a real take ends with a beat of silence, giving the
    // endpoint detector a clean drop and the final hops full coverage of
    // the last words (no abrupt mid-word cut).
    audio.extend(vec![0.0; 24_000]);
    // Background noise at 10 dB SNR (seeded, low-passed white). The
    // one-pole lowpass (alpha 0.15) has a white-noise gain of
    // sqrt(0.15/1.85) ≈ 0.285 on top of uniform RMS 0.577, so the feed is
    // scaled by 1/(0.577*0.285) ≈ 6.08 to land the target RMS exactly.
    let speech_rms = (speech_sq / speech_n.max(1) as f64).sqrt();
    let noise_rms = speech_rms / 10f64.powf(10.0 / 20.0);
    let mut rng = Lcg(0x12345678);
    let mut lp = 0.0f32;
    for v in audio.iter_mut() {
        let white = rng.next_f32();
        lp += 0.15 * (white - lp);
        *v = (*v + lp * noise_rms as f32 * 6.08).clamp(-1.0, 1.0);
    }
    let script_len = word_times.iter().map(|(_, i)| *i + 1).max().unwrap_or(0);
    // Persist the mix next to the per-sentence wavs for offline inspection
    // (levels, transcription probes via live_follow --wav).
    let mix_path = workdir.join("mix_16k.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    if let Ok(mut writer) = hound::WavWriter::create(&mix_path, spec) {
        for v in &audio {
            writer.write_sample((v.clamp(-1.0, 1.0) * 32767.0) as i16).ok();
        }
        writer.finalize().ok();
        eprintln!("corpus mix: {}", mix_path.display());
    }
    Some((audio, word_times, script_len))
}

/// True script position at `sample`: index of the last spoken script word.
/// Repeats map back to their original indices; ad-libs freeze it.
fn true_position(word_times: &[(u32, usize)], sample: u32) -> usize {
    let mut pos = 0usize;
    for (t, i) in word_times {
        if *t <= sample {
            pos = *i;
        } else {
            break;
        }
    }
    pos
}

struct RunMetrics {
    label: String,
    mean_abs_confirmed_err: f64,
    mean_abs_display_err: f64,
    max_lag_ms: f64,
    max_lead: usize,
    false_jumps: usize,
    final_cursor: usize,
    script_len: usize,
}

/// Stream the corpus through the real pipeline once, paced at real time.
fn run_once(
    models: &Path,
    cfg: MoonshineStreamConfig,
    label: &str,
    script_body: &str,
    audio: &[f32],
    word_times: &[(u32, usize)],
    script_len: usize,
) -> RunMetrics {
    let mut vad = VadEngine::load_from_dir(models, Default::default());
    assert!(vad.is_onnx(), "Silero model must load for the corpus run");
    let runner = AsrRunner::try_load_from_with(models, cfg);
    assert!(runner.is_ready(), "Moonshine triple must load for the corpus run");
    let mut stable = StableTokenFilter::new();
    let mut driver = ScrollDriver::new(
        Script::from_text(script_body, 24.0),
        core_state::config::ScrollEngine::VoiceLockedAsr,
        145.0,
    );
    let frame_dt = std::time::Duration::from_secs_f32(512.0 / 16_000.0);
    let mut confirmed_at = vec![f64::INFINITY; script_len];
    let mut prev_confirmed = 0usize;
    let mut sum_conf_err = 0.0f64;
    let mut sum_disp_err = 0.0f64;
    let mut samples = 0u64;
    let mut max_lead = 0usize;
    let mut false_jumps = 0usize;
    let mut max_spoken = 0usize;
    let mut trace: Vec<(f32, usize, usize, usize, bool)> = Vec::new();
    let mut frame = [0.0f32; VAD_FRAME_SAMPLES];
    let mut chunks = audio.chunks_exact(512);
    loop {
        let tick = std::time::Instant::now();
        let piece = chunks.next();
        let audio_t = (samples * 512) as f64 / 16_000.0;
        match piece {
            Some(c) => frame.copy_from_slice(c),
            None => frame.fill(0.0),
        }
        let live = piece.is_some();
        let decision = vad.process_frame(&frame).expect("vad runs");
        let energy = energy_of_dbfs(dbfs_of_rms(rms_of(&frame)));
        // Always push (speech, then trailing silence): the worker's hops
        // and VAD-endpoint need fresh audio to flush the final phrase.
        // `live` only gates the VAD speaking flag, never the audio.
        let _ = runner.push_audio(&frame);
        let mut fresh: Vec<String> = Vec::new();
        let log_events = std::env::var("LENSPEAK_CORPUS_EVENTS").is_ok();
        for ev in runner.drain_events() {
            if log_events {
                eprintln!("  ev t={audio_t:5.1}s conf={:.2} final={} {:?}", ev.confidence, ev.is_final, ev.text);
            }
            fresh.extend(stable.push(
                &ev.text.split_whitespace().map(|s| s.to_string()).collect::<Vec<_>>(),
                ev.confidence,
                ev.is_final,
            ));
        }
        driver.update(512.0 / 16_000.0, energy, decision.speaking && live, &fresh);
        if let Some(err) = runner.take_last_error() {
            eprintln!("worker error @ {audio_t:.1}s: {err}");
        }
        let confirmed = driver.confirmed_cursor();
        if confirmed > prev_confirmed + 2 {
            eprintln!(
                "  jump @ {audio_t:5.1}s: {} -> {} on {:?}",
                prev_confirmed, confirmed, fresh
            );
        }
        prev_confirmed = confirmed;
        let shown = driver.word_index();
        let truth = true_position(word_times, (samples * 512) as u32);
        max_spoken = max_spoken.max(truth);
        sum_conf_err += (confirmed as f64 - truth as f64).abs();
        sum_disp_err += (shown as f64 - truth as f64).abs();
        samples += 1;
        max_lead = max_lead.max(shown.saturating_sub(confirmed));
        if confirmed > max_spoken + 2 {
            false_jumps += 1;
        }
        trace.push((
            samples as f32 * 512.0 / 16_000.0,
            truth,
            confirmed,
            shown,
            decision.speaking && live,
        ));
        if confirmed < script_len && confirmed_at[confirmed].is_infinite() {
            confirmed_at[confirmed] = audio_t;
        }
        let spent = tick.elapsed();
        if spent < frame_dt {
            std::thread::sleep(frame_dt - spent);
        }
        if piece.is_none() {
            // Trailing drain: stop 5 s after the audio ends.
            if (samples as usize) * 512 > audio.len() + 80_000 {
                break;
            }
        }
    }
    // Max lag: per word, first-confirmation time minus spoken time.
    let mut max_lag_ms = 0.0f64;
    for (t, i) in word_times {
        if *i < script_len && confirmed_at[*i].is_finite() {
            max_lag_ms = max_lag_ms.max(confirmed_at[*i] * 1000.0 - *t as f64 / 16.0);
        }
    }
    // False-jump episodes: contiguous runs of confirmed > max_spoken + 2.
    // (Spoken-max is tracked per sample below from the trace.)
    let mut episodes: Vec<(f32, f32, usize, usize)> = Vec::new();
    let mut open: Option<(f32, usize, usize)> = None;
    let mut spoken_max = 0usize;
    for (t, truth, conf, _, _) in &trace {
        spoken_max = spoken_max.max(*truth);
        if *conf > spoken_max + 2 {
            let peak = conf.saturating_sub(spoken_max);
            match &mut open {
                Some((_, _, p)) => *p = (*p).max(peak),
                None => open = Some((*t, *truth, peak)),
            }
        } else if let Some((start, start_truth, peak)) = open.take() {
            episodes.push((start, *t, start_truth, peak));
        }
    }
    if let Some((start, start_truth, peak)) = open {
        episodes.push((start, trace.last().map(|s| s.0).unwrap_or(0.0), start_truth, peak));
    }
    if !episodes.is_empty() {
        eprintln!("  false-jump episodes (start_s end_s truth_at_start peak_lead):");
        for (a, b, truth, peak) in episodes.iter().take(12) {
            eprintln!("    {a:6.1}s {b:6.1}s truth={truth:3} peak=+{peak}");
        }
        if episodes.len() > 12 {
            eprintln!("    … and {} more", episodes.len() - 12);
        }
    }
    // Decimated trace: one line per ~5 s (t truth confirmed shown speaking).
    eprintln!("  trace t/true/conf/shown/spk:");
    let mut last_bin = 0u64;
    for (t, truth, conf, shown, spk) in &trace {
        let bin = (*t / 5.0) as u64;
        if bin != last_bin {
            last_bin = bin;
            eprintln!("    {t:6.1}s {truth:3} {conf:3} {shown:3} {}", if *spk { "spk" } else { "---" });
        }
    }
    RunMetrics {
        label: label.to_string(),
        mean_abs_confirmed_err: sum_conf_err / samples.max(1) as f64,
        mean_abs_display_err: sum_disp_err / samples.max(1) as f64,
        max_lag_ms,
        max_lead,
        false_jumps,
        final_cursor: driver.confirmed_cursor(),
        script_len,
    }
}

/// Per-hop latency probe: transcribe fixed tails directly (release timing).
#[test]
fn moonshine_tail_latency_ab() {
    let Some(dir) = models_dir() else {
        eprintln!("SKIP: set LENSPEAK_TEST_MODELS_DIR for the latency probe");
        return;
    };
    let files = speech_align::find_moonshine_in(&dir).expect("triple present");
    let mut rec = speech_align::MoonshineRecognizer::load(&files.encoder, &files.decoder, &files.tokenizer)
        .expect("triple loads");
    let wav = read_fixture(&dir).expect("fixture present");
    for secs in [3.0f32, 4.0] {
        let n = (secs * 16_000.0) as usize;
        let tail = &wav[..n.min(wav.len())];
        // Warmup, then timed.
        rec.transcribe(tail).expect("transcribe runs");
        let t0 = std::time::Instant::now();
        let t = rec.transcribe(tail).expect("transcribe runs");
        let wall = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "tail {secs:.1}s: enc {:.0} ms + dec {:.0} ms = wall {:.0} ms ({} toks, conf {:.2})",
            t.encode_ms, t.decode_ms, wall, t.tokens, t.confidence
        );
        assert!(wall < 1000.0, "hop must stay tractable, got {wall:.0} ms");
    }
}

fn models_dir() -> Option<PathBuf> {
    let dir: PathBuf = std::env::var("LENSPEAK_TEST_MODELS_DIR").ok()?.into();
    if speech_align::find_moonshine_in(&dir).is_some() {
        Some(dir)
    } else {
        None
    }
}

fn read_fixture(dir: &Path) -> Option<Vec<f32>> {
    let path = dir.join("test_sentence_16k.wav");
    let mut reader = hound::WavReader::open(&path).ok()?;
    Some(reader.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect())
}

/// Full streaming conformance on the 150-word corpus, two cadences.
#[test]
fn corpus_streaming_conformance() {
    let Some(models) = models_dir() else {
        eprintln!("SKIP: set LENSPEAK_TEST_MODELS_DIR for the corpus run");
        return;
    };
    if std::process::Command::new("espeak-ng").arg("--version").output().is_err() {
        eprintln!("SKIP: espeak-ng not on PATH");
        return;
    }
    if std::process::Command::new("ffmpeg").arg("-version").output().is_err() {
        eprintln!("SKIP: ffmpeg not on PATH");
        return;
    }
    let workdir = std::env::temp_dir().join("lenspeak-corpus");
    std::fs::create_dir_all(&workdir).unwrap();
    let (body, sentences) = corpus();
    let (audio, word_times, script_len) =
        build_corpus(&workdir, &sentences).expect("corpus synthesis works");
    eprintln!(
        "corpus: {} samples ({:.1} s), {} script words, {} word events",
        audio.len(),
        audio.len() as f32 / 16_000.0,
        script_len,
        word_times.len()
    );
    let cfgs = [
        ("3.0s-tail/0.5s-hop", MoonshineStreamConfig { tail_seconds: 3.0, hop_samples: 8_000 }),
        ("4.0s-tail/0.75s-hop", MoonshineStreamConfig { tail_seconds: 4.0, hop_samples: 12_000 }),
    ];
    let mut results = Vec::new();
    for (label, cfg) in cfgs {
        results.push(run_once(&models, cfg, label, &body, &audio, &word_times, script_len));
    }
    for m in &results {
        eprintln!(
            "[{}] mean|confirmed-true|={:.2}w mean|display-true|={:.2}w max_lag={:.0}ms max_lead={} false_jumps={} final={}/{}",
            m.label,
            m.mean_abs_confirmed_err,
            m.mean_abs_display_err,
            m.max_lag_ms,
            m.max_lead,
            m.false_jumps,
            m.final_cursor,
            m.script_len
        );
    }
    // Product contract on the default (first) config.
    let m = &results[0];
    assert_eq!(m.false_jumps, 0, "no false jumps allowed");
    assert!(
        m.final_cursor >= m.script_len.saturating_sub(2),
        "cursor must converge to the script end, got {}/{}",
        m.final_cursor,
        m.script_len
    );
    assert!(m.max_lag_ms < 5000.0, "max lag {:.0} ms", m.max_lag_ms);
    assert!(
        m.mean_abs_confirmed_err < 5.0,
        "mean confirmed error {:.2} words",
        m.mean_abs_confirmed_err
    );
}
