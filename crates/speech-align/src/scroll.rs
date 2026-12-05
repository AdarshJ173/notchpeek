//! ScrollDriver: turns VAD + transcript evidence into the notch's scroll
//! stream (`target_scroll_y` / word index).
//!
//! Three engines, matching [`core_state::config::ScrollEngine`]:
//! - [`VoiceLockedAsr`](core_state::config::ScrollEngine::VoiceLockedAsr):
//!   VAD-gated Smith-Waterman word lock (see [`Aligner`]).
//! - [`VoiceEnergyRms`](core_state::config::ScrollEngine::VoiceEnergyRms):
//!   calibrated-WPM advance while the VAD gate is open, frozen in silence.
//! - [`ManualWpm`](core_state::config::ScrollEngine::ManualWpm): fixed WPM
//!   regardless of voice activity.
//!
//! [`ScrollDriver::update`] returns `Some` only when something the notch
//! renders changed (word index or speaking flag), so the stream is quiet
//! when the speaker pauses.

use core_state::config::ScrollEngine;

use crate::align::{Aligner, Script};

/// One scroll update for the notch renderer.
#[derive(Debug, Clone, PartialEq)]
pub struct ScrollCommand {
    /// Index of the current word (next expected in ASR mode).
    pub word_index: usize,
    /// Target scroll offset in pixels (script line anchor).
    pub target_scroll_y: f32,
    /// VAD gate state behind this command.
    pub speaking: bool,
    /// Smoothed voice energy 0.0..=1.0 (notch glow).
    pub voice_energy: f32,
}

/// Engine combining VAD, aligner, and WPM fallback into scroll commands.
#[derive(Debug)]
pub struct ScrollDriver {
    aligner: Aligner,
    mode: ScrollEngine,
    wpm: f32,
    frac_pos: f32,
    last_emitted: Option<(usize, bool)>,
}

impl ScrollDriver {
    /// New driver at the start of `script`, scrolling at `wpm` in the
    /// fallback/manual engines.
    pub fn new(script: Script, mode: ScrollEngine, wpm: f32) -> Self {
        Self {
            aligner: Aligner::new(script),
            mode,
            wpm: wpm.max(1.0),
            frac_pos: 0.0,
            last_emitted: None,
        }
    }

    /// Switch engine mid-take. Entering a WPM engine seeds the fractional
    /// position from the ASR cursor so the text never jumps backwards.
    pub fn set_mode(&mut self, mode: ScrollEngine) {
        self.mode = mode;
        if !matches!(mode, ScrollEngine::VoiceLockedAsr) {
            self.frac_pos = self.aligner.cursor() as f32;
        }
    }

    /// Current engine.
    pub fn mode(&self) -> ScrollEngine {
        self.mode
    }

    /// Recalibrate WPM (words per minute, clamped to >= 1).
    pub fn set_wpm(&mut self, wpm: f32) {
        self.wpm = wpm.max(1.0);
    }

    /// Calibrated WPM.
    pub fn wpm(&self) -> f32 {
        self.wpm
    }

    /// Current word index (ASR cursor or WPM position).
    pub fn word_index(&self) -> usize {
        match self.mode {
            ScrollEngine::VoiceLockedAsr => self.aligner.cursor(),
            _ => self.frac_pos as usize,
        }
    }

    /// Direct access to the aligner (seek/reset by the orchestration layer).
    pub fn aligner_mut(&mut self) -> &mut Aligner {
        &mut self.aligner
    }

    /// Advance one tick. `dt_secs` is wall time, `voice_energy` the smoothed
    /// 0..1 envelope, `speaking` the VAD gate, `new_tokens` freshly
    /// recognized transcript tokens (ASR mode only; ignored otherwise).
    /// Returns `Some` when the word index or speaking flag changed.
    pub fn update(
        &mut self,
        dt_secs: f32,
        voice_energy: f32,
        speaking: bool,
        new_tokens: &[String],
    ) -> Option<ScrollCommand> {
        let len = self.aligner.script().len();
        if len == 0 {
            return None;
        }
        let dt = dt_secs.max(0.0);
        match self.mode {
            ScrollEngine::VoiceLockedAsr => {
                if !new_tokens.is_empty() {
                    self.aligner.feed(new_tokens);
                }
            }
            ScrollEngine::VoiceEnergyRms => {
                if speaking {
                    self.frac_pos += self.wpm / 60.0 * dt;
                }
            }
            ScrollEngine::ManualWpm => {
                self.frac_pos += self.wpm / 60.0 * dt;
            }
        }
        let word_index = match self.mode {
            ScrollEngine::VoiceLockedAsr => self.aligner.cursor().min(len),
            _ => (self.frac_pos as usize).min(len),
        };
        let changed = self.last_emitted != Some((word_index, speaking));
        if !changed {
            return None;
        }
        self.last_emitted = Some((word_index, speaking));
        Some(ScrollCommand {
            word_index,
            target_scroll_y: self.target_y(word_index),
            speaking,
            voice_energy: voice_energy.clamp(0.0, 1.0),
        })
    }

    /// Pixel anchor for `word_index`: script line top, lerped fractionally
    /// in the WPM engines so mid-word ticks still move smoothly.
    fn target_y(&self, word_index: usize) -> f32 {
        let words = self.aligner.script().words();
        if words.is_empty() {
            return 0.0;
        }
        match self.mode {
            ScrollEngine::VoiceLockedAsr => {
                words.get(word_index).map(|w| w.pixel_y).unwrap_or_else(|| {
                    words.last().map(|w| w.pixel_y).unwrap_or(0.0)
                })
            }
            _ => {
                let i0 = (word_index as f32).clamp(0.0, words.len() as f32 - 1.0);
                let i0u = i0 as usize;
                let frac = (self.frac_pos - i0).clamp(0.0, 1.0);
                let y0 = words[i0u].pixel_y;
                let y1 = words.get(i0u + 1).map(|w| w.pixel_y).unwrap_or(y0);
                y0 + (y1 - y0) * frac
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn script() -> Script {
        Script::from_text("alpha beta\ngamma delta", 24.0)
    }

    fn toks(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn rms_mode_advances_at_calibrated_wpm_and_freezes_on_silence() {
        // 150 WPM = 2.5 words/s.
        let mut d = ScrollDriver::new(script(), ScrollEngine::VoiceEnergyRms, 150.0);
        let cmd = d.update(1.0, 0.8, true, &[]).expect("first tick emits");
        assert_eq!(cmd.word_index, 2);
        assert!(cmd.speaking);
        assert_eq!(cmd.voice_energy, 0.8);
        // Silence freezes the position; the speaking flip emits once more.
        let cmd = d.update(1.0, 0.0, false, &[]).expect("speaking flip emits");
        assert_eq!(cmd.word_index, 2);
        assert!(!cmd.speaking);
        // Steady silence is quiet on the stream.
        assert!(d.update(1.0, 0.0, false, &[]).is_none());
        assert!(d.update(1.0, 0.0, false, &[]).is_none());
    }

    #[test]
    fn rms_mode_interpolates_mid_word_scroll() {
        // 90 WPM = 1.5 words/s: after 1 s the fractional position is 1.5,
        // halfway between word 1 (y=0) and word 2 (y=24).
        let mut d = ScrollDriver::new(script(), ScrollEngine::VoiceEnergyRms, 90.0);
        let cmd = d.update(1.0, 0.5, true, &[]).expect("emits");
        assert_eq!(cmd.word_index, 1);
        assert!((cmd.target_scroll_y - 12.0).abs() < 1e-4, "y={}", cmd.target_scroll_y);
    }

    #[test]
    fn asr_mode_follows_the_aligner_cursor() {
        let mut d = ScrollDriver::new(script(), ScrollEngine::VoiceLockedAsr, 145.0);
        // No tokens yet: word 0, speaking false — the opening emission.
        let cmd = d.update(0.016, 0.0, false, &[]).expect("opening emission");
        assert_eq!((cmd.word_index, cmd.target_scroll_y), (0, 0.0));
        // Steady state is quiet.
        assert!(d.update(0.016, 0.0, false, &[]).is_none());
        // Speech advances the cursor onto line 2 (y=24).
        let cmd = d
            .update(0.5, 0.9, true, &toks(&["alpha", "beta", "gamma"]))
            .expect("advance emits");
        assert_eq!(cmd.word_index, 3);
        assert_eq!(cmd.target_scroll_y, 24.0);
        assert!(cmd.speaking);
        // Ad-libs hold: no emission without motion.
        assert!(d.update(0.5, 0.2, true, &toks(&["zebra"])).is_none());
    }

    #[test]
    fn manual_mode_ignores_silence() {
        let mut d = ScrollDriver::new(script(), ScrollEngine::ManualWpm, 120.0);
        // 120 WPM = 2 words/s, advancing even with the gate closed.
        let cmd = d.update(1.0, 0.0, false, &[]).expect("emits");
        assert_eq!(cmd.word_index, 2);
        assert!(!cmd.speaking);
    }

    #[test]
    fn empty_script_stays_quiet() {
        let mut d = ScrollDriver::new(
            Script::from_text("", 24.0),
            ScrollEngine::VoiceLockedAsr,
            145.0,
        );
        assert!(d.update(1.0, 0.9, true, &toks(&["hello"])).is_none());
    }

    #[test]
    fn mode_switch_seeds_wpm_position_from_cursor() {
        let mut d = ScrollDriver::new(script(), ScrollEngine::VoiceLockedAsr, 145.0);
        d.update(0.5, 0.9, true, &toks(&["alpha", "beta"]));
        assert_eq!(d.word_index(), 2);
        d.set_mode(ScrollEngine::VoiceEnergyRms);
        assert_eq!(d.word_index(), 2);
        assert_eq!(d.mode(), ScrollEngine::VoiceEnergyRms);
        d.set_wpm(60.0);
        assert_eq!(d.wpm(), 60.0);
        let cmd = d.update(1.0, 0.5, true, &[]).expect("emits");
        assert_eq!(cmd.word_index, 3);
    }

    #[test]
    fn energy_is_clamped_into_range() {
        let mut d = ScrollDriver::new(script(), ScrollEngine::ManualWpm, 60.0);
        let cmd = d.update(1.0, 99.0, true, &[]).expect("emits");
        assert_eq!(cmd.voice_energy, 1.0);
    }

    /// Full voice-locked path on the real models: transcribe the espeak-ng
    /// fixture with Moonshine tiny, stream the tokens through the driver in
    /// mic-sized chunks, and prove the cursor lands at the end of the spoken
    /// line, survives ad-libs, and holds through silence. Skips cleanly
    /// without `LENSPEAK_TEST_MODELS_DIR` (triple + fixture).
    #[test]
    fn real_asr_tokens_drive_the_cursor_and_hold_on_silence() {
        let dir: std::path::PathBuf = match std::env::var("LENSPEAK_TEST_MODELS_DIR") {
            Ok(d) => d.into(),
            Err(_) => {
                eprintln!("SKIP: set LENSPEAK_TEST_MODELS_DIR for the aligner e2e test");
                return;
            }
        };
        let Some(files) = crate::asr::find_moonshine_in(&dir) else {
            eprintln!("SKIP: no Moonshine triple in {}", dir.display());
            return;
        };
        let wav_path = dir.join("test_sentence_16k.wav");
        if !wav_path.is_file() {
            eprintln!("SKIP: no speech fixture at {}", wav_path.display());
            return;
        }
        let mut rec = crate::asr::MoonshineRecognizer::load(
            &files.encoder,
            &files.decoder,
            &files.tokenizer,
        )
        .expect("real triple must load");
        let mut reader = hound::WavReader::open(&wav_path).unwrap();
        let pcm: Vec<f32> = reader
            .samples::<i16>()
            .map(|s| s.unwrap() as f32 / 32768.0)
            .collect();
        let t = rec.transcribe(&pcm).expect("real transcribe must succeed");
        assert!(!t.text.is_empty(), "fixture must decode to words");
        eprintln!("e2e transcript: {:?}", t.text);
        let tokens: Vec<String> =
            t.text.split_whitespace().map(|s| s.to_string()).collect();

        let body = "the quick brown fox jumped over the lazy dog near the quiet river bank\nsecond line about the studio lights\nthird line about the camera rolling";
        // First line = 14 words; total = 14 + 6 + 6 = 26.
        let mut d = ScrollDriver::new(
            Script::from_text(body, 24.0),
            ScrollEngine::VoiceLockedAsr,
            145.0,
        );
        assert_eq!(d.word_index(), 0);
        let mut cursor = 0usize;
        for chunk in tokens.chunks(3) {
            if let Some(cmd) = d.update(0.5, 0.9, true, chunk) {
                cursor = cmd.word_index;
            }
            cursor = cursor.max(d.word_index());
        }
        eprintln!("e2e cursor after speech: {cursor}");
        assert!(
            cursor >= 13,
            "cursor must reach the end of the spoken line (14 words), got {cursor}"
        );
        // Ad-libs hold: nonsense tokens must not move the cursor.
        let held = d.word_index();
        let adlibs = ["zebra", "xylophone", "quasar", "blorpt"]
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>();
        d.update(0.5, 0.4, true, &adlibs);
        assert_eq!(d.word_index(), held, "ad-libs must hold the cursor");
        // Silence holds: no tokens, gate closed — position frozen.
        d.update(0.5, 0.0, false, &[]);
        for _ in 0..5 {
            d.update(0.5, 0.0, false, &[]);
        }
        assert_eq!(d.word_index(), held, "silence must hold the cursor");
        // The cursor sits at the start of line 2 (pixel anchor = 24 px).
        assert_eq!(held, 14, "spoken line is 14 words, cursor={held}");
        let words = d.aligner_mut().script();
        assert_eq!(words.words()[held].pixel_y, 24.0);
    }
}
