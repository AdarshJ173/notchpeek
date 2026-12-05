//! ScrollDriver: turns VAD + transcript evidence into the notch's scroll
//! stream (`target_scroll_y` / word index).
//!
//! Three engines, matching [`core_state::config::ScrollEngine`]:
//! - [`VoiceLockedAsr`](core_state::config::ScrollEngine::VoiceLockedAsr):
//!   hybrid predictive lock: a live WPM estimate (from confirmed aligner
//!   advances per VAD-active second) advances a fractional display position
//!   between ASR hops, and every confirmation snaps/corrects it —
//!   lookahead-clamped so ASR can always catch up, frozen within one tick
//!   of VAD silence (see [`PaceEstimator`]).
//! - [`VoiceEnergyRms`](core_state::config::ScrollEngine::VoiceEnergyRms):
//!   calibrated-WPM advance while the VAD gate is open, frozen in silence.
//! - [`ManualWpm`](core_state::config::ScrollEngine::ManualWpm): fixed WPM
//!   regardless of voice activity.
//!
//! [`ScrollDriver::update`] returns `Some` only when something the notch
//! renders changed (word index or speaking flag), so the stream is quiet
//! when the speaker pauses.

use core_state::config::ScrollEngine;

use crate::align::{Aligner, AlignDecision, AlignKind, Script, WINDOW_AHEAD};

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

/// Live speaking-pace estimate from confirmed aligner advances per
/// VAD-active second. The hybrid ASR engine advances its fractional display
/// position at this pace between ASR hops; every confirmation re-anchors it.
///
/// The estimate is an EWMA (fast first observation, then slow tracking) over
/// per-advance rates, clamped to plausible speech. Only VAD-open time counts,
/// so pauses never dilute the pace. Snap-backs and external seeks reseed the
/// baseline without feeding the rate.
#[derive(Debug)]
struct PaceEstimator {
    wpm: f32,
    active_secs: f32,
    last_adv_active: f32,
    last_cursor: usize,
    observed: bool,
}

/// EWMA weight for the first confirmed advance (startup matters most).
const PACE_FIRST_ALPHA: f32 = 0.6;
/// EWMA weight once tracking.
const PACE_ALPHA: f32 = 0.3;
/// Advances spanning less VAD-active time are too noisy to learn from.
const PACE_MIN_DT_SECS: f32 = 0.25;
/// Plausible human speech pace; instant observations clamp into this.
const PACE_MIN_WPM: f32 = 40.0;
const PACE_MAX_WPM: f32 = 380.0;

/// VAD-open seconds without any cursor advance that declare an ad-lib
/// stall: the speaker is talking but nothing script-like is heard, so the
/// predictor holds instead of drifting ahead. Normal speech confirms every
/// hop or two; 1.5 s of unconfirmed speech is already unusual.
const STALL_FREEZE_SECS: f32 = 1.5;

impl PaceEstimator {
    fn new(initial_wpm: f32) -> Self {
        Self {
            wpm: initial_wpm.max(1.0),
            active_secs: 0.0,
            last_adv_active: 0.0,
            last_cursor: 0,
            observed: false,
        }
    }

    /// Fold one tick of VAD gate state into the active-time clock.
    fn tick(&mut self, dt_secs: f32, speaking: bool) {
        if speaking && dt_secs > 0.0 {
            self.active_secs += dt_secs;
        }
    }

    /// Fold one aligner decision into the pace estimate. `before`/`after`
    /// are the confirmed cursor around the feed.
    fn observe(&mut self, before: usize, after: usize, kind: AlignKind) {
        if matches!(kind, AlignKind::SnappedBack) || after < before {
            // Restart/seek: re-anchor the baseline, learn nothing.
            self.last_cursor = after;
            self.last_adv_active = self.active_secs;
            return;
        }
        if after > before {
            let words = (after - before) as f32;
            let dt = self.active_secs - self.last_adv_active;
            self.last_cursor = after;
            if dt >= PACE_MIN_DT_SECS {
                let inst = (words / dt * 60.0).clamp(PACE_MIN_WPM, PACE_MAX_WPM);
                let alpha = if self.observed { PACE_ALPHA } else { PACE_FIRST_ALPHA };
                self.wpm += alpha * (inst - self.wpm);
                self.last_adv_active = self.active_secs;
                self.observed = true;
            }
        }
    }

    /// Current pace estimate (words per minute of VAD-active speech).
    fn wpm(&self) -> f32 {
        self.wpm
    }
}

/// Engine combining VAD, aligner, and WPM fallback into scroll commands.
#[derive(Debug)]
pub struct ScrollDriver {
    aligner: Aligner,
    mode: ScrollEngine,
    wpm: f32,
    frac_pos: f32,
    estimator: PaceEstimator,
    /// VAD-open seconds accumulated without any cursor advance (ad-lib
    /// stall detector). At the threshold the predictor freezes until the
    /// next confirmation; silence resets it.
    still_secs: f32,
    last_emitted: Option<(usize, bool)>,
}

impl ScrollDriver {
    /// New driver at the start of `script`, scrolling at `wpm` in the
    /// fallback/manual engines (and as the initial pace for the hybrid
    /// ASR engine until the first confirmation).
    pub fn new(script: Script, mode: ScrollEngine, wpm: f32) -> Self {
        Self {
            aligner: Aligner::new(script),
            mode,
            wpm: wpm.max(1.0),
            frac_pos: 0.0,
            estimator: PaceEstimator::new(wpm),
            still_secs: 0.0,
            last_emitted: None,
        }
    }

    /// Switch engine mid-take. Entering a WPM engine seeds the fractional
    /// position from the ASR cursor so the text never jumps backwards;
    /// entering ASR mode re-anchors the prediction to the confirmed cursor.
    pub fn set_mode(&mut self, mode: ScrollEngine) {
        self.mode = mode;
        self.frac_pos = self.aligner.cursor() as f32;
    }

    /// Current engine.
    pub fn mode(&self) -> ScrollEngine {
        self.mode
    }

    /// Recalibrate WPM (words per minute, clamped to >= 1). Seeds both the
    /// fallback engines and the hybrid predictor's starting pace.
    pub fn set_wpm(&mut self, wpm: f32) {
        self.wpm = wpm.max(1.0);
    }

    /// Calibrated WPM.
    pub fn wpm(&self) -> f32 {
        self.wpm
    }

    /// Live measured pace (words per minute of VAD-active speech) from
    /// confirmed alignments. Starts at the calibrated WPM and tracks the
    /// speaker; unaffected by pauses.
    pub fn measured_wpm(&self) -> f32 {
        self.estimator.wpm()
    }

    /// Current word index: predicted position in ASR mode (confirmation
    /// cursor plus bounded predictive lead), WPM position otherwise.
    pub fn word_index(&self) -> usize {
        match self.mode {
            ScrollEngine::VoiceLockedAsr => (self.frac_pos as usize).min(self.aligner.script().len()),
            _ => self.frac_pos as usize,
        }
    }

    /// Confirmed cursor (last ASR-anchored position, no predictive lead).
    pub fn confirmed_cursor(&self) -> usize {
        self.aligner.cursor()
    }

    /// Direct access to the aligner (seek/reset by the orchestration layer).
    pub fn aligner_mut(&mut self) -> &mut Aligner {
        &mut self.aligner
    }

    /// Advance one tick. `dt_secs` is wall time, `voice_energy` the smoothed
    /// 0..1 envelope, `speaking` the VAD gate, `new_tokens` STABLE transcript
    /// tokens since the last call (see [`crate::asr::StableTokenFilter`];
    /// empty on pure time ticks). Returns `Some` when the word index or
    /// speaking flag changed.
    ///
    /// In ASR mode the display position predicts forward at the measured
    /// pace while VAD is open (clamped to the aligner's lookahead bound so
    /// the next confirmation can always land), and every feed re-anchors
    /// it: advances snap forward, snap-backs pull back, unconfirmed feeds
    /// cap the lead at one word past confirmed, and short evidence must be
    /// both exact and near (fuzzy or far singles roll back to a hold).
    /// Silence freezes prediction on the next tick; so does 1.5 s of
    /// speaking without any confirmation
    /// (ad-lib stall: the speaker is talking but nothing script-like is
    /// heard — counted on every speaking tick, with or without tokens).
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
                self.estimator.tick(dt, speaking);
                let stalled = self.still_secs >= STALL_FREEZE_SECS;
                if !speaking {
                    self.still_secs = 0.0;
                }
                if speaking && !stalled {
                    self.frac_pos += self.estimator.wpm() / 60.0 * dt;
                }
                let cursor_before_update = self.aligner.cursor();
                // Never predict past what the aligner window can still see:
                // the next confirmation must always be able to land.
                let bound = (cursor_before_update + WINDOW_AHEAD) as f32;
                if self.frac_pos > bound {
                    self.frac_pos = bound;
                }
                if !new_tokens.is_empty() {
                    let before = self.aligner.cursor();
                    let mut decision = self.aligner.feed(new_tokens);
                    // Rescue forward progress when a garbled prefix dilutes
                    // the batch below the gate: retry with leading tokens
                    // trimmed (each retry is microseconds). The full batch
                    // runs first so restarts still snap back; trims only
                    // ever advance past non-matching heads.
                    let mut trimmed = 0;
                    while decision.kind == AlignKind::Held
                        && trimmed + 1 < new_tokens.len()
                    {
                        trimmed += 1;
                        decision = self.aligner.feed(&new_tokens[trimmed..]);
                    }
                    // Short evidence must be exact: a 1-2 token fuzzy match
                    // (e.g. a trimmed single "will" hitting script "while")
                    // can otherwise jump the cursor on near-nothing. Roll
                    // those back to a hold; exact singles still confirm.
                    // (Deliberately no distance cap: on noisy speech the
                    // cursor legitimately lags and catches up in short
                    // exact hops; capping starves convergence. Far locks by
                    // repeated function words are rare, and the stable
                    // filter's agreement bar plus the 0.72 gate contain
                    // them — verified at zero on the 150-word corpus.)
                    if decision.kind == AlignKind::Advanced
                        && new_tokens.len() - trimmed < 3
                        && decision.confidence < 0.99
                    {
                        self.aligner.set_cursor(before);
                        decision = AlignDecision {
                            kind: AlignKind::Held,
                            cursor: before,
                            confidence: decision.confidence,
                        };
                    }
                    let after = decision.cursor;
                    self.estimator.observe(before, after, decision.kind);
                    match decision.kind {
                        AlignKind::Advanced => {
                            self.still_secs = 0.0;
                            self.frac_pos = self.frac_pos.max(after as f32);
                        }
                        AlignKind::SnappedBack => {
                            self.still_secs = 0.0;
                            self.frac_pos = after as f32;
                        }
                        AlignKind::Held => {
                            let cap = after as f32 + 1.0;
                            if self.frac_pos > cap {
                                self.frac_pos = cap;
                            }
                        }
                    }
                }
                // No confirmation this tick while the speaker talks: still
                // time accrues even with no tokens at all (empty hops during
                // ad-libs), freezing the predictor at the threshold.
                if speaking && self.aligner.cursor() == cursor_before_update {
                    self.still_secs += dt;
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
        let word_index = (self.frac_pos as usize).min(len);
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
    /// so mid-word ticks move smoothly (both the WPM engines and the hybrid
    /// ASR predictor drive `frac_pos` continuously).
    fn target_y(&self, word_index: usize) -> f32 {
        let words = self.aligner.script().words();
        if words.is_empty() {
            return 0.0;
        }
        let i0 = (word_index as f32).clamp(0.0, words.len() as f32 - 1.0);
        let i0u = i0 as usize;
        let frac = (self.frac_pos - i0).clamp(0.0, 1.0);
        let y0 = words[i0u].pixel_y;
        let y1 = words.get(i0u + 1).map(|w| w.pixel_y).unwrap_or(y0);
        y0 + (y1 - y0) * frac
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
    fn asr_mode_predicts_between_confirmations_and_corrects() {
        // 9 words: room for the predictor to run ahead of confirmations.
        let body = "alpha beta gamma\ndelta epsilon zeta\neta theta iota";
        let mut d = ScrollDriver::new(
            Script::from_text(body, 24.0),
            ScrollEngine::VoiceLockedAsr,
            145.0,
        );
        // No tokens yet: word 0, speaking false — the opening emission.
        let cmd = d.update(0.016, 0.0, false, &[]).expect("opening emission");
        assert_eq!((cmd.word_index, cmd.target_scroll_y), (0, 0.0));
        assert!(d.update(0.016, 0.0, false, &[]).is_none());
        // Speech confirms the first line (cursor 3, line 2 at y=24).
        let cmd = d
            .update(0.5, 0.9, true, &toks(&["alpha", "beta", "gamma"]))
            .expect("advance emits");
        assert_eq!(cmd.word_index, 3);
        assert_eq!(cmd.target_scroll_y, 24.0);
        assert!(cmd.speaking);
        assert_eq!(d.confirmed_cursor(), 3);
        // Between hops the display predicts forward at the measured pace —
        // confirmation stays behind at 3.
        let cmd = d.update(0.5, 0.9, true, &[]).expect("prediction emits");
        assert!(cmd.word_index > 3, "display must lead, got {}", cmd.word_index);
        assert!(cmd.word_index <= 3 + WINDOW_AHEAD);
        assert_eq!(d.confirmed_cursor(), 3);
        // A garbled feed never moves the confirmed cursor and caps the
        // display lead at one word past confirmed.
        let cmd = d
            .update(0.5, 0.2, true, &toks(&["zebra"]))
            .expect("correction emits");
        assert_eq!(d.confirmed_cursor(), 3);
        assert!(cmd.word_index <= 4, "lead must correct, got {}", cmd.word_index);
        // A second garbled feed freezes the display: no further drift.
        assert!(d.update(0.5, 0.2, true, &toks(&["zebra"])).is_none());
        // Silence freezes prediction within one tick (speaking flips once).
        let frozen = d.word_index();
        let cmd = d.update(0.5, 0.0, false, &[]).expect("speaking flip emits");
        assert_eq!(cmd.word_index, frozen);
        for _ in 0..5 {
            assert!(d.update(0.5, 0.0, false, &[]).is_none());
        }
        assert_eq!(d.word_index(), frozen);
        assert_eq!(d.confirmed_cursor(), 3);
    }

    #[test]
    fn asr_prediction_clamps_to_the_aligner_lookahead() {
        let mut words = String::new();
        for i in 0..30 {
            words.push_str(&format!("w{i} "));
        }
        let mut d = ScrollDriver::new(
            Script::from_text(&words, 24.0),
            ScrollEngine::VoiceLockedAsr,
            145.0,
        );
        d.update(0.016, 0.0, false, &[]);
        // A minute of speech with no confirmation: prediction must stop at
        // cursor + WINDOW_AHEAD so the next confirmation can always land.
        let cmd = d.update(60.0, 0.9, true, &[]).expect("emits");
        assert_eq!(cmd.word_index, WINDOW_AHEAD);
        assert_eq!(d.confirmed_cursor(), 0);
    }

    #[test]
    fn asr_snapback_pulls_the_prediction_back() {
        let mut d = ScrollDriver::new(
            Script::from_text("alpha beta gamma delta epsilon", 24.0),
            ScrollEngine::VoiceLockedAsr,
            145.0,
        );
        d.update(0.016, 0.0, false, &[]);
        d.update(0.5, 0.9, true, &toks(&["alpha", "beta", "gamma", "delta"]));
        assert_eq!(d.confirmed_cursor(), 4);
        // Predict ahead with pure time ticks, then restart the sentence:
        // the snap-back pulls the display back to the confirmed cursor.
        d.update(1.0, 0.9, true, &[]);
        assert!(d.word_index() > 4, "prediction must lead first");
        d.update(0.5, 0.9, true, &toks(&["alpha", "beta", "gamma"]));
        assert_eq!(d.confirmed_cursor(), 3);
        assert_eq!(d.word_index(), 3);
    }

    #[test]
    fn held_batch_retries_with_leading_trim() {
        // A garbled head dilutes the whole batch below the gate, but the
        // clean tail still carries the cursor forward after trims.
        let mut d = ScrollDriver::new(
            Script::from_text("alpha beta gamma\ndelta epsilon zeta", 24.0),
            ScrollEngine::VoiceLockedAsr,
            145.0,
        );
        d.update(0.016, 0.0, false, &[]);
        d.update(0.5, 0.9, true, &toks(&["alpha", "beta", "gamma"]));
        assert_eq!(d.confirmed_cursor(), 3);
        let cmd = d
            .update(0.5, 0.9, true, &toks(&["zzz", "qqq", "delta", "epsilon"]))
            .expect("trim rescue emits");
        assert_eq!(d.confirmed_cursor(), 5);
        assert_eq!(cmd.word_index, 5);
        // Pure garbage never moves the confirmed cursor; the display caps
        // at one past confirmed, then freezes.
        let cmd = d
            .update(0.5, 0.9, true, &toks(&["zzz", "qqq", "www"]))
            .expect("lead correction emits");
        assert_eq!(d.confirmed_cursor(), 5);
        assert!(cmd.word_index <= 6, "lead caps at +1, got {}", cmd.word_index);
        assert!(d
            .update(0.5, 0.9, true, &toks(&["zzz", "qqq", "www"]))
            .is_none());
        assert_eq!(d.confirmed_cursor(), 5);
    }

    #[test]
    fn ad_lib_stall_freezes_the_predictor() {
        let mut d = ScrollDriver::new(
            Script::from_text("alpha beta gamma\ndelta epsilon zeta\neta theta iota", 24.0),
            ScrollEngine::VoiceLockedAsr,
            145.0,
        );
        d.update(0.016, 0.0, false, &[]);
        d.update(0.5, 0.9, true, &toks(&["alpha", "beta", "gamma"]));
        assert_eq!(d.confirmed_cursor(), 3);
        // Unconfirmed speaking time accrues with or without tokens: after
        // 1.5 s the predictor freezes even mid-ad-lib.
        d.update(0.5, 0.9, true, &toks(&["zebra"]));
        d.update(0.5, 0.9, true, &[]);
        let drifting = d.word_index();
        assert!(drifting > 3, "predictor runs before the stall trips");
        d.update(0.5, 0.9, true, &toks(&["xylophone"]));
        let frozen = d.word_index();
        // Further ad-libs (fed or empty) hold the display still.
        d.update(0.5, 0.9, true, &toks(&["blorpt"]));
        d.update(0.5, 0.9, true, &[]);
        assert_eq!(d.word_index(), frozen, "ad-lib stall must freeze the display");
        assert_eq!(d.confirmed_cursor(), 3);
        // Real confirmation unfreezes and snaps forward.
        d.update(0.5, 0.9, true, &toks(&["delta", "epsilon"]));
        assert!(d.confirmed_cursor() > 3);
    }

    #[test]
    fn stable_garbled_partials_never_advance_the_cursor() {
        use crate::asr::StableTokenFilter;
        let mut f = StableTokenFilter::new();
        let mut d = ScrollDriver::new(
            Script::from_text("the quick brown fox jumped over", 24.0),
            ScrollEngine::VoiceLockedAsr,
            145.0,
        );
        d.update(0.016, 0.0, false, &[]);
        // Confirm "the quick" through agreeing partials.
        for p in [&["the"][..], &["the", "quick"], &["the", "quick", "brown"]] {
            let toks: Vec<String> = p.iter().map(|s| s.to_string()).collect();
            let stable = f.push(&toks, 0.8, false);
            d.update(0.2, 0.9, true, &stable);
        }
        assert_eq!(d.confirmed_cursor(), 2);
        // Garbled storm: low-confidence junk (dropped), a high-confidence
        // revision where only the genuinely repeated "brown" is stable
        // (it was spoken, so confirming it is correct), and a phrase-final
        // flush of non-script words (held by the aligner).
        let storms: &[(&[&str], f32, bool, usize)] = &[
            (&["zzz"], 0.1, false, 2),
            (&["the", "quack", "brown", "frobnicate"], 0.8, false, 3),
            (&["xyzzy", "plugh"], 0.85, true, 3),
        ];
        for (words, conf, is_final, expect) in storms {
            let toks: Vec<String> = words.iter().map(|s| s.to_string()).collect();
            let stable = f.push(&toks, *conf, *is_final);
            d.update(0.2, 0.9, true, &stable);
            assert_eq!(d.confirmed_cursor(), *expect, "garbage must hold: {words:?}");
        }
        // Display lead stays bounded through the storm.
        assert!(d.word_index() <= 4, "display lead caps at +1");
        // Recovery: agreeing partials advance the cursor again.
        for p in [
            &["the", "quick", "brown", "fox", "jumped"][..],
            &["quick", "brown", "fox", "jumped", "over"][..],
        ] {
            let toks: Vec<String> = p.iter().map(|s| s.to_string()).collect();
            let stable = f.push(&toks, 0.85, false);
            d.update(0.2, 0.9, true, &stable);
        }
        assert_eq!(d.confirmed_cursor(), 5);
    }

    #[test]
    fn short_fuzzy_evidence_cannot_advance() {
        // "will" fuzzy-matches script "while" at 0.85: past the aligner
        // gate, but a single token is never enough evidence alone.
        let mut d = ScrollDriver::new(
            Script::from_text("go while away", 24.0),
            ScrollEngine::VoiceLockedAsr,
            145.0,
        );
        d.update(0.016, 0.0, false, &[]);
        let before = d.confirmed_cursor();
        d.update(0.5, 0.9, true, &toks(&["will"]));
        assert_eq!(d.confirmed_cursor(), before, "fuzzy single must hold");
        // The exact word still confirms.
        d.update(0.5, 0.9, true, &toks(&["while"]));
        assert!(d.confirmed_cursor() > before);
    }

    #[test]
    fn final_flush_with_misheard_head_converges_the_tail() {
        use crate::asr::StableTokenFilter;
        // Tail of the script; cursor parked just before "voice".
        let mut d = ScrollDriver::new(
            Script::from_text("speak the final line with steady pace and clear voice good luck goodbye", 24.0),
            ScrollEngine::VoiceLockedAsr,
            145.0,
        );
        d.update(0.016, 0.0, false, &[]);
        d.aligner_mut().set_cursor(9);
        d.set_mode(ScrollEngine::VoiceLockedAsr);
        let mut f = StableTokenFilter::new();
        // Prime the agreement window the way prior hops would.
        for p in [&["with", "steady", "pace"][..], &["steady", "pace", "and"][..]] {
            let toks: Vec<String> = p.iter().map(|s| s.to_string()).collect();
            let stable = f.push(&toks, 0.7, false);
            d.update(0.5, 0.9, true, &stable);
        }
        assert_eq!(d.confirmed_cursor(), 9);
        // Endpoint partial: misheard head, true tail, phrase-final.
        let toks = toks(&["with", "stabby", "face", "and", "clear", "voice"]);
        let stable = f.push(&toks, 0.76, true);
        d.update(0.5, 0.9, true, &stable);
        assert_eq!(d.confirmed_cursor(), 10, "final flush must confirm voice, stable={stable:?}");
    }

    #[test]
    fn pace_estimator_learns_from_confirmed_advances() {
        let mut e = PaceEstimator::new(145.0);
        assert_eq!(e.wpm(), 145.0);
        // Silence never counts, and a hold teaches nothing.
        e.tick(2.0, false);
        e.observe(0, 0, AlignKind::Held);
        assert_eq!(e.wpm(), 145.0);
        // 3 words in 1.5 active seconds = 120 wpm, first alpha 0.6.
        e.tick(1.5, true);
        e.observe(0, 3, AlignKind::Advanced);
        assert!((e.wpm() - 130.0).abs() < 1e-3, "wpm={}", e.wpm());
        // A wild advance clamps into [40, 380]: 6 words / 0.5 s -> 380.
        e.tick(0.5, true);
        e.observe(3, 9, AlignKind::Advanced);
        assert!((e.wpm() - 205.0).abs() < 1e-3, "wpm={}", e.wpm());
        // Sub-quantum advances move the baseline but feed no rate.
        e.tick(0.1, true);
        e.observe(9, 10, AlignKind::Advanced);
        assert!((e.wpm() - 205.0).abs() < 1e-3, "wpm={}", e.wpm());
        // Snap-backs reseed the baseline without teaching.
        e.tick(1.0, true);
        e.observe(10, 4, AlignKind::SnappedBack);
        assert!((e.wpm() - 205.0).abs() < 1e-3, "wpm={}", e.wpm());
        // External seeks backwards reseed too.
        e.observe(4, 1, AlignKind::Held);
        e.tick(2.0, true);
        e.observe(1, 5, AlignKind::Advanced); // 4 words / 2 s = 120 wpm
        let expect = 205.0 + 0.3 * (120.0 - 205.0);
        assert!((e.wpm() - expect).abs() < 1e-3, "wpm={}", e.wpm());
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
        // Hybrid contract: the CONFIRMED cursor sits exactly at the end of
        // the spoken line; ad-libs never move it, and the display lead caps
        // at one word past confirmed, then freezes.
        assert_eq!(d.confirmed_cursor(), 14, "spoken line is 14 words");
        let adlibs = ["zebra", "xylophone", "quasar", "blorpt"]
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>();
        d.update(0.5, 0.4, true, &adlibs);
        assert_eq!(d.confirmed_cursor(), 14, "ad-libs must hold the cursor");
        assert!(
            d.word_index() <= 15,
            "display lead must cap at +1, got {}",
            d.word_index()
        );
        let shown = d.word_index();
        d.update(0.5, 0.4, true, &adlibs);
        assert_eq!(d.word_index(), shown, "garble must not drift the display");
        assert_eq!(d.confirmed_cursor(), 14);
        // Silence holds: no tokens, gate closed — position frozen.
        d.update(0.5, 0.0, false, &[]);
        let frozen = d.word_index();
        for _ in 0..5 {
            d.update(0.5, 0.0, false, &[]);
        }
        assert_eq!(d.word_index(), frozen, "silence must hold the display");
        assert_eq!(d.confirmed_cursor(), 14, "silence must hold the cursor");
        // The confirmed cursor sits at the start of line 2 (y = 24 px).
        let words = d.aligner_mut().script();
        assert_eq!(words.words()[14].pixel_y, 24.0);
    }
}
