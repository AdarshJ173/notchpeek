//! Phonetic word aligner: maps streaming ASR tokens onto script words.
//!
//! The cursor only moves forward inside a tight window
//! (`[cursor-3, cursor+18]`) and only on strong local-alignment evidence
//! (confidence >= 0.72). Ad-libs hold the cursor; repeats/restarts snap it
//! back, but only on near-exact multi-token evidence so repeated words in
//! different paragraphs never cause false forward jumps.

use crate::phonetics::{double_metaphone, normalize_word, token_score_with_keys};

/// Words the cursor may look behind the current position.
pub const WINDOW_BACK: usize = 3;
/// Words the cursor may look ahead of the current position.
pub const WINDOW_AHEAD: usize = 18;
/// Minimum confidence to advance the cursor.
pub const ADVANCE_CONFIDENCE: f32 = 0.72;
/// Minimum confidence for a backward snap (restarts/repeats).
pub const SNAPBACK_CONFIDENCE: f32 = 0.90;
/// Hypothesis tokens considered per update (last N).
pub const MAX_HYPOTHESIS_TOKENS: usize = 5;

/// One script token with its display and phonetic identity.
#[derive(Debug, Clone)]
pub struct ScriptWord {
    /// Original surface form, as typed ("NotchPeek").
    pub original: String,
    /// Lowercased alphanumeric fold ("notchpeek").
    pub normalized: String,
    /// Double-Metaphone primary key ("NXPK").
    pub phonetic_key: String,
    /// Double-Metaphone secondary key.
    pub secondary_key: String,
    /// Double-Metaphone primary key of `prev_normalized + normalized`
    /// (empty for the first word). Lets the aligner's 1-hyp→2-ref compound
    /// transition reuse a load-time key instead of hashing per update.
    pub compound_key: String,
    /// Zero-based line number in the script body.
    pub line_index: usize,
    /// Y pixel of the line top (`line_index * line_height_px`).
    pub pixel_y: f32,
}

/// Tokenized script: words in reading order with line/pixel anchors.
#[derive(Debug, Clone)]
pub struct Script {
    words: Vec<ScriptWord>,
}

impl Script {
    /// Tokenize `body` (lines split on `\n`, words on whitespace).
    /// Punctuation-only tokens are dropped; every kept word records its
    /// line index and `line_index * line_height_px` pixel anchor.
    pub fn from_text(body: &str, line_height_px: f32) -> Self {
        let mut words: Vec<ScriptWord> = Vec::new();
        for (line_index, line) in body.lines().enumerate() {
            for original in line.split_whitespace() {
                let normalized = normalize_word(original);
                if normalized.is_empty() {
                    continue;
                }
                let (phonetic_key, secondary_key) = double_metaphone(&normalized);
                let compound_key = match words.last() {
                    Some(prev) => {
                        let prev_norm: &str = &prev.normalized;
                        let mut joined =
                            String::with_capacity(prev_norm.len() + normalized.len());
                        joined.push_str(prev_norm);
                        joined.push_str(&normalized);
                        double_metaphone(&joined).0
                    }
                    None => String::new(),
                };
                words.push(ScriptWord {
                    original: original.to_string(),
                    normalized,
                    phonetic_key,
                    secondary_key,
                    compound_key,
                    line_index,
                    pixel_y: line_index as f32 * line_height_px,
                });
            }
        }
        Self { words }
    }

    /// Words in reading order.
    pub fn words(&self) -> &[ScriptWord] {
        &self.words
    }

    /// Number of script words.
    pub fn len(&self) -> usize {
        self.words.len()
    }

    /// True when the script holds no words.
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }
}

/// What a single [`Aligner::feed`] decided.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlignKind {
    /// Cursor advanced to newly spoken words.
    Advanced,
    /// No usable evidence: cursor held (ad-lib, silence, weak match).
    Held,
    /// Speaker repeated/restarted: cursor snapped back.
    SnappedBack,
}

/// Result of feeding transcript tokens to the aligner.
#[derive(Debug, Clone, Copy)]
pub struct AlignDecision {
    /// What happened.
    pub kind: AlignKind,
    /// Cursor after this update (index of the next expected word).
    pub cursor: usize,
    /// Confidence of the winning local alignment, 0.0..=1.0.
    pub confidence: f32,
}

/// Streaming cursor over a [`Script`], driven by ASR tokens.
#[derive(Debug)]
pub struct Aligner {
    script: Script,
    cursor: usize,
}

impl Aligner {
    /// New aligner starting at the first word.
    pub fn new(script: Script) -> Self {
        Self { script, cursor: 0 }
    }

    /// Index of the next expected word.
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// The tokenized script.
    pub fn script(&self) -> &Script {
        &self.script
    }

    /// Move the cursor (clamped). Used for seeks/resets by the driver.
    pub fn set_cursor(&mut self, cursor: usize) {
        self.cursor = cursor.min(self.script.len());
    }

    /// Feed freshly recognized tokens (surface forms, any case/punctuation).
    /// Uses the last [`MAX_HYPOTHESIS_TOKENS`] non-empty normalized tokens
    /// (with immediate consecutive duplicates collapsed: ASR stutter
    /// "the the cat" aligns as "the cat"), runs Smith-Waterman local
    /// alignment against the cursor window, and advances / holds / snaps
    /// back per the confidence gates.
    pub fn feed(&mut self, transcript_tokens: &[String]) -> AlignDecision {
        let mut hyp: Vec<String> = Vec::new();
        for t in transcript_tokens {
            let n = normalize_word(t);
            if n.is_empty() {
                continue;
            }
            // Collapse stuttered repeats ("the the" -> "the"). Genuine
            // script doubles still align through gap transitions; the
            // collapse only removes zero-information duplicates.
            if hyp.last().is_some_and(|prev| *prev == n) {
                continue;
            }
            hyp.push(n);
        }
        let tail = if hyp.len() > MAX_HYPOTHESIS_TOKENS {
            &hyp[hyp.len() - MAX_HYPOTHESIS_TOKENS..]
        } else {
            &hyp[..]
        };
        if tail.is_empty() || self.script.is_empty() {
            return self.decision(AlignKind::Held, 0.0);
        }

        let len = self.script.len();
        let lo = self.cursor.saturating_sub(WINDOW_BACK);
        let hi = (self.cursor + WINDOW_AHEAD).min(len);
        let mut window_match: Option<WindowMatch> = None;
        if lo < hi {
            window_match = align_window(&self.script.words[lo..hi], tail);
        }
        if let Some(m) = window_match {
            let end = lo + m.ref_end;
            if m.confidence >= ADVANCE_CONFIDENCE && end > self.cursor {
                self.cursor = end.min(len);
                return self.decision(AlignKind::Advanced, m.confidence);
            }
        }

        // No forward evidence: check for a restart/repeat behind the cursor.
        // The prefix match must beat the window on its own terms (near-exact
        // multi-token evidence ending strictly before the cursor), so a lone
        // repeated word ("the") can never yank the cursor backwards while a
        // genuine paragraph restart snaps back precisely.
        if tail.len() >= 3 && self.cursor > 0 {
            let prefix = &self.script.words[..self.cursor.min(len)];
            if let Some(m) = align_window(prefix, tail) {
                let window_conf = window_match.map(|w| w.confidence).unwrap_or(0.0);
                if m.ref_end < self.cursor
                    && m.confidence >= SNAPBACK_CONFIDENCE
                    && m.matched >= 3
                    && m.confidence > window_conf
                {
                    self.cursor = m.ref_end;
                    return self.decision(AlignKind::SnappedBack, m.confidence);
                }
            }
        }

        self.decision(AlignKind::Held, 0.0)
    }

    fn decision(&self, kind: AlignKind, confidence: f32) -> AlignDecision {
        AlignDecision {
            kind,
            cursor: self.cursor,
            confidence,
        }
    }
}

/// Winning local alignment inside one reference window.
#[derive(Debug, Clone, Copy)]
struct WindowMatch {
    /// Exclusive end offset inside the window.
    ref_end: usize,
    /// Confidence 0.0..=1.0 (best score / hypothesis length).
    confidence: f32,
    /// Aligned token pairs (traceback count).
    matched: usize,
}

/// Substitution score mapping: token score 1.0 -> +1.0, the 0.72 gate maps
/// to +0.5625, 0.0 -> -0.5625. Single-typo tokens (~0.4) stay near zero so
/// exact neighbours can still carry a 3-5 token window over the gate.
fn sub_score(token_sim: f32) -> f32 {
    (token_sim - 0.36) / 0.64
}

/// Gap penalty for insertions/deletions (stutters, filler words).
const GAP: f32 = -0.75;
/// Extra penalty when one side consumes two tokens (compound split/merge).
const CONCAT_PENALTY: f32 = -0.05;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    Stop,
    Diag,
    Up,
    Left,
    DiagHyp2,
    DiagRef2,
}

/// Smith-Waterman local alignment of `hyp` (<= 5 tokens) against a reference
/// window. Supports 1:1 substitution plus 2:1 / 1:2 compound transitions so
/// ASR splits ("notch","peak") still match script compounds ("notchpeek")
/// and vice versa. Returns the best match with ties broken towards consuming
/// more hypothesis tokens at the earliest reference position — which is what
/// stops repeated words from jumping the cursor forward.
fn align_window(ref_words: &[ScriptWord], hyp: &[String]) -> Option<WindowMatch> {
    let (m, n) = (ref_words.len(), hyp.len());
    if m == 0 || n == 0 {
        return None;
    }
    let norm_ref: Vec<&str> = ref_words.iter().map(|w| w.normalized.as_str()).collect();
    // Phonetic keys are computed once per update, not once per cell:
    // ScriptWord carries its key; hypothesis keys (plus every adjacent
    // compound join) are derived here a single time.
    let hyp_keys: Vec<String> = hyp.iter().map(|h| double_metaphone(h).0).collect();
    let ref_keys: Vec<&str> = ref_words.iter().map(|w| w.phonetic_key.as_str()).collect();
    let mut joined_hyp = vec![String::new(); n];
    let mut joined_hyp_keys = vec![String::new(); n];
    for j in 1..n {
        joined_hyp[j] = format!("{}{}", hyp[j - 1], hyp[j]);
        joined_hyp_keys[j] = double_metaphone(&joined_hyp[j]).0;
    }
    // Compound surfaces for the spelling half (keys come from ScriptWord).
    let mut joined_ref_str = vec![String::new(); m];
    for i in 1..m {
        joined_ref_str[i] = format!("{}{}", norm_ref[i - 1], norm_ref[i]);
    }
    let score_1to1 = |i: usize, j: usize| -> f32 {
        sub_score(token_score_with_keys(
            norm_ref[i],
            &hyp[j],
            ref_keys[i],
            &hyp_keys[j],
        ))
    };
    // Substitution cache: sub[i][j] for ref i x hyp j.
    let mut sub = vec![vec![0.0f32; n]; m];
    for (i, row) in sub.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = score_1to1(i, j);
        }
    }
    // Concatenated compound scores (cached joins/keys from above).
    let concat_hyp = |i: usize, j: usize| -> f32 {
        // ref[i] vs hyp[j-1]+hyp[j].
        sub_score(token_score_with_keys(
            norm_ref[i],
            &joined_hyp[j],
            ref_keys[i],
            &joined_hyp_keys[j],
        )) + CONCAT_PENALTY
    };
    let concat_ref = |i: usize, j: usize| -> f32 {
        // ref[i-1]+ref[i] vs hyp[j]: spelling on the cached join, phonetics
        // on the load-time compound key carried by ScriptWord.
        sub_score(token_score_with_keys(
            &joined_ref_str[i],
            &hyp[j],
            &ref_words[i].compound_key,
            &hyp_keys[j],
        )) + CONCAT_PENALTY
    };

    let stride = n + 1;
    let mut h = vec![0.0f32; (m + 1) * stride];
    let mut step = vec![Step::Stop; (m + 1) * stride];
    // Best cell with tie-breaks: higher score, then more hyp consumed (j),
    // then earliest reference end (i).
    let mut best = (0.0f32, 0usize, 0usize); // (score, j, i)
    for i in 1..=m {
        for j in 1..=n {
            let idx = i * stride + j;
            let mut score = 0.0f32;
            let mut st = Step::Stop;
            // 1:1 substitution.
            let diag = h[(i - 1) * stride + j - 1] + sub[i - 1][j - 1];
            if diag > score {
                score = diag;
                st = Step::Diag;
            }
            // 2 hyp tokens -> 1 ref token ("notch","peak" vs "notchpeek").
            if j >= 2 {
                let c = h[(i - 1) * stride + j - 2] + concat_hyp(i - 1, j - 1);
                if c > score {
                    score = c;
                    st = Step::DiagHyp2;
                }
            }
            // 1 hyp token -> 2 ref tokens ("notchpeak" vs "notch","peak").
            if i >= 2 {
                let c = h[(i - 2) * stride + j - 1] + concat_ref(i - 1, j - 1);
                if c > score {
                    score = c;
                    st = Step::DiagRef2;
                }
            }
            // Gaps (stuttered repeats, filler words).
            let up = h[(i - 1) * stride + j] + GAP;
            if up > score {
                score = up;
                st = Step::Up;
            }
            let left = h[i * stride + j - 1] + GAP;
            if left > score {
                score = left;
                st = Step::Left;
            }
            h[idx] = score;
            step[idx] = st;
            // Tie-breaks: higher score, then more hypothesis consumed (j),
            // then the earliest reference end (i) — minimal forward jump.
            if score > 0.0
                && (score > best.0
                    || (score == best.0 && (j > best.1 || (j == best.1 && i < best.2))))
            {
                best = (score, j, i);
            }
        }
    }
    if best.0 <= 0.0 {
        return None;
    }
    // Trace back to count aligned pairs and find the reference span.
    let (mut i, mut j) = (best.2, best.1);
    let mut matched = 0usize;
    while i > 0 && j > 0 && step[i * stride + j] != Step::Stop {
        match step[i * stride + j] {
            Step::Diag => {
                matched += 1;
                i -= 1;
                j -= 1;
            }
            Step::DiagHyp2 => {
                matched += 1;
                i -= 1;
                j -= 2;
            }
            Step::DiagRef2 => {
                matched += 1;
                i -= 2;
                j -= 1;
            }
            Step::Up => {
                i -= 1;
            }
            Step::Left => {
                j -= 1;
            }
            Step::Stop => break,
        }
    }
    Some(WindowMatch {
        ref_end: best.2,
        confidence: (best.0 / n as f32).clamp(0.0, 1.0),
        matched,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    fn script_of(body: &str) -> Script {
        Script::from_text(body, 24.0)
    }

    #[test]
    fn tokenizer_tracks_lines_and_pixels() {
        let s = script_of("hello world\nsecond line here");
        assert_eq!(s.len(), 5);
        assert_eq!(s.words()[0].original, "hello");
        assert_eq!(s.words()[0].line_index, 0);
        assert_eq!(s.words()[0].pixel_y, 0.0);
        assert_eq!(s.words()[2].line_index, 1);
        assert_eq!(s.words()[2].pixel_y, 24.0);
        assert_eq!(s.words()[4].pixel_y, 24.0);
        assert_eq!(s.words()[0].normalized, "hello");
        assert!(!s.words()[0].phonetic_key.is_empty());
    }

    #[test]
    fn punctuation_only_tokens_are_dropped() {
        let s = script_of("hello — world ...");
        let norms: Vec<&str> = s.words().iter().map(|w| w.normalized.as_str()).collect();
        assert_eq!(norms, vec!["hello", "world"]);
    }

    #[test]
    fn exact_speech_advances_through_script() {
        let mut a = Aligner::new(script_of("the quick brown fox jumps"));
        let d = a.feed(&words(&["the", "quick"]));
        assert_eq!(d.kind, AlignKind::Advanced);
        assert_eq!(a.cursor(), 2);
        let d = a.feed(&words(&["brown", "fox", "jumps"]));
        assert_eq!(d.kind, AlignKind::Advanced);
        assert_eq!(a.cursor(), 5);
    }

    #[test]
    fn typo_notchpeek_matches_compound() {
        // ASR splits the compound ("notch peek"); the 2:1 transition still
        // aligns it onto the single script token "NotchPeek".
        let mut a = Aligner::new(script_of("welcome to NotchPeek today"));
        let d = a.feed(&words(&["welcome", "to", "notch", "peek"]));
        assert_eq!(d.kind, AlignKind::Advanced, "decision: {d:?}");
        assert_eq!(a.cursor(), 3);
    }

    #[test]
    fn single_token_compound_also_matches() {
        // And when ASR keeps the compound whole, the exact 1:1 path fires.
        let mut a = Aligner::new(script_of("welcome to NotchPeek today"));
        let d = a.feed(&words(&["welcome", "to", "notchpeek"]));
        assert_eq!(d.kind, AlignKind::Advanced, "decision: {d:?}");
        assert_eq!(a.cursor(), 3);
    }

    #[test]
    fn typo_rushed_absorbed_by_context() {
        // One typo'd token inside an exact 4-token window still advances.
        let mut a = Aligner::new(script_of("we ship rust code daily now"));
        let d = a.feed(&words(&["we", "ship", "rushed", "code", "daily"]));
        assert_eq!(d.kind, AlignKind::Advanced, "decision: {d:?}");
        assert!(a.cursor() >= 4, "cursor={}", a.cursor());
    }

    #[test]
    fn lone_typo_token_holds() {
        // A single weak token is not enough evidence to move.
        let mut a = Aligner::new(script_of("we ship rust code daily"));
        let d = a.feed(&words(&["rushed"]));
        assert_eq!(d.kind, AlignKind::Held);
        assert_eq!(a.cursor(), 0);
    }

    #[test]
    fn stutter_does_not_skip_words() {
        let mut a = Aligner::new(script_of("the cat sat down"));
        let d = a.feed(&words(&["the", "the", "cat"]));
        assert_eq!(d.kind, AlignKind::Advanced, "decision: {d:?}");
        // "the the cat" consumes the-the + cat: cursor lands on "sat".
        assert_eq!(a.cursor(), 2, "cursor={}", a.cursor());
        let d = a.feed(&words(&["sat", "down"]));
        assert_eq!(d.kind, AlignKind::Advanced);
        assert_eq!(a.cursor(), 4);
    }

    #[test]
    fn ad_lib_holds_position() {
        let mut a = Aligner::new(script_of("the quick brown fox"));
        a.feed(&words(&["the", "quick"]));
        assert_eq!(a.cursor(), 2);
        // Unrelated aside: nothing in the window matches.
        let d = a.feed(&words(&["zebra", "xylophone", "quantum"]));
        assert_eq!(d.kind, AlignKind::Held);
        assert_eq!(a.cursor(), 2);
        // Speech resumes where it left off.
        let d = a.feed(&words(&["brown", "fox"]));
        assert_eq!(d.kind, AlignKind::Advanced);
        assert_eq!(a.cursor(), 4);
    }

    #[test]
    fn repeated_words_do_not_jump_forward() {
        // "gamma" appears in two paragraphs; the earlier tie must win.
        let body = "alpha gamma beta\nsecond para gamma delta";
        let mut a = Aligner::new(script_of(body));
        // Speak the first "gamma" (index 1).
        let d = a.feed(&words(&["alpha", "gamma"]));
        assert_eq!(d.kind, AlignKind::Advanced);
        assert_eq!(a.cursor(), 2, "decision: {d:?}");
        // Say "gamma" again (a repeat, not the paragraph-2 one).
        let d = a.feed(&words(&["gamma"]));
        // Either holds (repeat of spoken word) or advances by exactly one
        // word — it must NEVER leap to the paragraph-2 "gamma" at index 5.
        assert!(
            a.cursor() <= 3,
            "false forward jump to paragraph 2: cursor={}",
            a.cursor()
        );
        let _ = d;
    }

    #[test]
    fn repeat_of_paragraph_snaps_back() {
        let body = "alpha beta gamma delta";
        let mut a = Aligner::new(script_of(body));
        let d = a.feed(&words(&["alpha", "beta", "gamma", "delta"]));
        assert_eq!(d.kind, AlignKind::Advanced);
        assert_eq!(a.cursor(), 4);
        // Speaker restarts the paragraph: the window only covers
        // "beta gamma delta" (weak 0.67 evidence), while the prefix holds a
        // near-exact 3-token run ending strictly before the cursor.
        let d = a.feed(&words(&["alpha", "beta", "gamma"]));
        assert_eq!(d.kind, AlignKind::SnappedBack, "decision: {d:?}");
        assert_eq!(a.cursor(), 3);
    }

    #[test]
    fn single_repeated_word_does_not_snap_back() {
        let body = "alpha beta gamma delta";
        let mut a = Aligner::new(script_of(body));
        a.feed(&words(&["alpha", "beta", "gamma", "delta"]));
        assert_eq!(a.cursor(), 4);
        // One word is not enough evidence for a backward jump.
        let d = a.feed(&words(&["alpha"]));
        assert_ne!(d.kind, AlignKind::SnappedBack);
        assert_eq!(a.cursor(), 4);
    }

    #[test]
    fn window_bounds_respected() {
        // A match more than WINDOW_AHEAD words out is invisible: hold.
        let mut body = String::from("start here now");
        for i in 0..30 {
            body.push_str(&format!(" filler{i}"));
        }
        body.push_str(" distant target words");
        let mut a = Aligner::new(script_of(&body));
        let d = a.feed(&words(&["distant", "target"]));
        assert_eq!(d.kind, AlignKind::Held, "decision: {d:?}");
        assert_eq!(a.cursor(), 0);
    }

    #[test]
    fn match_latency_is_sub_millisecond() {
        let mut body = String::new();
        for i in 0..200 {
            body.push_str(&format!("word{i} memorized line spoken "));
        }
        let mut a = Aligner::new(script_of(&body));
        a.feed(&words(&["word0", "memorized"]));
        // Median over repeated runs to smooth out scheduler noise.
        let mut samples = Vec::with_capacity(50);
        for _ in 0..50 {
            let t = std::time::Instant::now();
            let _ = a.feed(&words(&["line", "spoken", "word1"]));
            samples.push(t.elapsed());
            a.set_cursor(2);
        }
        samples.sort();
        let median = samples[samples.len() / 2];
        assert!(
            median.as_micros() < 1000,
            "match too slow: median={median:?}"
        );
    }

    #[test]
    fn empty_inputs_hold_safely() {
        let mut a = Aligner::new(Script::from_text("", 24.0));
        let d = a.feed(&words(&["hello"]));
        assert_eq!(d.kind, AlignKind::Held);
        let mut b = Aligner::new(script_of("hello world"));
        let d = b.feed(&[]);
        assert_eq!(d.kind, AlignKind::Held);
        assert_eq!(b.cursor(), 0);
    }

    #[test]
    fn cursor_clamps_at_script_end() {
        let mut a = Aligner::new(script_of("one two"));
        a.set_cursor(99);
        assert_eq!(a.cursor(), 2);
    }
}
