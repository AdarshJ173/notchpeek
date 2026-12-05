//! Word normalization + phonetic keys + similarity scoring.
//!
//! M2 builds the full Double-Metaphone aligner on these primitives. What is
//! here is already real: case folding, punctuation stripping, Soundex keys,
//! bigram-Jaccard / Levenshtein similarity used for typo tolerance
//! ("notch peak" vs "NotchPeek", "rust" vs "rushed").

/// Lowercase, strip everything but alphanumerics (keeps inner apostrophes
/// out — "don't" becomes "dont", matching ASR text normalization).
pub fn normalize_word(word: &str) -> String {
    word.to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect()
}

/// Classic American Soundex, 4 chars (letter + 3 digits, zero-padded).
/// Empty input yields `"0000"`. Follows the refined rule: `h`/`w` are
/// transparent (they neither emit nor break runs of equal codes) while
/// vowels and `y` separate equal adjacent codes.
pub fn soundex(word: &str) -> String {
    let norm: String = normalize_word(word);
    let mut chars = norm.chars();
    let first = match chars.next() {
        Some(c) => c,
        None => return "0000".to_string(),
    };
    /// Map a letter to its Soundex digit; `None` = transparent (h, w).
    fn code(c: char) -> Option<char> {
        match c {
            'b' | 'f' | 'p' | 'v' => Some('1'),
            'c' | 'g' | 'j' | 'k' | 'q' | 's' | 'x' | 'z' => Some('2'),
            'd' | 't' => Some('3'),
            'l' => Some('4'),
            'm' | 'n' => Some('5'),
            'r' => Some('6'),
            'h' | 'w' => None,
            _ => Some('0'),
        }
    }
    let mut out = String::with_capacity(4);
    out.push(first.to_ascii_uppercase());
    // Separator sentinel: anything equal codes except through h/w.
    let mut prev: char = '0';
    if let Some(d) = code(first) {
        if d != '0' {
            prev = d;
        }
    }
    for c in chars {
        match code(c) {
            None => {} // h/w: transparent, `prev` unchanged.
            Some('0') => prev = '0',
            Some(d) => {
                if d != prev {
                    out.push(d);
                    if out.len() == 4 {
                        break;
                    }
                }
                prev = d;
            }
        }
    }
    while out.len() < 4 {
        out.push('0');
    }
    out
}

/// Raw Levenshtein edit distance over chars.
pub fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            cur[j + 1] = (prev[j] + cost).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

fn bigrams(s: &str) -> std::collections::HashSet<String> {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() < 2 {
        return [s.to_string()].into_iter().collect();
    }
    chars
        .windows(2)
        .map(|w| w.iter().collect::<String>())
        .collect()
}

/// Similarity in 0.0..=1.0: mean of bigram-Jaccard and normalized
/// Levenshtein similarity, computed on normalized words.
pub fn similarity(a: &str, b: &str) -> f32 {
    let (na, nb) = (normalize_word(a), normalize_word(b));
    if na == nb {
        return 1.0;
    }
    if na.is_empty() || nb.is_empty() {
        return 0.0;
    }
    let (sa, sb) = (bigrams(&na), bigrams(&nb));
    let inter = sa.intersection(&sb).count() as f32;
    let union = sa.union(&sb).count() as f32;
    let jaccard = if union == 0.0 { 0.0 } else { inter / union };
    let max_len = na.chars().count().max(nb.chars().count()) as f32;
    let lev = 1.0 - levenshtein(&na, &nb) as f32 / max_len;
    (jaccard + lev) * 0.5
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_folds_case_and_punctuation() {
        assert_eq!(normalize_word("NotchPeek!"), "notchpeek");
        assert_eq!(normalize_word("don't"), "dont");
        assert_eq!(normalize_word("  Rust-2026 "), "rust2026");
    }

    #[test]
    fn soundex_matches_classic_examples() {
        assert_eq!(soundex("Robert"), "R163");
        assert_eq!(soundex("Rupert"), "R163");
        assert_eq!(soundex("Ashcraft"), "A261");
        assert_eq!(soundex(""), "0000");
        // Typo tolerance: same key despite the space/double-e.
        assert_eq!(soundex("notch peak"), soundex("notchpeek"));
    }

    #[test]
    fn levenshtein_known_distances() {
        assert_eq!(levenshtein("kitten", "sitting"), 3);
        assert_eq!(levenshtein("", "abc"), 3);
        assert_eq!(levenshtein("rust", "rushed"), 3);
    }

    #[test]
    fn similar_words_score_high_different_words_low() {
        // "rust" vs "rushed": Jaccard 2/6=0.33, Levenshtein-sim 0.5 → 0.42.
        let s = similarity("rust", "rushed");
        assert!(s > 0.35 && s < 0.6, "unexpected score {s}");
        // "notch peak" vs "NotchPeek": 0.744 — above the 0.72 cursor gate.
        let s = similarity("notch peak", "NotchPeek");
        assert!(s > 0.7 && s < 0.85, "unexpected score {s}");
        assert_eq!(similarity("hello", "hello"), 1.0);
        assert!(similarity("hello", "xylophone") < 0.2);
        assert_eq!(similarity("", "hello"), 0.0);
    }
}
