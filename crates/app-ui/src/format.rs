//! `Format for Teleprompter`: split run-on text into short breath lines
//! WITHOUT deleting a single word. Pure function, unit-tested: the output's
//! whitespace-separated word sequence is byte-identical to the input's.

/// Maximum words per breath line.
pub const WORDS_PER_LINE: usize = 8;

/// Reflow `body` into short breath lines.
///
/// Rules: paragraphs (blank-line separated) stay separated by a blank line;
/// inside a paragraph, sentence boundaries (`. ? !`) and `;` / `:` / `—`
/// prefer line breaks; every line holds at most [`WORDS_PER_LINE`] words;
/// no word is ever added, removed, or reordered.
pub fn format_for_teleprompter(body: &str) -> String {
    let mut out_paragraphs: Vec<String> = Vec::new();
    // Split on blank lines (paragraphs); single newlines are soft wraps the
    // user may already have — treat them as spaces.
    let mut current: Vec<String> = Vec::new();
    let mut paragraphs: Vec<Vec<String>> = Vec::new();
    for line in body.lines() {
        let words: Vec<String> = line.split_whitespace().map(str::to_string).collect();
        if words.is_empty() {
            if !current.is_empty() {
                paragraphs.push(std::mem::take(&mut current));
            }
        } else {
            current.extend(words);
        }
    }
    if !current.is_empty() {
        paragraphs.push(current);
    }
    for words in paragraphs {
        let mut line: Vec<String> = Vec::new();
        let mut lines: Vec<String> = Vec::new();
        let flush = |line: &mut Vec<String>, lines: &mut Vec<String>| {
            if !line.is_empty() {
                lines.push(std::mem::take(line).join(" "));
            }
        };
        for word in words {
            line.push(word.clone());
            let boundary = word.ends_with(['.', '?', '!'])
                || word.ends_with(';')
                || word.ends_with(':')
                || word.ends_with('—');
            if line.len() >= WORDS_PER_LINE || (boundary && line.len() >= 3) {
                flush(&mut line, &mut lines);
            }
        }
        flush(&mut line, &mut lines);
        out_paragraphs.push(lines.join("\n"));
    }
    out_paragraphs.join("\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(s: &str) -> Vec<&str> {
        s.split_whitespace().collect()
    }

    #[test]
    fn preserves_word_sequence_exactly() {
        let body = "Welcome to Lenspeak, the native Rust voice-locked notch teleprompter; \
            it scrolls exactly as fast as you speak, holding on ad-libs, snapping back on restarts. \
            Second paragraph here with repeated words: rust rushed rust notch peak NotchPeek!";
        let formatted = format_for_teleprompter(body);
        assert_eq!(words(&formatted), words(body));
    }

    #[test]
    fn lines_are_short_and_nonempty() {
        let body = "one two three four five six seven eight nine ten eleven twelve \
            thirteen fourteen fifteen sixteen";
        let formatted = format_for_teleprompter(body);
        for line in formatted.lines() {
            let n = line.split_whitespace().count();
            assert!((1..=WORDS_PER_LINE).contains(&n), "line too long: {line:?}");
        }
        assert_eq!(words(&formatted), words(body));
    }

    #[test]
    fn empty_and_whitespace_only() {
        assert_eq!(format_for_teleprompter(""), "");
        assert_eq!(format_for_teleprompter("   \n\n  \n"), "");
    }

    #[test]
    fn single_word_unchanged() {
        assert_eq!(format_for_teleprompter("hello"), "hello");
    }

    #[test]
    fn paragraph_breaks_survive() {
        let body = "first paragraph here\n\nsecond paragraph here";
        let formatted = format_for_teleprompter(body);
        assert!(formatted.contains("\n\n"), "paragraph break lost: {formatted:?}");
        assert_eq!(words(&formatted), words(body));
    }

    #[test]
    fn sentence_boundaries_prefer_breaks() {
        let body = "Short one. Short two. Short three. Short four. Short five.";
        let formatted = format_for_teleprompter(body);
        assert!(formatted.lines().count() >= 2, "{formatted:?}");
        assert_eq!(words(&formatted), words(body));
    }
}

/// Re-wrap `body` into rows that fit the notch pill (`width_px` wide at
/// `font_px`), so every row is ONE visual line: the notch never wraps a row
/// onto its neighbour, and the aligner's `line_index` matches the rows the
/// notch draws. Words are never dropped or reordered; blank lines are kept.
pub fn wrap_for_notch(body: &str, width_px: u32, font_px: f32) -> String {
    // ~0.55 em average advance for the sans UI face, minus 2×16 px padding.
    let usable = (width_px as f32 - 32.0).max(80.0);
    let max_chars = ((usable / (font_px.max(8.0) * 0.55)).floor() as usize).max(8);
    let mut out: Vec<String> = Vec::new();
    for line in body.lines() {
        let mut row = String::new();
        for word in line.split_whitespace() {
            if !row.is_empty() && row.chars().count() + 1 + word.chars().count() > max_chars {
                out.push(std::mem::take(&mut row));
            }
            if !row.is_empty() {
                row.push(' ');
            }
            row.push_str(word);
        }
        out.push(row);
    }
    out.join("\n")
}

#[cfg(test)]
mod wrap_tests {
    use super::wrap_for_notch;

    #[test]
    fn wrap_preserves_words_and_fits_width() {
        let body = "Welcome to the Lenspeak automation check that flows through the real take lane\n\nShort breath lines spoken by a synthetic voice";
        let w = wrap_for_notch(body, 380, 22.0);
        let words_in: Vec<&str> = body.split_whitespace().collect();
        let words_out: Vec<&str> = w.split_whitespace().collect();
        assert_eq!(words_in, words_out);
        let max = ((380.0 - 32.0) / (22.0 * 0.55)) as usize;
        assert!(w.lines().all(|l| l.chars().count() <= max), "{w}");
        assert!(w.lines().count() > body.lines().count());
    }
}
