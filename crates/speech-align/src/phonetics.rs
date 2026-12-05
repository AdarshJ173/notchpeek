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

fn bigrams(s: &str) -> Vec<(char, char)> {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() < 2 {
        // Single-char words get a sentinel pair that never collides with a
        // real bigram; equality itself is handled before scoring.
        return chars.into_iter().map(|c| (c, '\0')).collect();
    }
    chars.windows(2).map(|w| (w[0], w[1])).collect()
}

fn sorted_unique(mut v: Vec<(char, char)>) -> Vec<(char, char)> {
    v.sort();
    v.dedup();
    v
}

/// Similarity in 0.0..=1.0: mean of bigram-Jaccard and normalized
/// Levenshtein similarity, computed on normalized words.
pub fn similarity(a: &str, b: &str) -> f32 {
    let (na, nb) = (normalize_word(a), normalize_word(b));
    similarity_raw(&na, &nb)
}

fn bigrams_jaccard(na: &str, nb: &str) -> f32 {
    let (a, b) = (sorted_unique(bigrams(na)), sorted_unique(bigrams(nb)));
    let (mut i, mut j, mut inter) = (0usize, 0usize, 0usize);
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            inter += 1;
            i += 1;
            j += 1;
        } else if a[i] < b[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    let union = a.len() + b.len() - inter;
    let jaccard = if union == 0 { 0.0 } else { inter as f32 / union as f32 };
    let max_len = na.chars().count().max(nb.chars().count()) as f32;
    let lev = 1.0 - levenshtein(na, nb) as f32 / max_len;
    (jaccard + lev) * 0.5
}

/// Pure-Rust Double Metaphone (Philips): returns `(primary, secondary)`
/// phonetic codes for an English word. Input is normalized first, so case,
/// punctuation, and spacing do not matter (`"notch peak"` and `"NotchPeek"`
/// share the code `"NXPK"`).
///
/// Classic reference pairs hold: Smith → SM0/XMT, Schmidt → XMT/SMT,
/// Ashcraft → AXKRFT/AXKRFT, Catherine/Katherine → K0RN/KTRN.
pub fn double_metaphone(word: &str) -> (String, String) {
    let upper: String = normalize_word(word).to_uppercase();
    let w: Vec<char> = upper.chars().collect();
    let len = w.len();
    if len == 0 {
        return (String::new(), String::new());
    }
    let mut primary = String::new();
    let mut secondary = String::new();
    let mut pos: isize = 0;
    let last = len as isize - 1;

    // Silent starts: GN, KN, PN, WR, PS.
    if starts_at(&w, 0, &["GN", "KN", "PN", "WR", "PS"]) {
        pos += 1;
    }
    // Initial X is pronounced Z ("Xavier").
    if get_at(&w, pos) == 'X' {
        push_both(&mut primary, &mut secondary, 'S');
        pos += 1;
    }

    while pos <= last {
        let c = get_at(&w, pos);
        match c {
            'A' | 'E' | 'I' | 'O' | 'U' | 'Y' => {
                if pos == 0 {
                    push_both(&mut primary, &mut secondary, 'A');
                }
                pos += 1;
            }
            'B' => {
                push_both(&mut primary, &mut secondary, 'P');
                pos += if get_at(&w, pos + 1) == 'B' { 2 } else { 1 };
            }
            'C' => {
                if pos > 1
                    && !is_vowel(get_at(&w, pos - 2))
                    && starts_at(&w, pos - 1, &["ACH"])
                    && get_at(&w, pos + 1) != 'I'
                    && (get_at(&w, pos + 2) != 'E'
                        || starts_at(&w, pos - 2, &["BACHER", "MACHER"]))
                {
                    // Germanic "-ach-" (not part of "-ia-"/"-e-").
                    push_both(&mut primary, &mut secondary, 'K');
                    pos += 2;
                } else if pos == 0 && starts_at(&w, pos, &["CAESAR"]) {
                    push_both(&mut primary, &mut secondary, 'S');
                    pos += 2;
                } else if starts_at(&w, pos, &["CHIA"]) {
                    push_both(&mut primary, &mut secondary, 'K');
                    pos += 2;
                } else if starts_at(&w, pos, &["CH"]) {
                    if pos == 0
                        && (starts_at(&w, pos + 1, &["HARAC", "HARIS"])
                            || (starts_at(&w, pos + 1, &["HOR", "HYM", "HIA", "HEM"])
                                && !starts_at(&w, 0, &["CHORE"])))
                    {
                        // Greek roots: "character", "chorus".
                        push_both(&mut primary, &mut secondary, 'K');
                        pos += 2;
                    } else if starts_at(&w, 0, &["VAN ", "VON "])
                        || starts_at(&w, 0, &["SCH"])
                        || starts_at(&w, pos - 2, &["ORCHES", "ARCHIT", "ORCHID"])
                        || starts_at(&w, pos + 2, &["T", "S"])
                        || ((starts_at(&w, pos - 1, &["A", "O", "U", "E"]) || pos == 0)
                            && starts_at(
                                &w,
                                pos + 2,
                                &["L", "R", "N", "M", "B", "H", "F", "V", "W", " "],
                            ))
                    {
                        // Germanic / Dutch "-sch-", "-chor-".
                        push_both(&mut primary, &mut secondary, 'K');
                        pos += 2;
                    } else if pos > 0 {
                        if starts_at(&w, 0, &["MC"]) {
                            push_both(&mut primary, &mut secondary, 'K');
                        } else {
                            primary.push('X');
                            secondary.push('K');
                        }
                        pos += 2;
                    } else {
                        primary.push('X');
                        secondary.push('X');
                        pos += 2;
                    }
                } else if starts_at(&w, pos, &["CZ"]) && !starts_at(&w, pos - 2, &["WICZ"]) {
                    primary.push('S');
                    secondary.push('X');
                    pos += 2;
                } else if starts_at(&w, pos + 1, &["CIA"]) {
                    primary.push('X');
                    secondary.push('X');
                    pos += 3;
                } else if starts_at(&w, pos, &["CC"]) && !(pos == 1 && w[0] == 'M') {
                    if starts_at(&w, pos + 2, &["I", "E", "H"])
                        && !starts_at(&w, pos + 2, &["HU"])
                    {
                        if (pos == 1 && w[0] == 'A')
                            || starts_at(&w, pos - 1, &["UCCEE", "UCCES"])
                        {
                            primary.push_str("KS");
                            secondary.push_str("KS");
                        } else {
                            primary.push('X');
                            secondary.push('X');
                        }
                        pos += 3;
                    } else {
                        push_both(&mut primary, &mut secondary, 'K');
                        pos += 2;
                    }
                } else if starts_at(&w, pos, &["CK", "CG", "CQ"]) {
                    push_both(&mut primary, &mut secondary, 'K');
                    pos += 2;
                } else if starts_at(&w, pos, &["CI", "CE", "CY"]) {
                    if starts_at(&w, pos, &["CIO", "CIE", "CIA"]) {
                        primary.push('S');
                        secondary.push('X');
                    } else {
                        push_both(&mut primary, &mut secondary, 'S');
                    }
                    pos += 2;
                } else {
                    push_both(&mut primary, &mut secondary, 'K');
                    if starts_at(&w, pos + 1, &[" C", " Q", " G"]) {
                        pos += 3;
                    } else if get_at(&w, pos + 1) == 'C'
                        || get_at(&w, pos + 1) == 'K'
                        || get_at(&w, pos + 1) == 'Q'
                    {
                        if !starts_at(&w, pos + 1, &["CE", "CI"]) {
                            pos += 2;
                        } else {
                            pos += 1;
                        }
                    } else {
                        pos += 1;
                    }
                }
            }
            'D' => {
                if starts_at(&w, pos, &["DG"]) {
                    if starts_at(&w, pos + 2, &["I", "E", "Y"]) {
                        push_both(&mut primary, &mut secondary, 'J');
                        pos += 3;
                    } else {
                        primary.push_str("TK");
                        secondary.push_str("TK");
                        pos += 2;
                    }
                } else if starts_at(&w, pos, &["DT", "DD"]) {
                    push_both(&mut primary, &mut secondary, 'T');
                    pos += 2;
                } else {
                    push_both(&mut primary, &mut secondary, 'T');
                    pos += 1;
                }
            }
            'F' => {
                push_both(&mut primary, &mut secondary, 'F');
                pos += if get_at(&w, pos + 1) == 'F' { 2 } else { 1 };
            }
            'G' => {
                if get_at(&w, pos + 1) == 'H' {
                    if pos > 0 && !is_vowel(get_at(&w, pos - 1)) {
                        // Silent: "dough"-style after consonant.
                        pos += 1;
                    } else if pos == 0 {
                        if get_at(&w, pos + 2) == 'I' {
                            push_both(&mut primary, &mut secondary, 'J');
                        } else {
                            push_both(&mut primary, &mut secondary, 'K');
                        }
                        pos += 2;
                    } else if (pos > 1
                        && matches!(get_at(&w, pos - 2), 'B' | 'H' | 'D'))
                        || (pos > 2 && matches!(get_at(&w, pos - 3), 'B' | 'H' | 'D'))
                        || (pos > 3 && matches!(get_at(&w, pos - 4), 'B' | 'H'))
                    {
                        pos += 2;
                    } else {
                        if pos > 2
                            && get_at(&w, pos - 1) == 'U'
                            && matches!(
                                get_at(&w, pos - 3),
                                'C' | 'G' | 'L' | 'R' | 'T'
                            )
                        {
                            push_both(&mut primary, &mut secondary, 'F');
                        } else if pos > 0 && get_at(&w, pos - 1) != 'I' {
                            push_both(&mut primary, &mut secondary, 'K');
                        }
                        pos += 2;
                    }
                } else if get_at(&w, pos + 1) == 'N' {
                    if pos == 1 && is_vowel(w[0]) && !slavo_germanic(&w) {
                        primary.push_str("KN");
                        secondary.push('N');
                    } else if !starts_at(&w, pos + 2, &["EY"])
                        && get_at(&w, pos + 1) != 'Y'
                        && !slavo_germanic(&w)
                    {
                        primary.push('N');
                        secondary.push_str("KN");
                    } else {
                        primary.push_str("KN");
                        secondary.push_str("KN");
                    }
                    pos += 2;
                } else if starts_at(&w, pos + 1, &["LI"]) && !slavo_germanic(&w) {
                    primary.push_str("KL");
                    secondary.push('L');
                    pos += 2;
                } else if pos == 0
                    && (get_at(&w, pos + 1) == 'Y'
                        || starts_at(
                            &w,
                            pos + 1,
                            &[
                                "ES", "EP", "EB", "EL", "EY", "IB", "IL", "IN", "IE",
                                "EI", "ER",
                            ],
                        ))
                {
                    primary.push('K');
                    secondary.push('J');
                    pos += 2;
                } else if (starts_at(&w, pos + 1, &["ER"]) || get_at(&w, pos + 1) == 'Y')
                    && !starts_at(&w, 0, &["DANGER", "RANGER", "MANGER"])
                    && !starts_at(&w, pos - 1, &["E", "I"])
                    && !starts_at(&w, pos - 1, &["RGY", "OGY"])
                {
                    primary.push('K');
                    secondary.push('J');
                    pos += 2;
                } else if starts_at(&w, pos + 1, &["E", "I", "Y"])
                    || starts_at(&w, pos - 1, &["AGGI", "OGGI"])
                {
                    if starts_at(&w, 0, &["VAN ", "VON "])
                        || starts_at(&w, 0, &["SCH"])
                        || starts_at(&w, pos + 1, &["ET"])
                    {
                        push_both(&mut primary, &mut secondary, 'K');
                    } else if starts_at(&w, pos + 1, &["IER "]) {
                        push_both(&mut primary, &mut secondary, 'J');
                    } else {
                        primary.push('J');
                        secondary.push('K');
                    }
                    pos += 2;
                } else {
                    if get_at(&w, pos + 1) == 'G' {
                        pos += 2;
                    } else {
                        pos += 1;
                    }
                    push_both(&mut primary, &mut secondary, 'K');
                }
            }
            'H' => {
                // Only kept first-and-before-vowel or between two vowels.
                if (pos == 0 || is_vowel(get_at(&w, pos - 1)))
                    && is_vowel(get_at(&w, pos + 1))
                {
                    push_both(&mut primary, &mut secondary, 'H');
                    pos += 2;
                } else {
                    pos += 1;
                }
            }
            'J' => {
                if starts_at(&w, pos, &["JOSE"]) || starts_at(&w, 0, &["SAN "]) {
                    if (pos == 0 && get_at(&w, pos + 4) == ' ')
                        || starts_at(&w, 0, &["SAN "])
                    {
                        push_both(&mut primary, &mut secondary, 'H');
                    } else {
                        primary.push('J');
                        secondary.push('H');
                    }
                    pos += 1;
                } else {
                    if pos == 0 && !starts_at(&w, pos, &["JOSE"]) {
                        primary.push('J');
                        secondary.push('A');
                    } else if is_vowel(get_at(&w, pos - 1))
                        && !slavo_germanic(&w)
                        && (get_at(&w, pos + 1) == 'A' || get_at(&w, pos + 1) == 'O')
                    {
                        primary.push('J');
                        secondary.push('H');
                    } else if pos == last {
                        push_both(&mut primary, &mut secondary, 'J');
                    } else if !matches!(get_at(&w, pos + 1), 'L' | 'T' | 'K' | 'S' | 'N' | 'M' | 'B' | 'Z')
                        && !matches!(get_at(&w, pos - 1), 'S' | 'K' | 'L')
                    {
                        push_both(&mut primary, &mut secondary, 'J');
                    }
                    if get_at(&w, pos + 1) == 'J' {
                        pos += 2;
                    } else {
                        pos += 1;
                    }
                }
            }
            'K' => {
                if get_at(&w, pos - 1) != 'C' {
                    push_both(&mut primary, &mut secondary, 'K');
                }
                pos += if get_at(&w, pos + 1) == 'K' { 2 } else { 1 };
            }
            'L' => {
                push_both(&mut primary, &mut secondary, 'L');
                if get_at(&w, pos + 1) == 'L' {
                    if pos == len as isize - 3
                        && starts_at(&w, pos - 1, &["ILLO", "ILLA", "ALLE"])
                    {
                        primary.push(' ');
                        secondary.push(' ');
                    } else if (starts_at(&w, last - 1, &["AS", "OS"])
                        || matches!(get_at(&w, last), 'A' | 'O'))
                        && starts_at(&w, pos - 1, &["ALLE"])
                    {
                        // Keep the already-pushed L; no-op marker branch.
                    }
                    pos += 2;
                } else {
                    pos += 1;
                }
            }
            'M' => {
                if (starts_at(&w, pos - 1, &["UMB"])
                    && (pos + 1 == last || starts_at(&w, pos + 2, &["ER"])))
                    || get_at(&w, pos + 1) == 'M'
                {
                    pos += 2;
                } else {
                    pos += 1;
                }
                push_both(&mut primary, &mut secondary, 'M');
            }
            'N' => {
                push_both(&mut primary, &mut secondary, 'N');
                pos += if get_at(&w, pos + 1) == 'N' { 2 } else { 1 };
            }
            'Ñ' => {
                push_both(&mut primary, &mut secondary, 'N');
                pos += 1;
            }
            'P' => {
                if get_at(&w, pos + 1) == 'H' {
                    push_both(&mut primary, &mut secondary, 'F');
                    pos += 2;
                } else {
                    pos += if get_at(&w, pos + 1) == 'P' { 2 } else { 1 };
                    push_both(&mut primary, &mut secondary, 'P');
                }
            }
            'Q' => {
                push_both(&mut primary, &mut secondary, 'K');
                pos += if get_at(&w, pos + 1) == 'Q' { 2 } else { 1 };
            }
            'R' => {
                if pos == last
                    && !slavo_germanic(&w)
                    && starts_at(&w, pos - 2, &["IE"])
                    && !starts_at(&w, pos - 4, &["ME", "MA"])
                {
                    secondary.push('R');
                } else {
                    push_both(&mut primary, &mut secondary, 'R');
                }
                pos += if get_at(&w, pos + 1) == 'R' { 2 } else { 1 };
            }
            'S' => {
                if starts_at(&w, pos - 1, &["ISL", "YSL"]) {
                    pos += 1;
                } else if pos == 0 && starts_at(&w, pos, &["SUGAR"]) {
                    primary.push('X');
                    secondary.push('S');
                    pos += 1;
                } else if starts_at(&w, pos, &["SH"]) {
                    if starts_at(&w, pos + 1, &["HEIM", "HOEK", "HOLM", "HOLZ"]) {
                        push_both(&mut primary, &mut secondary, 'S');
                    } else {
                        push_both(&mut primary, &mut secondary, 'X');
                    }
                    pos += 2;
                } else if starts_at(&w, pos, &["SIO", "SIA"]) || starts_at(&w, pos, &["SIAN"]) {
                    if !slavo_germanic(&w) {
                        primary.push('S');
                        secondary.push('X');
                    } else {
                        push_both(&mut primary, &mut secondary, 'S');
                    }
                    pos += 3;
                } else if (pos == 0
                    && matches!(get_at(&w, pos + 1), 'M' | 'N' | 'L' | 'W'))
                    || get_at(&w, pos + 1) == 'Z'
                {
                    primary.push('S');
                    secondary.push('X');
                    // Advance ONE so the M/N/L/W (or Z) is still processed
                    // itself: "Smith" -> SM0/XMT, "Szabo" -> SSP/XSP.
                    pos += 1;
                } else if starts_at(&w, pos, &["SC"]) {
                    if get_at(&w, pos + 2) == 'H' {
                        if starts_at(&w, pos + 3, &["OO", "ER", "EN", "UY", "ED", "EM"]) {
                            if starts_at(&w, pos + 3, &["ER", "EN"]) {
                                primary.push('X');
                                secondary.push_str("SK");
                            } else {
                                primary.push_str("SK");
                                secondary.push_str("SK");
                            }
                            pos += 3;
                        } else {
                            if pos == 0
                                && !is_vowel(get_at(&w, 3))
                                && get_at(&w, 3) != 'W'
                            {
                                primary.push('X');
                                secondary.push('S');
                            } else {
                                primary.push('X');
                                secondary.push('X');
                            }
                            pos += 3;
                        }
                    } else if starts_at(&w, pos + 2, &["I", "E", "Y"]) {
                        primary.push('S');
                        secondary.push('S');
                        pos += 3;
                    } else {
                        primary.push_str("SK");
                        secondary.push_str("SK");
                        pos += 3;
                    }
                } else {
                    if pos == last
                        && starts_at(&w, pos - 2, &["AI", "OI"])
                    {
                        secondary.push('S');
                    } else {
                        push_both(&mut primary, &mut secondary, 'S');
                    }
                    if get_at(&w, pos + 1) == 'S' || get_at(&w, pos + 1) == 'Z' {
                        pos += 2;
                    } else {
                        pos += 1;
                    }
                }
            }
            'T' => {
                if starts_at(&w, pos, &["TION"]) {
                    push_both(&mut primary, &mut secondary, 'X');
                    pos += 3;
                } else if starts_at(&w, pos, &["TIA", "TCH"]) {
                    push_both(&mut primary, &mut secondary, 'X');
                    pos += 3;
                } else if starts_at(&w, pos, &["TH"]) || starts_at(&w, pos, &["TTH"]) {
                    if starts_at(&w, pos + 2, &["OM"])
                        || starts_at(&w, 0, &["VAN ", "VON "])
                        || starts_at(&w, 0, &["SCH"])
                    {
                        push_both(&mut primary, &mut secondary, 'T');
                    } else {
                        primary.push('0');
                        secondary.push('T');
                    }
                    pos += 2;
                } else {
                    if starts_at(&w, pos + 1, &["TIA", "TIO"]) {
                        push_both(&mut primary, &mut secondary, 'X');
                    } else {
                        push_both(&mut primary, &mut secondary, 'T');
                    }
                    if starts_at(&w, pos + 1, &["D", "T"]) {
                        pos += 2;
                    } else {
                        pos += 1;
                    }
                }
            }
            'V' => {
                push_both(&mut primary, &mut secondary, 'F');
                pos += if get_at(&w, pos + 1) == 'V' { 2 } else { 1 };
            }
            'W' => {
                if starts_at(&w, pos, &["WR"]) {
                    push_both(&mut primary, &mut secondary, 'R');
                    pos += 2;
                } else {
                    if pos == 0
                        && (is_vowel(get_at(&w, pos + 1))
                            || starts_at(&w, pos, &["WH"]))
                    {
                        if is_vowel(get_at(&w, pos + 1)) {
                            primary.push('A');
                            secondary.push('F');
                        } else {
                            push_both(&mut primary, &mut secondary, 'A');
                        }
                    }
                    if (pos == last && is_vowel(get_at(&w, pos - 1)))
                        || starts_at(&w, pos - 1, &["EWSKI", "EWSKY", "OWSKI", "OWSKY"])
                        || starts_at(&w, 0, &["SCH"])
                    {
                        secondary.push('F');
                        pos += 1;
                    } else if starts_at(&w, pos, &["WICZ", "WITZ"]) {
                        primary.push_str("TS");
                        secondary.push_str("FX");
                        pos += 4;
                    } else {
                        // Silent.
                        pos += 1;
                    }
                }
            }
            'X' => {
                if !((pos == last)
                    && (starts_at(&w, pos - 3, &["IAU", "EAU"])
                        || starts_at(&w, pos - 2, &["AU", "OU"])))
                {
                    primary.push_str("KS");
                    secondary.push_str("KS");
                }
                if starts_at(&w, pos + 1, &["C", "X"]) {
                    pos += 2;
                } else {
                    pos += 1;
                }
            }
            'Z' => {
                if get_at(&w, pos + 1) == 'H' {
                    push_both(&mut primary, &mut secondary, 'J');
                    pos += 2;
                } else {
                    push_both(&mut primary, &mut secondary, 'S');
                    if get_at(&w, pos + 1) == 'Z'
                        || (slavo_germanic(&w) && pos > 0 && get_at(&w, pos - 1) != 'T')
                    {
                        pos += 2;
                    } else {
                        pos += 1;
                    }
                }
            }
            'Ç' => {
                push_both(&mut primary, &mut secondary, 'S');
                pos += 1;
            }
            _ => {
                // Digits pass through unchanged (keeps "rust2026" distinct).
                primary.push(c);
                secondary.push(c);
                pos += 1;
            }
        }
    }
    // Codes compare case-sensitively elsewhere; keep them tight.
    primary.retain(|ch| ch != ' ');
    secondary.retain(|ch| ch != ' ');
    (primary, secondary)
}

/// Primary Double-Metaphone key: the single string the aligner indexes on.
pub fn double_metaphone_primary(word: &str) -> String {
    double_metaphone(word).0
}

/// Token-level match score in 0.0..=1.0: the spelling [`similarity`], lifted
/// to 0.85 when both words share a Double-Metaphone primary key (catches
/// "Smith"/"Smyth"), and floored at exact-equality 1.0.
pub fn token_score(a: &str, b: &str) -> f32 {
    let na = normalize_word(a);
    let nb = normalize_word(b);
    token_score_normalized(&na, &nb)
}

/// [`token_score`] for already-normalized words with precomputed primary
/// keys. The aligner calls this so each hypothesis token pays for exactly
/// one normalization and one Double-Metaphone computation per update
/// instead of one per reference-word comparison.
pub fn token_score_normalized(na: &str, nb: &str) -> f32 {
    if na.is_empty() || nb.is_empty() {
        return 0.0;
    }
    if na == nb {
        return 1.0;
    }
    let key_a = double_metaphone(na).0;
    token_score_with_keys(na, nb, &key_a, &double_metaphone(nb).0)
}

/// [`token_score`] with caller-supplied Double-Metaphone primary keys.
pub fn token_score_with_keys(na: &str, nb: &str, key_a: &str, key_b: &str) -> f32 {
    if na.is_empty() || nb.is_empty() {
        return 0.0;
    }
    if na == nb {
        return 1.0;
    }
    let spelling = similarity_raw(na, nb);
    if !key_a.is_empty() && key_a == key_b {
        spelling.max(0.85)
    } else {
        spelling
    }
}

/// [`similarity`] for already-normalized inputs (normalization is
/// idempotent, so this equals `similarity` on normalized words).
fn similarity_raw(na: &str, nb: &str) -> f32 {
    if na == nb {
        return 1.0;
    }
    if na.is_empty() || nb.is_empty() {
        return 0.0;
    }
    if na.is_ascii() && nb.is_ascii() && na.len() <= 64 && nb.len() <= 64 {
        ascii_similarity(na.as_bytes(), nb.as_bytes())
    } else {
        bigrams_jaccard(na, nb)
    }
}

/// Allocation-free similarity for short ASCII words (the teleprompter
/// fast path): byte bigrams in stack buffers plus byte Levenshtein with
/// stack rows. Results match [`bigrams_jaccard`]; byte and char views
/// coincide on ASCII.
fn ascii_similarity(a: &[u8], b: &[u8]) -> f32 {
    // Bigram pairs packed as u16. A lone byte becomes (c, 0x00), which can
    // never collide with a real pair: normalized text holds no NUL bytes,
    // so no real pair ever has a zero low half.
    let mut ab = [0u16; 64];
    let mut bb = [0u16; 64];
    let n = fill_pairs(a, &mut ab);
    let na_count = sort_dedup_count(&mut ab, n);
    let n = fill_pairs(b, &mut bb);
    let nb_count = sort_dedup_count(&mut bb, n);
    let (sa, sb) = (&ab[..na_count], &bb[..nb_count]);
    let (mut i, mut j, mut inter) = (0usize, 0usize, 0usize);
    while i < na_count && j < nb_count {
        let (x, y) = (sa[i], sb[j]);
        if x == y {
            inter += 1;
            i += 1;
            j += 1;
        } else if x < y {
            i += 1;
        } else {
            j += 1;
        }
    }
    let union = na_count + nb_count - inter;
    let jaccard = if union == 0 { 0.0 } else { inter as f32 / union as f32 };
    let max_len = a.len().max(b.len()) as f32;
    let lev = 1.0 - lev_bytes(a, b) as f32 / max_len;
    (jaccard + lev) * 0.5
}

fn fill_pairs(bytes: &[u8], out: &mut [u16]) -> usize {
    if bytes.len() < 2 {
        if let Some(&c) = bytes.first() {
            out[0] = (u16::from(c) << 8) | 0x00;
            return 1;
        }
        return 0;
    }
    let n = bytes.len() - 1;
    for k in 0..n {
        out[k] = (u16::from(bytes[k]) << 8) | u16::from(bytes[k + 1]);
    }
    n
}

/// Insertion sort (tiny inputs, no allocator traffic) + in-place dedup.
/// Returns the deduplicated length.
fn sort_dedup_count(v: &mut [u16], n: usize) -> usize {
    let s = &mut v[..n];
    for k in 1..s.len() {
        let mut l = k;
        while l > 0 && s[l - 1] > s[l] {
            s.swap(l - 1, l);
            l -= 1;
        }
    }
    let mut w = 0usize;
    for r in 0..s.len() {
        if r == 0 || s[r] != s[w - 1] {
            s[w] = s[r];
            w += 1;
        }
    }
    w
}

/// Byte Levenshtein with stack rows (ASCII words up to 64 bytes).
fn lev_bytes(a: &[u8], b: &[u8]) -> usize {
    let mut prev = [0usize; 65];
    let mut cur = [0usize; 65];
    for j in 0..=b.len() {
        prev[j] = j;
    }
    for i in 1..=a.len() {
        cur[0] = i;
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            cur[j] = (prev[j - 1] + cost).min(prev[j] + 1).min(cur[j - 1] + 1);
        }
        prev[..=b.len()].copy_from_slice(&cur[..=b.len()]);
    }
    prev[b.len()]
}

fn is_vowel(c: char) -> bool {
    matches!(c, 'A' | 'E' | 'I' | 'O' | 'U' | 'Y')
}

fn slavo_germanic(w: &[char]) -> bool {
    w.contains(&'W')
        || w.contains(&'K')
        || contains_seq(w, &['C', 'Z'])
        || contains_seq(w, &['W', 'I', 'T', 'Z'])
}

fn contains_seq(w: &[char], seq: &[char]) -> bool {
    seq.len() <= w.len() && w.windows(seq.len()).any(|win| win == seq)
}

fn get_at(w: &[char], pos: isize) -> char {
    if pos < 0 || pos as usize >= w.len() {
        ' '
    } else {
        w[pos as usize]
    }
}

fn starts_at(w: &[char], pos: isize, prefixes: &[&str]) -> bool {
    if pos < 0 {
        return false;
    }
    let start = pos as usize;
    if start > w.len() {
        return false;
    }
    // Allocation-free prefix test: all Double-Metaphone prefixes are
    // short ASCII, compared char-by-char against the word slice.
    prefixes.iter().any(|p| {
        let mut wi = start;
        for c in p.chars() {
            if wi >= w.len() || w[wi] != c {
                return false;
            }
            wi += 1;
        }
        true
    })
}

fn push_both(primary: &mut String, secondary: &mut String, c: char) {
    primary.push(c);
    secondary.push(c);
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

    #[test]
    fn double_metaphone_matches_classic_examples() {
        // Canonical (primary, secondary) pairs from the Double Metaphone
        // reference examples.
        assert_eq!(double_metaphone("Smith"), ("SM0".to_string(), "XMT".to_string()));
        assert_eq!(double_metaphone("Schmidt"), ("XMT".to_string(), "SMT".to_string()));
        assert_eq!(
            double_metaphone("Ashcraft"),
            ("AXKRFT".to_string(), "AXKRFT".to_string())
        );
        assert_eq!(
            double_metaphone("Catherine"),
            ("K0RN".to_string(), "KTRN".to_string())
        );
        assert_eq!(
            double_metaphone("Katherine"),
            ("K0RN".to_string(), "KTRN".to_string())
        );
        // Cross-name phonetic identity the aligner relies on.
        assert_eq!(double_metaphone("Smith").0, double_metaphone("Smyth").0);
        assert_eq!(double_metaphone("Catherine"), double_metaphone("Katherine"));
        assert_eq!(double_metaphone(""), (String::new(), String::new()));
    }

    #[test]
    fn double_metaphone_compound_words_match_across_spacing() {
        // "notch peak" (two ASR tokens) and "NotchPeek" (one script token)
        // share the full code: N-TCH -> X gives "NXPK" on both sides.
        assert_eq!(double_metaphone("notch peak"), double_metaphone("NotchPeek"));
        assert_eq!(double_metaphone("notch peak").0, "NXPK");
        // But genuinely different words stay apart: RST vs RXT.
        assert_ne!(double_metaphone("rust").0, double_metaphone("rushed").0);
    }

    #[test]
    fn token_score_combines_spelling_and_phonetics() {
        assert_eq!(token_score("rust", "rust"), 1.0);
        // Exact phonetic match lifts a weak spelling score to the 0.85 floor.
        assert!((token_score("Smith", "Smyth") - 0.85).abs() < 1e-6);
        // Typo pair stays below the 0.72 cursor gate on its own; the
        // aligner rescues it through multi-token context instead.
        assert!(token_score("rust", "rushed") < 0.72);
        assert_eq!(token_score("", "hello"), 0.0);
    }
}
