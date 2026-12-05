//! Script text layout for the notch: `Vec<String>` lines in, per-line
//! `pixel_y` out, with the spec's 3–4 visible-line window and colours.
//!
//! Colours: spoken lines `#666666`, active/upcoming lines `#F5F5F5`.
//! The caller (renderer) composites [`VisibleLine`]s at `y - scroll_y`.

/// One script line laid out in pill-local pixels.
#[derive(Debug, Clone)]
pub struct ScriptLine {
    pub text: String,
    pub pixel_y: f32,
    pub spoken: bool,
}

/// A line actually drawn this frame.
#[derive(Debug, Clone)]
pub struct VisibleLine {
    /// Index into the original script.
    pub index: usize,
    pub text: String,
    /// Pill-local y of the text baseline area top, before scroll offset.
    pub y: f32,
    /// Spoken (`#666666`) vs active/upcoming (`#F5F5F5`).
    pub spoken: bool,
}

/// sRGB `#666666` for spoken lines.
pub const SPOKEN_RGB: (u8, u8, u8) = (0x66, 0x66, 0x66);
/// sRGB `#F5F5F5` for active/upcoming lines.
pub const ACTIVE_RGB: (u8, u8, u8) = (0xF5, 0xF5, 0xF5);

/// Maximum lines drawn per frame (spec: 3–4 visible).
pub const MAX_VISIBLE_LINES: usize = 4;

/// Lay out `lines` top-down: line `i` gets `pixel_y = top_pad + i * line_advance`.
pub fn layout_lines(
    lines: &[String],
    active_index: usize,
    font_size: f32,
    line_spacing: f32,
    top_pad: f32,
) -> Vec<ScriptLine> {
    let advance = (font_size * line_spacing).max(1.0);
    lines
        .iter()
        .enumerate()
        .map(|(i, text)| ScriptLine {
            text: text.clone(),
            pixel_y: top_pad + i as f32 * advance,
            spoken: i < active_index,
        })
        .collect()
}

/// Pick the visible window: the active line plus upcoming lines, keeping one
/// line of spoken context when one exists. Always 1..=MAX_VISIBLE_LINES.
pub fn visible_window(all: &[ScriptLine], active_index: usize) -> Vec<VisibleLine> {
    if all.is_empty() {
        return Vec::new();
    }
    let active = active_index.min(all.len().saturating_sub(1));
    // One line of spoken context when available, so the eye keeps its place.
    let start = active.saturating_sub(if active > 0 { 1 } else { 0 });
    let end = (start + MAX_VISIBLE_LINES).min(all.len());
    all[start..end]
        .iter()
        .enumerate()
        .map(|(k, l)| VisibleLine {
            index: start + k,
            text: l.text.clone(),
            y: l.pixel_y,
            spoken: l.spoken,
        })
        .collect()
}

/// Pixel y the scroller should target so `active_index` sits on the second
/// visible row (one spoken context line above it).
pub fn target_scroll_y(
    all: &[ScriptLine],
    active_index: usize,
    pill_height: f32,
    font_size: f32,
    line_spacing: f32,
) -> f32 {
    if all.is_empty() {
        return 0.0;
    }
    let active = active_index.min(all.len() - 1);
    let line_y = all[active].pixel_y;
    let advance = (font_size * line_spacing).max(1.0);
    // Second-row placement: one advance of context above the active line,
    // block anchored slightly below the pill's vertical center.
    (line_y - advance).max(0.0).min(max_scroll(all, pill_height))
}

/// Maximum scroll offset so the last line can reach the bottom area.
fn max_scroll(all: &[ScriptLine], pill_height: f32) -> f32 {
    let content = all.last().map(|l| l.pixel_y).unwrap_or(0.0) + 8.0;
    (content - pill_height * 0.75).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn script() -> Vec<String> {
        vec![
            "line one".into(),
            "line two".into(),
            "line three".into(),
            "line four".into(),
            "line five".into(),
            "line six".into(),
        ]
    }

    #[test]
    fn layout_assigns_pixel_y_per_line() {
        let all = layout_lines(&script(), 2, 22.0, 1.4, 40.0);
        assert_eq!(all.len(), 6);
        let adv = 22.0 * 1.4;
        assert!((all[0].pixel_y - 40.0).abs() < 1e-4);
        assert!((all[3].pixel_y - (40.0 + 3.0 * adv)).abs() < 1e-4);
        // Spoken flags: lines before the active index.
        assert!(!all[2].spoken);
        assert!(all[0].spoken && all[1].spoken);
        assert!(!all[5].spoken);
    }

    #[test]
    fn window_is_bounded_and_keeps_context() {
        let all = layout_lines(&script(), 3, 22.0, 1.4, 40.0);
        let vis = visible_window(&all, 3);
        assert!(vis.len() <= MAX_VISIBLE_LINES);
        assert_eq!(vis.len(), 4);
        // One spoken context line (index 2) then active (3) then upcoming.
        assert_eq!(vis[0].index, 2);
        assert!(vis[0].spoken);
        assert_eq!(vis[1].index, 3);
        assert!(!vis[1].spoken);
    }

    #[test]
    fn window_at_script_start_has_no_context_line() {
        let all = layout_lines(&script(), 0, 22.0, 1.4, 40.0);
        let vis = visible_window(&all, 0);
        assert_eq!(vis[0].index, 0);
        assert!(vis.iter().all(|v| !v.spoken));
    }

    #[test]
    fn empty_script_yields_nothing() {
        let all: Vec<ScriptLine> = layout_lines(&[], 0, 22.0, 1.4, 40.0);
        assert!(visible_window(&all, 0).is_empty());
        assert_eq!(target_scroll_y(&all, 0, 120.0, 22.0, 1.4), 0.0);
    }

    #[test]
    fn scroll_target_advances_monotonically() {
        let all = layout_lines(&script(), 0, 22.0, 1.4, 40.0);
        let mut prev = -1.0;
        for i in 0..6 {
            let t = target_scroll_y(&all, i, 120.0, 22.0, 1.4);
            assert!(t >= prev, "target must not jump backwards: {t} < {prev}");
            prev = t;
        }
    }

    #[test]
    fn spec_colours_match() {
        assert_eq!(SPOKEN_RGB, (0x66, 0x66, 0x66));
        assert_eq!(ACTIVE_RGB, (0xF5, 0xF5, 0xF5));
    }
}
