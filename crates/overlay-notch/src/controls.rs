//! Micro-chrome: `×` close (top-left) and pause/play (top-right) buttons.
//!
//! The buttons fade to near-invisible when the pointer is elsewhere and fade
//! in on hover; clicks are routed by [`MicroControls::hit_test`]. All geometry
//! is pill-local physical pixels so both the winit fallback and the
//! layer-shell backend share one implementation.

/// Which chrome button the pointer is over / pressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotchButton {
    Close,
    Pause,
}

/// Hit area size for each button (spec: micro-chrome, but still clickable).
pub const BUTTON_SIZE: f32 = 28.0;
/// Inset from the pill edges.
pub const BUTTON_INSET: f32 = 6.0;
/// Resting opacity when the pointer is elsewhere (faded, not gone).
pub const IDLE_OPACITY: f32 = 0.22;
/// Opacity ramp speed per second.
pub const FADE_SPEED: f32 = 6.0;

#[derive(Debug, Clone)]
pub struct MicroControls {
    pill_w: f32,
    pill_h: f32,
    /// Currently hovered button, if any.
    pub hover: Option<NotchButton>,
    /// Current chrome opacity (0..=1 multiplier over [`IDLE_OPACITY`]).
    pub opacity: f32,
    /// Whether the teleprompter is paused (controls ▶ vs ⏸ glyph).
    pub paused: bool,
}

impl MicroControls {
    pub fn new(pill_w: f32, pill_h: f32) -> Self {
        Self { pill_w, pill_h, hover: None, opacity: IDLE_OPACITY, paused: false }
    }

    pub fn resize(&mut self, pill_w: f32, pill_h: f32) {
        self.pill_w = pill_w;
        self.pill_h = pill_h;
    }

    /// Bounding rect (x, y, w, h) of a button in pill-local pixels.
    pub fn rect(&self, button: NotchButton) -> (f32, f32, f32, f32) {
        match button {
            NotchButton::Close => (BUTTON_INSET, BUTTON_INSET, BUTTON_SIZE, BUTTON_SIZE),
            NotchButton::Pause => (
                self.pill_w - BUTTON_INSET - BUTTON_SIZE,
                BUTTON_INSET,
                BUTTON_SIZE,
                BUTTON_SIZE,
            ),
        }
    }

    /// Route a pill-local click/hover point to a button, if any.
    pub fn hit_test(&self, x: f32, y: f32) -> Option<NotchButton> {
        if y > self.pill_h {
            return None;
        }
        for b in [NotchButton::Close, NotchButton::Pause] {
            let (rx, ry, rw, rh) = self.rect(b);
            if x >= rx && x < rx + rw && y >= ry && y < ry + rh {
                return Some(b);
            }
        }
        None
    }

    /// Update hover state from the pointer position; returns true when the
    /// chrome needs a repaint (hover changed or fade still moving).
    pub fn update_hover(&mut self, pos: Option<(f32, f32)>, dt: f32) -> bool {
        let next = pos.and_then(|(x, y)| self.hit_test(x, y));
        let changed = next != self.hover;
        self.hover = next;
        let target = if next.is_some() { 1.0 } else { IDLE_OPACITY };
        let before = self.opacity;
        let step = FADE_SPEED * dt.max(0.0);
        self.opacity = if self.opacity < target {
            (self.opacity + step).min(target)
        } else {
            (self.opacity - step).max(target)
        };
        changed || (self.opacity - before).abs() > f32::EPSILON
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn close_top_left_pause_top_right() {
        let c = MicroControls::new(380.0, 120.0);
        assert_eq!(c.hit_test(10.0, 10.0), Some(NotchButton::Close));
        assert_eq!(c.hit_test(380.0 - 10.0, 10.0), Some(NotchButton::Pause));
        assert_eq!(c.hit_test(190.0, 60.0), None);
        assert_eq!(c.hit_test(10.0, 500.0), None);
    }

    #[test]
    fn hover_fades_in_and_out() {
        let mut c = MicroControls::new(380.0, 120.0);
        assert!(c.update_hover(Some((10.0, 10.0)), 1.0));
        assert_eq!(c.hover, Some(NotchButton::Close));
        assert!((c.opacity - 1.0).abs() < 1e-5);
        // Pointer leaves: fades back toward idle.
        c.update_hover(None, 0.1);
        assert_eq!(c.hover, None);
        assert!(c.opacity < 1.0 && c.opacity >= IDLE_OPACITY);
        c.update_hover(None, 10.0);
        assert!((c.opacity - IDLE_OPACITY).abs() < 1e-5);
        // Settled: no repaint needed.
        assert!(!c.update_hover(None, 0.016));
    }

    #[test]
    fn resize_moves_pause_button() {
        let mut c = MicroControls::new(380.0, 120.0);
        c.resize(460.0, 120.0);
        assert_eq!(c.hit_test(460.0 - 10.0, 10.0), Some(NotchButton::Pause));
        assert_eq!(c.hit_test(380.0 - 10.0, 10.0), None);
    }
}
