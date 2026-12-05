//! Shared notch frame engine: owns script, scroller, countdown, chrome and
//! voice energy, and answers both windowing backends with the same
//! [`PillUniforms`] + [`TextItem`]s every frame.
//!
//! Pure logic (no wgpu/winit/sctk) so it is fully unit-testable.

use std::time::Instant;

use crate::controls::{MicroControls, NotchButton};
use crate::countdown::{Countdown, CountdownEvent};
use crate::geometry::NotchGeometry;
use crate::gpu::GlowTint;
use crate::renderer::{PillUniforms, TextItem};
use crate::scroll::SpringScroller;
use crate::shader::TOP_FADE_PX;
use crate::text::{layout_lines, target_scroll_y, visible_window};

/// Runtime-tunable notch configuration. `Show`/`Hide`/`calibration` travel
/// as [`crate::NotchCommand`]s, not here.
#[derive(Debug, Clone)]
pub struct NotchRuntimeConfig {
    pub width: u32,
    pub height: u32,
    pub x_offset: i32,
    pub y_offset: i32,
    pub radius: f32,
    pub font_size: f32,
    pub line_spacing: f32,
    pub glow: GlowTint,
}

impl Default for NotchRuntimeConfig {
    fn default() -> Self {
        Self {
            width: 380,
            height: 120,
            x_offset: 0,
            y_offset: 0,
            radius: 22.0,
            font_size: 22.0,
            line_spacing: 1.4,
            glow: GlowTint::Amber,
        }
    }
}

impl NotchRuntimeConfig {
    pub fn geometry(&self) -> NotchGeometry {
        NotchGeometry::validated_full(
            self.width,
            self.height,
            self.x_offset,
            self.y_offset,
            self.radius,
        )
    }

    pub fn glow_rgb(&self) -> [f32; 3] {
        match self.glow {
            GlowTint::Amber => [0.961, 0.620, 0.043],
            GlowTint::Blue => [0.231, 0.510, 0.965],
            GlowTint::Off => [0.0, 0.0, 0.0],
        }
    }
}

impl From<&core_state::AppConfig> for NotchRuntimeConfig {
    fn from(cfg: &core_state::AppConfig) -> Self {
        let glow = match cfg.notch.glow {
            core_state::config::GlowColor::Amber => GlowTint::Amber,
            core_state::config::GlowColor::Blue => GlowTint::Blue,
            core_state::config::GlowColor::Off => GlowTint::Off,
        };
        Self {
            width: cfg.notch.width,
            height: cfg.notch.height,
            x_offset: cfg.notch.x_offset,
            y_offset: cfg.notch.y_offset,
            radius: 22.0,
            font_size: cfg.notch.font_size,
            line_spacing: cfg.notch.line_spacing,
            glow,
        }
    }
}

/// Events the engine raises for the owner (forwarded by [`crate::NotchHandle`]).
#[derive(Debug, Clone, PartialEq)]
pub enum EngineEvent {
    CountdownFinished,
    PauseToggled(bool),
    CloseRequested,
}

/// Mock script used by calibration preview mode.
pub fn mock_script() -> Vec<String> {
    vec![
        "Welcome to Lenspeak notch preview".to_string(),
        "This is how your script will scroll".to_string(),
        "Speak and the words follow your voice".to_string(),
        "Amber glow means the mic hears you".to_string(),
        "Press play to resume the teleprompter".to_string(),
    ]
}

pub struct NotchEngine {
    pub config: NotchRuntimeConfig,
    lines: Vec<String>,
    active_line: usize,
    scroll: SpringScroller,
    countdown: Countdown,
    controls: MicroControls,
    voice_energy: f32,
    calibration: bool,
    visible: bool,
    paused: bool,
    clock_anchor: Instant,
    clock_offset_ms: u64,
    time_s: f32,
    dirty: bool,
}

impl NotchEngine {
    pub fn new(config: NotchRuntimeConfig) -> Self {
        let geo = config.geometry();
        Self {
            controls: MicroControls::new(geo.width as f32, geo.height as f32),
            scroll: SpringScroller::new(0.0, 12.0),
            countdown: Countdown::idle(),
            lines: Vec::new(),
            active_line: 0,
            config,
            voice_energy: 0.0,
            calibration: false,
            visible: true,
            paused: false,
            clock_anchor: Instant::now(),
            clock_offset_ms: 0,
            time_s: 0.0,
            dirty: true,
        }
    }

    pub fn now_ms(&self) -> u64 {
        self.clock_offset_ms + self.clock_anchor.elapsed().as_millis() as u64
    }

    // -- commands -----------------------------------------------------------

    /// Apply one [`crate::NotchCommand`] from the owner thread.
    pub fn apply_command(&mut self, cmd: crate::NotchCommand) {
        match cmd {
            crate::NotchCommand::LoadScript(lines) => self.load_script(lines),
            crate::NotchCommand::SetVoiceEnergy(v) => self.set_voice_energy(v),
            crate::NotchCommand::SetTargetY(y) => self.set_target_y(y),
            crate::NotchCommand::SetActiveLine(i) => self.set_active_line(i),
            crate::NotchCommand::StartCountdown => self.start_countdown(),
            crate::NotchCommand::SetCalibration(on) => self.set_calibration(on),
            crate::NotchCommand::Show => self.set_visible(true),
            crate::NotchCommand::Hide => self.set_visible(false),
            crate::NotchCommand::SetPaused(p) => self.set_paused(p),
            crate::NotchCommand::UpdateConfig(cfg) => self.apply_config(cfg),
            crate::NotchCommand::Close => self.set_visible(false),
        }
    }

    pub fn load_script(&mut self, lines: Vec<String>) {
        self.active_line = 0;
        self.scroll = SpringScroller::new(0.0, self.scroll.omega);
        self.lines = lines;
        self.dirty = true;
    }

    pub fn set_voice_energy(&mut self, v: f32) {
        let v = v.clamp(0.0, 1.0);
        if (v - self.voice_energy).abs() > 0.0005 {
            self.voice_energy = v;
            self.dirty = true;
        }
    }

    pub fn set_target_y(&mut self, y: f32) {
        self.scroll.set_target(y.max(0.0));
        self.dirty = true;
    }

    pub fn set_active_line(&mut self, index: usize) {
        let laid = self.laid_out();
        if laid.is_empty() {
            return;
        }
        self.active_line = index.min(laid.len() - 1);
        let t = target_scroll_y(
            &laid,
            self.active_line,
            self.config.geometry().height as f32,
            self.config.font_size,
            self.config.line_spacing,
        );
        self.scroll.set_target(t);
        self.dirty = true;
    }

    pub fn start_countdown(&mut self) {
        self.countdown.start(self.now_ms());
        self.dirty = true;
    }

    pub fn set_calibration(&mut self, on: bool) {
        if on && !self.calibration {
            self.load_script(mock_script());
        }
        self.calibration = on;
        self.dirty = true;
    }

    pub fn set_visible(&mut self, v: bool) {
        self.visible = v;
        self.dirty = true;
    }

    pub fn set_paused(&mut self, p: bool) {
        self.paused = p;
        self.controls.paused = p;
        self.dirty = true;
    }

    pub fn toggle_paused(&mut self) -> bool {
        self.set_paused(!self.paused);
        self.paused
    }

    pub fn apply_config(&mut self, cfg: NotchRuntimeConfig) {
        self.config = cfg;
        let geo = self.config.geometry();
        self.controls.resize(geo.width as f32, geo.height as f32);
        self.dirty = true;
    }

    pub fn press(&mut self, button: NotchButton) -> Option<EngineEvent> {
        match button {
            NotchButton::Close => Some(EngineEvent::CloseRequested),
            NotchButton::Pause => {
                let p = self.toggle_paused();
                Some(EngineEvent::PauseToggled(p))
            }
        }
    }

    // -- frame --------------------------------------------------------------

    /// Advance simulation by `dt` seconds. Returns engine events (countdown
    /// finish lives here; button events come from [`NotchEngine::press`]).
    pub fn update(&mut self, dt: f32) -> Vec<EngineEvent> {
        let mut out = Vec::new();
        self.time_s += dt;
        if !self.paused {
            self.scroll.update(dt);
            if !self.scroll.is_settled() {
                self.dirty = true;
            }
        }
        if let Some(ev) = self.countdown.advance(self.now_ms()) {
            self.dirty = true;
            if ev == CountdownEvent::CountdownFinished {
                out.push(EngineEvent::CountdownFinished);
            }
        }
        if self.countdown.current().is_some() {
            // Scale/alpha decay animates every frame while counting.
            self.dirty = true;
        }
        out
    }

    pub fn update_hover(&mut self, pos: Option<(f32, f32)>, dt: f32) {
        if self.controls.update_hover(pos, dt) {
            self.dirty = true;
        }
    }

    pub fn take_dirty(&mut self) -> bool {
        std::mem::replace(&mut self.dirty, false)
    }

    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    /// True when nothing is animating and the notch is hidden or fully
    /// static: backends should block on events instead of redrawing.
    pub fn is_idle(&self) -> bool {
        if !self.visible {
            return true;
        }
        self.scroll.is_settled()
            && self.countdown.current().is_none()
            && self.voice_energy < 0.01
            && !self.dirty
    }

    pub fn visible(&self) -> bool {
        self.visible
    }

    pub fn paused(&self) -> bool {
        self.paused
    }

    pub fn calibration(&self) -> bool {
        self.calibration
    }

    pub fn voice_energy(&self) -> f32 {
        self.voice_energy
    }

    pub fn countdown(&self) -> &Countdown {
        &self.countdown
    }

    pub fn controls(&self) -> &MicroControls {
        &self.controls
    }

    fn laid_out(&self) -> Vec<crate::text::ScriptLine> {
        layout_lines(
            &self.lines,
            self.active_line,
            self.config.font_size,
            self.config.line_spacing,
            top_pad(),
        )
    }

    // -- rendering ----------------------------------------------------------

    pub fn uniforms(&self) -> PillUniforms {
        let geo = self.config.geometry();
        PillUniforms::new(
            geo.width as f32,
            geo.height as f32,
            geo.corner_radius,
            self.voice_energy,
            self.config.glow_rgb(),
            TOP_FADE_PX,
            self.time_s,
        )
    }

    pub fn text_items(&self) -> Vec<TextItem> {
        let geo = self.config.geometry();
        let w = geo.width as f32;
        let mut items = Vec::new();

        if let Some(n) = self.countdown.current() {
            // Countdown numeral takes over the pill, centered, decaying.
            let now = self.now_ms();
            items.push(TextItem {
                text: n.to_string(),
                x: 0.0,
                y: geo.height as f32 * 0.18,
                width: w,
                font_size: self.config.font_size * 2.2 * self.countdown.scale(now),
                spoken: false,
                alpha: self.countdown.alpha(now),
            });
            return items;
        }

        let laid = self.laid_out();
        for v in visible_window(&laid, self.active_line) {
            items.push(TextItem {
                text: v.text,
                x: 0.0,
                // Script block sits below the chrome row; scroll offset applied.
                y: v.y - self.scroll.position(),
                width: w,
                font_size: self.config.font_size,
                spoken: v.spoken,
                alpha: 1.0,
            });
        }

        // Micro-chrome, drawn with the shared hover fade. ASCII glyphs only
        // (guaranteed in every system font: no tofu on bare installs).
        let chrome_alpha = self.controls.opacity;
        for b in [NotchButton::Close, NotchButton::Pause] {
            let (rx, _ry, rw, _rh) = self.controls.rect(b);
            let glyph = match b {
                NotchButton::Close => "x",
                NotchButton::Pause => {
                    if self.paused {
                        ">"
                    } else {
                        "II"
                    }
                }
            };
            items.push(TextItem {
                text: glyph.to_string(),
                x: rx,
                y: 8.0,
                width: rw,
                font_size: 15.0,
                spoken: self.controls.hover != Some(b),
                alpha: chrome_alpha,
            });
        }
        items
    }
}

/// Script block starts below the chrome row and the 24px top fade.
fn top_pad() -> f32 {
    36.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> NotchEngine {
        let mut e = NotchEngine::new(NotchRuntimeConfig::default());
        e.load_script(mock_script());
        e
    }

    #[test]
    fn countdown_finish_event_flows() {
        let mut e = engine();
        e.clock_offset_ms = 0;
        e.clock_anchor = Instant::now();
        e.start_countdown();
        // Walk 3.2 s of simulated frames.
        let mut finished = false;
        for _ in 0..400 {
            e.clock_offset_ms += 8;
            for ev in e.update(0.008) {
                if ev == EngineEvent::CountdownFinished {
                    finished = true;
                }
            }
        }
        assert!(finished);
        assert!(e.countdown().is_finished());
    }

    #[test]
    fn active_line_drives_spring_target() {
        let mut e = engine();
        e.set_active_line(4);
        e.set_active_line(4);
        for _ in 0..600 {
            e.update(1.0 / 60.0);
        }
        assert!(e.scroll.is_settled());
        assert!(e.scroll.position() > 0.0);
    }

    #[test]
    fn idle_when_static_and_hidden() {
        let mut e = engine();
        e.take_dirty();
        // Fresh engine: scroll settled, no countdown, no energy.
        assert!(e.is_idle());
        e.set_visible(false);
        assert!(e.is_idle());
        e.set_visible(true);
        e.set_voice_energy(0.9);
        assert!(!e.is_idle());
    }

    #[test]
    fn text_items_respect_countdown_takeover() {
        let mut e = engine();
        e.start_countdown();
        let items = e.text_items();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].text, "3");
    }

    #[test]
    fn text_items_show_chrome_and_script() {
        let mut e = engine();
        e.take_dirty();
        let items = e.text_items();
        // 4 script lines + close + pause.
        assert_eq!(items.len(), 6);
        assert_eq!(items[4].text, "x");
        assert_eq!(items[5].text, "II");
        e.set_paused(true);
        assert_eq!(e.text_items()[5].text, ">");
    }

    #[test]
    fn calibration_loads_mock_script() {
        let mut e = NotchEngine::new(NotchRuntimeConfig::default());
        assert!(!e.calibration());
        e.set_calibration(true);
        assert!(e.calibration());
        assert!(!e.text_items().is_empty());
    }

    #[test]
    fn config_from_app_config() {
        let cfg = core_state::AppConfig::default();
        let rt = NotchRuntimeConfig::from(&cfg);
        assert_eq!(rt.width, 380);
        assert_eq!(rt.font_size, 22.0);
    }
}
