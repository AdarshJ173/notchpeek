//! Swiss-editorial theme: light `#F6F4EF` / matte dark, 1px hairlines,
//! sans UI + mono telemetry. No gradients, no glass, no shadows.

/// Canvas background (light).
pub const LIGHT_CANVAS: egui::Color32 = egui::Color32::from_rgb(0xF6, 0xF4, 0xEF);
/// Panel fill (light).
pub const LIGHT_PANEL: egui::Color32 = egui::Color32::from_rgb(0xFF, 0xFF, 0xFF);
/// Ink (light).
pub const LIGHT_INK: egui::Color32 = egui::Color32::from_rgb(0x14, 0x14, 0x13);
/// 1px hairline (light).
pub const LIGHT_LINE: egui::Color32 = egui::Color32::from_rgb(0xE2, 0xDE, 0xD6);
/// Recording accent.
pub const ACCENT_RED: egui::Color32 = egui::Color32::from_rgb(0xD9, 0x38, 0x1E);
/// Amber glow (voice reactive).
pub const AMBER: egui::Color32 = egui::Color32::from_rgb(0xF5, 0x9E, 0x0B);

/// Canvas background (dark).
pub const DARK_CANVAS: egui::Color32 = egui::Color32::from_rgb(0x0D, 0x0D, 0x0D);
/// Panel fill (dark).
pub const DARK_PANEL: egui::Color32 = egui::Color32::from_rgb(0x15, 0x15, 0x15);
/// Hairline (dark).
pub const DARK_LINE: egui::Color32 = egui::Color32::from_rgb(0x26, 0x26, 0x26);
/// Ink (dark).
pub const DARK_INK: egui::Color32 = egui::Color32::from_rgb(0xF2, 0xF2, 0xF0);

/// Screen-fill key-light tint.
pub const KEY_LIGHT: egui::Color32 = egui::Color32::from_rgb(0xFF, 0xF4, 0xE4);

/// Apply the Swiss theme (1px hairlines, no shadows) to the global style.
pub fn apply(ctx: &egui::Context, dark: bool) {
    ctx.set_theme(if dark {
        egui::ThemePreference::Dark
    } else {
        egui::ThemePreference::Light
    });
    let (ink, panel, canvas, line) = if dark {
        (DARK_INK, DARK_PANEL, DARK_CANVAS, DARK_LINE)
    } else {
        (LIGHT_INK, LIGHT_PANEL, LIGHT_CANVAS, LIGHT_LINE)
    };
    let mut visuals = if dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    visuals.override_text_color = Some(ink);
    visuals.window_fill = panel;
    visuals.panel_fill = panel;
    visuals.faint_bg_color = canvas;
    visuals.extreme_bg_color = canvas;
    visuals.window_stroke = egui::Stroke::new(1.0, line);
    visuals.window_shadow = egui::epaint::Shadow::NONE;
    visuals.popup_shadow = egui::epaint::Shadow::NONE;
    visuals.selection.bg_fill = ACCENT_RED;
    visuals.selection.stroke = egui::Stroke::new(1.0, ACCENT_RED);
    visuals.hyperlink_color = ACCENT_RED;
    // 1px hairline widgets.
    for widget in [
        &mut visuals.widgets.noninteractive,
        &mut visuals.widgets.inactive,
        &mut visuals.widgets.hovered,
        &mut visuals.widgets.active,
        &mut visuals.widgets.open,
    ] {
        widget.bg_stroke = egui::Stroke::new(1.0, line);
        widget.fg_stroke = egui::Stroke::new(1.0, ink);
    }
    ctx.global_style_mut(|style| {
        style.visuals = visuals;
        // Slightly tighter Swiss spacing.
        style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    });
}
