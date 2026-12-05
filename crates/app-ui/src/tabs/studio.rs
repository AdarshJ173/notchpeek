//! Tab 2 — Camera Studio: GPU viewport + overlays + inspector.

use crate::app::StudioApp;
use crate::inspector;

/// UV crop of a `frame_aspect` source to a `target_aspect` box (centered).
/// Pure function — unit-tested below.
pub fn crop_uv(frame_aspect: f32, target_aspect: f32) -> egui::Rect {
    if target_aspect >= frame_aspect {
        // Taller box than the frame: crop top/bottom.
        let h = (frame_aspect / target_aspect).clamp(0.0, 1.0);
        let y0 = (1.0 - h) / 2.0;
        egui::Rect::from_min_max(egui::pos2(0.0, y0), egui::pos2(1.0, y0 + h))
    } else {
        // Wider frame than the box: crop left/right.
        let w = (target_aspect / frame_aspect).clamp(0.0, 1.0);
        let x0 = (1.0 - w) / 2.0;
        egui::Rect::from_min_max(egui::pos2(x0, 0.0), egui::pos2(x0 + w, 1.0))
    }
}

pub fn studio_ui(
    app: &mut StudioApp,
    ui: &mut egui::Ui,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) {
    crate::inspector::show_right_panel(app, ui, device, queue);

    egui::CentralPanel::default().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Viewport").strong());
            ui.separator();
            ui.checkbox(&mut app.aspect_916, "9:16 guide");
            ui.checkbox(&mut app.thirds, "Thirds");
            if app.camera.is_none() {
                if ui.button("Start camera").clicked() {
                    app.start_camera();
                }
            } else if ui.button("Restart camera").clicked() {
                app.start_camera();
            }
            if let Some(e) = app.cam_error.clone() {
                ui.small(egui::RichText::new(e).color(crate::theme::ACCENT_RED));
            }
        });

        let avail = ui.available_size();
        let target_aspect = if app.aspect_916 { 9.0 / 16.0 } else { 16.0 / 9.0 };
        let (w, h) = if avail.x / avail.y > target_aspect {
            (avail.y * target_aspect, avail.y)
        } else {
            (avail.x, avail.x / target_aspect)
        };
        let size = egui::vec2(w.max(80.0), (h - 8.0).max(60.0));

        match app.preview_tex {
            Some(tex) => {
                let frame_aspect = if app.preview_size.1 == 0 {
                    16.0 / 9.0
                } else {
                    app.preview_size.0 as f32 / app.preview_size.1 as f32
                };
                let uv = crop_uv(frame_aspect, target_aspect);
                let resp = ui.add(
                    egui::Image::from_texture(egui::load::SizedTexture::new(tex, size)).uv(uv),
                );
                let rect = resp.rect;
                // Rule-of-thirds overlay.
                if app.thirds {
                    let p = ui.painter();
                    let c = egui::Color32::from_white_alpha(90);
                    for i in 1..3 {
                        let x = rect.min.x + rect.width() * i as f32 / 3.0;
                        p.line_segment(
                            [egui::pos2(x, rect.min.y), egui::pos2(x, rect.max.y)],
                            egui::Stroke::new(1.0, c),
                        );
                        let y = rect.min.y + rect.height() * i as f32 / 3.0;
                        p.line_segment(
                            [egui::pos2(rect.min.x, y), egui::pos2(rect.max.x, y)],
                            egui::Stroke::new(1.0, c),
                        );
                    }
                }
                // Screen-fill key-light: luminous warm border.
                if app.keylight_on {
                    let b = app.config.look.screen_fill_brightness.clamp(0.0, 1.0);
                    let glow = crate::theme::KEY_LIGHT.gamma_multiply(0.15 + 0.85 * b);
                    ui.painter().rect_stroke(
                        rect.expand(4.0),
                        2.0,
                        egui::Stroke::new(2.0 + 26.0 * b, glow),
                        egui::StrokeKind::Middle,
                    );
                }
                // dBFS meter bar.
                let level = ((app.dbfs + 60.0) / 48.0).clamp(0.0, 1.0);
                let meter = egui::Rect::from_min_max(
                    egui::pos2(rect.max.x + 8.0, rect.max.y),
                    egui::pos2(rect.max.x + 18.0, rect.min.y),
                );
                let p = ui.painter();
                p.rect_filled(meter, 1.0, egui::Color32::from_black_alpha(140));
                let fill_h = meter.height() * level;
                p.rect_filled(
                    egui::Rect::from_min_max(
                        egui::pos2(meter.min.x, meter.max.y - fill_h),
                        meter.max,
                    ),
                    1.0,
                    if app.speaking { crate::theme::AMBER } else { egui::Color32::GRAY },
                );
                // REC badge.
                if app.rec.recording() {
                    p.circle_filled(
                        rect.min + egui::vec2(16.0, 16.0),
                        6.0,
                        crate::theme::ACCENT_RED,
                    );
                    p.text(
                        rect.min + egui::vec2(28.0, 10.0),
                        egui::Align2::LEFT_TOP,
                        "REC",
                        egui::FontId::monospace(14.0),
                        egui::Color32::WHITE,
                    );
                }
                let _ = inspector::KEEP;
            }
            None => {
                ui.vertical_centered(|ui| {
                    ui.add_space(60.0);
                    ui.label("No camera preview. Start the camera to see live video.");
                    if let Some(e) = app.cam_error.clone() {
                        ui.small(egui::RichText::new(e).color(crate::theme::ACCENT_RED));
                    }
                });
            }
        }
        ui.small(egui::RichText::new(&app.status_msg).monospace());
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    #[test]
    fn same_aspect_is_identity() {
        let uv = crop_uv(16.0 / 9.0, 16.0 / 9.0);
        assert!(approx(uv.min.x, 0.0) && approx(uv.max.x, 1.0));
        assert!(approx(uv.min.y, 0.0) && approx(uv.max.y, 1.0));
    }

    #[test]
    fn wide_frame_to_portrait_crops_sides() {
        let uv = crop_uv(16.0 / 9.0, 9.0 / 16.0);
        assert!(approx(uv.min.y, 0.0) && approx(uv.max.y, 1.0));
        let w = uv.max.x - uv.min.x;
        assert!(approx(w, (9.0 / 16.0) / (16.0 / 9.0)));
        assert!(approx((uv.min.x + uv.max.x) / 2.0, 0.5));
    }

    #[test]
    fn tall_box_crops_top_bottom() {
        let uv = crop_uv(9.0 / 16.0, 16.0 / 9.0);
        assert!(approx(uv.min.x, 0.0) && approx(uv.max.x, 1.0));
        assert!(approx((uv.min.y + uv.max.y) / 2.0, 0.5));
    }
}
