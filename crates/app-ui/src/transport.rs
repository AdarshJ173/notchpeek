//! Bottom transport: loaded-script indicator, Record/Stop, 3-2-1 toggle,
//! mastering progress, Open File / Open Folder, mono telemetry.

use crate::app::{RecState, StudioApp};

fn timecode(elapsed_secs: f32, fps: u32) -> String {
    let total = elapsed_secs.max(0.0);
    let m = (total / 60.0).floor() as u32;
    let s = (total % 60.0).floor() as u32;
    let f = ((total % 1.0) * fps as f32).floor() as u32;
    format!("{m:02}:{s:02}:{f:02}")
}

pub fn transport_ui(app: &mut StudioApp, ui: &mut egui::Ui) {
    egui::Panel::bottom("transport").show(ui, |ui| {
        ui.horizontal(|ui| {
            // Loaded-script indicator.
            if app.loaded_title.is_empty() {
                ui.small("no script loaded");
            } else {
                ui.small(egui::RichText::new(format!("● {}", app.loaded_title)).strong());
            }
            ui.separator();
            // Record / Stop.
            let recording = app.rec.recording();
            let label = if recording { "Stop" } else { "Record" };
            let btn = egui::Button::new(egui::RichText::new(label).strong().color(
                if recording { egui::Color32::WHITE } else { crate::theme::ACCENT_RED },
            ))
            .fill(if recording { crate::theme::ACCENT_RED } else { egui::Color32::TRANSPARENT });
            if ui.add(btn).clicked() {
                app.toggle_record();
            }
            ui.checkbox(&mut app.countdown_enabled, "3-2-1");
            // Elapsed timecode while recording.
            if let RecState::Recording { t0, paused, .. } = &app.rec {
                let el = t0.elapsed().as_secs_f32();
                let fps = app.cam_format.map(|f| f.fps).unwrap_or(30);
                let mut tc = egui::RichText::new(format!("{} · line {}", timecode(el, fps), app.take_line.max(1))).monospace();
                if *paused {
                    tc = tc.color(crate::theme::AMBER);
                }
                ui.small(tc);
                if *paused {
                    ui.small("paused");
                }
            }
            ui.separator();
            // Mastering progress / finished file actions.
            let mut open_file: Option<std::path::PathBuf> = None;
            let mut open_folder: Option<std::path::PathBuf> = None;
            if let Some(m) = &app.mastering {
                if let Some(done) = &m.finished_path {
                    ui.small(egui::RichText::new(format!("Master: {}", done.display())).monospace());
                    open_file = Some(done.clone());
                    open_folder = m.raw_path.parent().map(|p| p.to_path_buf());
                } else {
                    ui.spinner();
                    ui.small(egui::RichText::new(&m.out_label).monospace());
                    if ui.button("Cancel master").clicked() {
                        m.run.cancel();
                    }
                }
            } else if let Some(last) = app.last_finished.clone() {
                ui.small(egui::RichText::new(format!("Last: {}", last.display())).monospace());
                open_file = Some(last.clone());
                open_folder = last.parent().map(|p| p.to_path_buf());
            }
            if let Some(f) = open_file {
                if ui.button("Open File").clicked() {
                    StudioApp::open_with(&f);
                }
            }
            if let Some(d) = open_folder {
                if ui.button("Open Folder").clicked() {
                    StudioApp::open_with(&d);
                }
            }
            // Mono telemetry, right-aligned.
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let db = if app.dbfs.is_finite() { format!("{:.1} dBFS", app.dbfs) } else { "-- dBFS".to_string() };
                ui.small(egui::RichText::new(format!(
                    "{:.0} FPS · {} · -{:.0} LUFS · {}",
                    app.fps_ema,
                    db,
                    app.config.mastering.target_lufs.abs(),
                    if app.dark { "dark" } else { "light" },
                )).monospace());
            });
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timecode_formats_mm_ss_ff() {
        assert_eq!(timecode(0.0, 30), "00:00:00");
        assert_eq!(timecode(61.5, 30), "01:01:15");
        assert_eq!(timecode(3599.9, 25), "59:59:22");
    }
}
