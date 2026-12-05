//! Tab 1 — Scripts: 260px sidebar + editor + teleprompter actions.

use crate::app::StudioApp;

pub fn scripts_ui(app: &mut StudioApp, ui: &mut egui::Ui) {
    egui::Panel::left("scripts_side")
        .default_size(260.0)
        .resizable(false)
        .show(ui, |ui| {
            if ui.button("+ New Script").clicked() {
                app.new_script();
            }
            ui.add(
                egui::TextEdit::singleline(&mut app.search)
                    .hint_text("Search scripts…")
                    .desired_width(f32::INFINITY),
            );
            ui.separator();
            egui::ScrollArea::vertical().show(ui, |ui| {
                if app.scripts.is_empty() {
                    ui.small("No scripts yet — + New Script.");
                } else if app.filtered_scripts().is_empty() {
                    ui.small("No matches.");
                }
                let mut select: Option<String> = None;
                for s in app.filtered_scripts() {
                    let loaded = app.loaded_id.as_deref() == Some(s.id.as_str());
                    let words = s.word_count();
                    let secs = s.read_seconds();
                    let resp = ui.push_id(&s.id, |ui| {
                        ui.vertical(|ui| {
                            let mut title = egui::RichText::new(&s.title).strong();
                            if loaded {
                                title = title.color(crate::theme::ACCENT_RED);
                            }
                            if ui.selectable_label(app.selected_id.as_deref() == Some(&s.id), title).clicked() {
                                select = Some(s.id.clone());
                            }
                            ui.horizontal(|ui| {
                                ui.small(format!("{words} words · {:.0}s @145", secs));
                                if loaded {
                                    ui.small(egui::RichText::new("LOADED").color(crate::theme::ACCENT_RED).strong());
                                }
                            });
                        });
                    });
                    let _ = resp;
                }
                if let Some(id) = select {
                    app.select_script(&id);
                }
            });
        });

    egui::CentralPanel::default().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label("Title");
            ui.add(
                egui::TextEdit::singleline(&mut app.editor_title)
                    .hint_text("Script title")
                    .desired_width(320.0),
            );
        });
        let words = app.editor_body.split_whitespace().count();
        let secs = words as f32 / 145.0 * 60.0;
        ui.small(format!("{words} words · {:.0}s read @145 WPM", secs));
        egui::ScrollArea::vertical()
            .max_height(ui.available_height() - 64.0)
            .show(ui, |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut app.editor_body)
                        .hint_text("Paste your script here…")
                        .desired_width(f32::INFINITY)
                        .desired_rows(18),
                );
            });
        ui.horizontal(|ui| {
            if ui.button("Save").clicked() {
                app.save_editor();
            }
            if ui.button("Load into Notch").clicked() {
                app.load_into_notch();
            }
            if ui.button("Duplicate").clicked() {
                app.duplicate_selected();
            }
            if ui.button("Format for Teleprompter").clicked() {
                app.format_editor();
            }
            let confirm = app.delete_armed.is_some();
            if ui
                .button(if confirm { "Confirm delete?" } else { "Delete" })
                .clicked()
            {
                if confirm {
                    app.delete_selected();
                } else {
                    app.delete_armed = app.selected_id.clone();
                }
            }
            if confirm {
                ui.small("Click Delete again to confirm.");
            }
        });
    });
}
