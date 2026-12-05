//! Collapsible 320px inspector: the 4 accordions from the spec.

use core_state::config::{Bokeh, GlowColor, ScrollEngine};

use crate::app::StudioApp;

/// Marker to keep the module linked from studio.rs even when the viewport
/// has no texture yet (used there for a size hint).
pub const KEEP: bool = true;

pub fn show_right_panel(
    app: &mut StudioApp,
    ui: &mut egui::Ui,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) {
    egui::Panel::right("inspector")
        .default_size(320.0)
        .resizable(false)
        .show(ui, |ui| {
            ui.heading("Inspector");
            ui.separator();
            egui::ScrollArea::vertical().show(ui, |ui| {
                accordion_notch(app, ui);
                accordion_camera(app, ui);
                accordion_look(app, ui, device, queue);
                accordion_mastering(app, ui);
            });
        });
}

fn accordion_notch(app: &mut StudioApp, ui: &mut egui::Ui) {
    egui::CollapsingHeader::new("Notch Positioning & Teleprompter")
        .default_open(true)
        .show(ui, |ui| {
            let mut calib = app.calib_preview;
            if ui.checkbox(&mut calib, "Live Calibration Preview").changed() {
                app.set_calibration(calib);
            }
            let n = &mut app.config.notch;
            let mut touched = false;
            touched |= ui
                .add(egui::Slider::new(&mut n.x_offset, -400..=400).text("X offset"))
                .changed();
            touched |= ui
                .add(egui::Slider::new(&mut n.y_offset, -100..=300).text("Y offset"))
                .changed();
            touched |= ui
                .add(egui::Slider::new(&mut n.width, 300..=460).text("Width"))
                .changed();
            touched |= ui
                .add(egui::Slider::new(&mut n.height, 60..=300).text("Height"))
                .changed();
            touched |= ui
                .add(egui::Slider::new(&mut n.font_size, 12.0..=40.0).text("Font size"))
                .changed();
            touched |= ui
                .add(egui::Slider::new(&mut n.line_spacing, 1.0..=2.2).text("Line spacing"))
                .changed();
            let glow_label = match n.glow {
                GlowColor::Amber => "Amber",
                GlowColor::Blue => "Blue",
                GlowColor::Off => "Off",
            };
            egui::ComboBox::from_label("Glow color")
                .selected_text(glow_label)
                .show_ui(ui, |ui| {
                    touched |= ui.selectable_value(&mut n.glow, GlowColor::Amber, "Amber").changed();
                    touched |= ui.selectable_value(&mut n.glow, GlowColor::Blue, "Blue").changed();
                    touched |= ui.selectable_value(&mut n.glow, GlowColor::Off, "Off").changed();
                });
            let engine_label = match n.scroll_engine {
                ScrollEngine::VoiceLockedAsr => "Voice-Locked ASR",
                ScrollEngine::VoiceEnergyRms => "Voice-Energy RMS",
                ScrollEngine::ManualWpm => "Manual WPM",
            };
            egui::ComboBox::from_label("Scroll engine")
                .selected_text(engine_label)
                .show_ui(ui, |ui| {
                    touched |= ui
                        .selectable_value(&mut n.scroll_engine, ScrollEngine::VoiceLockedAsr, "Voice-Locked ASR")
                        .changed();
                    touched |= ui
                        .selectable_value(&mut n.scroll_engine, ScrollEngine::VoiceEnergyRms, "Voice-Energy RMS")
                        .changed();
                    touched |= ui.selectable_value(&mut n.scroll_engine, ScrollEngine::ManualWpm, "Manual WPM").changed();
                });
            touched |= ui
                .add(egui::Slider::new(&mut n.manual_wpm, 40.0..=400.0).text("Speed (WPM)"))
                .changed();
            if touched {
                app.push_notch_config();
                app.forward_engine();
                app.mark_dirty();
            }
        });
}

fn accordion_camera(app: &mut StudioApp, ui: &mut egui::Ui) {
    egui::CollapsingHeader::new("Camera Hardware (UVC)")
        .default_open(true)
        .show(ui, |ui| {
            if app.camera_names.is_empty() {
                ui.small("No cameras visible.");
            } else {
                let mut idx = app.camera_index.min(app.camera_names.len().saturating_sub(1));
                ui.small("Device");
                egui::ComboBox::from_id_salt("uvc_device")
                    .width(ui.available_width())
                    .selected_text(app.camera_names.get(idx).map(String::as_str).unwrap_or("?"))
                    .show_ui(ui, |ui| {
                        for (i, name) in app.camera_names.iter().enumerate() {
                            ui.selectable_value(&mut idx, i, name);
                        }
                    });
                if idx != app.camera_index {
                    app.camera_index = idx;
                    app.config.uvc.device_index = idx as u32;
                    app.mark_dirty();
                    app.refresh_uvc();
                    app.start_camera();
                }
            }
            // Resolution / fps from enumerated formats (deduplicated).
            let mut sizes: Vec<(u32, u32)> = app.formats.iter().map(|f| (f.width, f.height)).collect();
            sizes.sort_unstable();
            sizes.dedup();
            if !sizes.is_empty() {
                let cur = format!("{}x{}", app.want_width, app.want_height);
                let mut picked = (app.want_width, app.want_height);
                egui::ComboBox::from_label("Resolution")
                    .selected_text(cur)
                    .show_ui(ui, |ui| {
                        for s in &sizes {
                            ui.selectable_value(&mut picked, *s, format!("{}x{}", s.0, s.1));
                        }
                    });
                let mut fps_opts: Vec<u32> = app
                    .formats
                    .iter()
                    .filter(|f| f.width == picked.0 && f.height == picked.1)
                    .map(|f| f.fps)
                    .collect();
                fps_opts.sort_unstable();
                fps_opts.dedup();
                let mut fps = app.want_fps;
                if !fps_opts.is_empty() && !fps_opts.contains(&fps) {
                    fps = fps_opts[fps_opts.len() / 2];
                }
                egui::ComboBox::from_label("FPS")
                    .selected_text(format!("{fps}"))
                    .show_ui(ui, |ui| {
                        for f in &fps_opts {
                            ui.selectable_value(&mut fps, *f, format!("{f}"));
                        }
                    });
                if picked != (app.want_width, app.want_height) || fps != app.want_fps {
                    app.want_width = picked.0;
                    app.want_height = picked.1;
                    app.want_fps = fps;
                    app.config.uvc.width = picked.0;
                    app.config.uvc.height = picked.1;
                    app.config.uvc.fps = fps;
                    app.mark_dirty();
                    app.start_camera();
                }
            }
            ui.separator();
            let u = &mut app.config.uvc;
            let mut apply = false;
            apply |= ui.checkbox(&mut u.lock_auto_exposure, "Lock auto exposure (manual)").changed();
            if u.lock_auto_exposure {
                apply |= ui.add(egui::Slider::new(&mut u.exposure_absolute, 1..=10000).text("Exposure")).changed();
            }
            apply |= ui.checkbox(&mut u.lock_auto_white_balance, "Lock auto white balance").changed();
            if u.lock_auto_white_balance {
                let mut wb = u.white_balance_kelvin;
                if ui.add(egui::Slider::new(&mut wb, 2800..=6500).text("WB Kelvin")).changed() {
                    u.white_balance_kelvin = wb;
                    apply = true;
                }
            }
            apply |= ui.add(egui::Slider::new(&mut u.sharpness, 0..=100).text("Sharpness (spec 0)")).changed();
            if apply {
                app.apply_uvc();
            }
            if ui.button("Apply spec defaults").clicked() {
                app.config.uvc.sharpness = 0;
                app.config.uvc.lock_auto_exposure = false;
                app.config.uvc.lock_auto_white_balance = false;
                app.apply_uvc();
            }
            if let Some(e) = app.uvc_error.clone() {
                ui.small(egui::RichText::new(format!("UVC: {e}")).color(crate::theme::ACCENT_RED));
            }
        });
}

fn accordion_look(
    app: &mut StudioApp,
    ui: &mut egui::Ui,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) {
    egui::CollapsingHeader::new("Cinema Look & Lighting")
        .default_open(false)
        .show(ui, |ui| {
            if ui.checkbox(&mut app.keylight_on, "Screen Fill Key-Light (#FFF4E4)").changed() {
                app.mark_dirty();
            }
            if app.keylight_on
                && ui
                    .add(egui::Slider::new(&mut app.config.look.screen_fill_brightness, 0.0..=1.0).text("Brightness"))
                    .changed()
            {
                app.mark_dirty();
            }
            ui.separator();
            // LUT selector incl. custom .cube loader.
            let current = app.lut_display();
            let mut lut_changed = false;
            egui::ComboBox::from_label("LUT")
                .selected_text(current)
                .show_ui(ui, |ui| {
                    for name in StudioApp::lut_names() {
                        if ui.selectable_value(&mut app.lut_name, name.to_string(), name).changed() {
                            app.custom_lut_path = None;
                            lut_changed = true;
                        }
                    }
                    if ui.selectable_label(app.lut_name == "__custom__", "Custom .cube…").clicked() {
                        app.pick_custom_lut();
                        lut_changed = true;
                        ui.close();
                    }
                });
            if lut_changed {
                app.config.look.lut_name = app.lut_name.clone();
                app.mark_dirty();
                app.apply_lut(device, queue);
            }
            if let Some(e) = app.lut_error.clone() {
                ui.small(egui::RichText::new(e).color(crate::theme::ACCENT_RED));
            }
            let bokeh_label = match app.config.look.bokeh {
                Bokeh::Off => "Off",
                Bokeh::F28 => "f/2.8",
                Bokeh::F18 => "f/1.8",
                Bokeh::F14 => "f/1.4",
            };
            egui::ComboBox::from_label("Bokeh")
                .selected_text(bokeh_label)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut app.config.look.bokeh, Bokeh::Off, "Off");
                    ui.selectable_value(&mut app.config.look.bokeh, Bokeh::F28, "f/2.8");
                    ui.selectable_value(&mut app.config.look.bokeh, Bokeh::F18, "f/1.8");
                    ui.selectable_value(&mut app.config.look.bokeh, Bokeh::F14, "f/1.4");
                });
            if ui
                .add(egui::Slider::new(&mut app.config.look.face_detail_recovery, 0.0..=0.35).text("Face Detail Recovery (≤35%)"))
                .changed()
            {
                app.mark_dirty();
            }
            if ui
                .add(egui::Slider::new(&mut app.config.look.film_grain, 0.0..=0.05).text("Film Grain (0–5%)"))
                .changed()
            {
                app.mark_dirty();
            }
            // Live grade controls (preview GPU path).
            ui.separator();
            ui.small("Live grade (preview):");
            if ui.add(egui::Slider::new(&mut app.exposure, 0.25..=4.0).text("Exposure")).changed() {
                app.grade.exposure = app.exposure;
            }
            if ui
                .add(egui::Slider::new(&mut app.temperature_kelvin, 2800.0..=7500.0).text("Temp K"))
                .changed()
            {
                app.grade.temperature_kelvin = app.temperature_kelvin;
            }
        });
}

fn accordion_mastering(app: &mut StudioApp, ui: &mut egui::Ui) {
    egui::CollapsingHeader::new("Mastering & Output")
        .default_open(false)
        .show(ui, |ui| {
            if ui.checkbox(&mut app.config.mastering.cinema_post_pass, "Cinema Post-Pass (else Instant Live)").changed() {
                app.mark_dirty();
            }
            if ui.checkbox(&mut app.config.mastering.super_res_2x, "Super-Res 2x (SPAN/Real-ESRGAN)").changed() {
                app.mark_dirty();
            }
            if ui.checkbox(&mut app.config.mastering.audio_mastering, "Audio Mastering (DeepFilterNet3 → -14 LUFS)").changed() {
                app.mark_dirty();
            }
            if ui
                .add(egui::Slider::new(&mut app.config.mastering.target_lufs, -24.0..=-8.0).text("Target LUFS"))
                .changed()
            {
                app.mark_dirty();
            }
            ui.horizontal(|ui| {
                ui.small(format!("Out: {}", app.config.mastering.output_dir.display()));
                if ui.button("Change…").clicked() {
                    let out = std::process::Command::new("zenity")
                        .args(["--file-selection", "--directory"])
                        .output();
                    if let Ok(o) = out {
                        if o.status.success() {
                            let p = String::from_utf8_lossy(&o.stdout).trim().to_string();
                            if !p.is_empty() {
                                app.config.mastering.output_dir = p.into();
                                app.mark_dirty();
                            }
                        }
                    }
                }
            });
            if ui.button("Model Manager…").clicked() {
                app.show_models = true;
            }
            models_window(app, ui);
        });
}

fn models_window(app: &mut StudioApp, ui: &mut egui::Ui) {
    if !app.show_models {
        return;
    }
    let mut open = true;
    let ctx = ui.ctx().clone();
    egui::Window::new("Model Manager")
        .open(&mut open)
        .resizable(true)
        .show(&ctx, |ui| {
            models_body(app, ui);
        });
    if !open {
        app.show_models = false;
    }
}

/// Model drawer content: real sizes/status + download + progress.
pub fn models_body(app: &mut StudioApp, ui: &mut egui::Ui) {
    ui.small("ONNX models live outside the repo (<data_dir>/lenspeak/models).");
    ui.small("Everything works with zero models; AI stages degrade gracefully.");
    ui.separator();
    let mut want_dl: Option<&'static str> = None;
    for entry in app.registry.entries() {
        let ready = app.registry.is_ready(entry.name);
        let size = entry.size_bytes.map(|b| format!("{:.1} MB", b as f64 / 1_048_576.0)).unwrap_or_else(|| "?".to_string());
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(entry.name).monospace());
            ui.small(format!("{} · {size}", entry.stage));
            if ready {
                ui.small(egui::RichText::new("ready").color(egui::Color32::DARK_GREEN));
            } else if app.dl_active.contains(entry.name) {
                if let Some((got, total)) = app.dl_progress.get(entry.name) {
                    let frac = total.map(|t| *got as f32 / t.max(1) as f32).unwrap_or(0.0);
                    ui.add(egui::ProgressBar::new(frac).desired_width(120.0));
                    ui.small(format!("{:.1}/{:.1} MB", *got as f64 / 1_048_576.0, total.unwrap_or(0) as f64 / 1_048_576.0));
                } else {
                    ui.spinner();
                }
            } else if ui.button("Download").clicked() {
                // Find the 'static entry name for the downloader thread.
                want_dl = app.registry.entries().iter().find(|e| e.name == entry.name).map(|e| e.name);
            }
        });
    }
    if let Some(name) = want_dl {
        app.download_model(name);
    }
}
