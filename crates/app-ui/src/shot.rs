//! `--screenshot`: headless Swiss-grid visual check.
//!
//! Renders the REAL studio UI (same `scripts_ui` / `studio_ui` /
//! `transport_ui` functions the windowed app calls, same [`crate::theme`])
//! to an offscreen wgpu texture for Tab1 + Tab2 in light + dark, then saves
//! four PNGs (`<stem>_tab1_light.png`, …) via texture readback. The editor
//! holds in-memory sample text (never saved to the user's SQLite store) so
//! Tab 1 shows a realistic layout; Tab 2 shows the genuine no-camera state.

use std::path::PathBuf;

use crate::app::{StudioApp, Tab};

const SHOT_W: u32 = 1280;
const SHOT_H: u32 = 800;

/// In-memory editor filler for the Tab 1 shot (NOT saved anywhere).
const SAMPLE_TITLE: &str = "Lenspeak intro (visual check)";
const SAMPLE_BODY: &str = "Welcome to Lenspeak.\n\
    The native Rust voice-locked notch teleprompter.\n\
    It scrolls exactly as fast as you speak.\n\
    Holding on ad-libs, snapping back on restarts.\n\
    \n\
    Second paragraph for the visual check.\n\
    Short breath lines. No words lost.\n\
    Swiss grid. Hairlines. No gradients.";

/// Entry point for `--screenshot <path.png>`. Returns a process exit code.
pub fn run_screenshot(path_arg: &str) -> i32 {
    match screenshot_inner(path_arg) {
        Ok(paths) => {
            for p in &paths {
                println!("screenshot: {}", p.display());
            }
            println!("screenshot: PASS ({} files)", paths.len());
            0
        }
        Err(e) => {
            eprintln!("screenshot: FAIL: {e}");
            1
        }
    }
}

fn screenshot_inner(path_arg: &str) -> Result<Vec<PathBuf>, String> {
    let stem = path_arg.strip_suffix(".png").unwrap_or(path_arg);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("tokio runtime: {e}"))?;
    let instance = wgpu::Instance::new(
        wgpu::InstanceDescriptor::new_without_display_handle_from_env(),
    );
    let adapter = rt
        .block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("no usable GPU adapter: {e}"))?;
    eprintln!("screenshot: adapter {:?}", adapter.get_info().name);
    let (device, queue) = rt
        .block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("lenspeak shot"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            experimental_features: Default::default(),
            memory_hints: Default::default(),
            trace: Default::default(),
        }))
        .map_err(|e| format!("GPU device: {e}"))?;

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("lenspeak shot target"),
        size: wgpu::Extent3d {
            width: SHOT_W,
            height: SHOT_H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

    // Row pitch must be a multiple of 256 (1280*4 = 5120 = 20*256: exact).
    let row_pitch = wgsl_pad(SHOT_W * 4);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lenspeak shot readback"),
        size: (row_pitch as u64) * (SHOT_H as u64),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut out = Vec::new();
    for (tab, dark, suffix) in [
        (Tab::Scripts, false, "tab1_light"),
        (Tab::Scripts, true, "tab1_dark"),
        (Tab::Studio, false, "tab2_light"),
        (Tab::Studio, true, "tab2_dark"),
    ] {
        let mut app = StudioApp::new();
        app.tab = tab;
        app.dark = dark;
        // In-memory only: shows realistic Tab 1 layout without touching
        // the user's real SQLite store.
        app.editor_title = SAMPLE_TITLE.to_string();
        app.editor_body = SAMPLE_BODY.to_string();
        app.status_msg = "Visual check render (no camera, no take).".to_string();
        render_one(&device, &queue, &mut app, format, &view, &tex, &buf, row_pitch)?;
        let path = PathBuf::from(format!("{stem}_{suffix}.png"));
        save_png(&device, &buf, row_pitch, &path)?;
        out.push(path);
    }
    Ok(out)
}

fn wgsl_pad(bytes_per_row: u32) -> u32 {
    const ALIGN: u32 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    ((bytes_per_row + ALIGN - 1) / ALIGN) * ALIGN
}

/// Paint one full UI frame of `app` into the offscreen texture and copy it
/// to the readback buffer.
#[allow(clippy::too_many_arguments)]
fn render_one(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    app: &mut StudioApp,
    format: wgpu::TextureFormat,
    view: &wgpu::TextureView,
    tex: &wgpu::Texture,
    buf: &wgpu::Buffer,
    row_pitch: u32,
) -> Result<(), String> {
    let mut renderer = egui_wgpu::Renderer::new(
        device,
        format,
        egui_wgpu::RendererOptions {
            msaa_samples: 1,
            depth_stencil_format: None,
            dithering: false,
            predictable_texture_filtering: false,
        },
    );
    let ctx = egui::Context::default();
    crate::theme::apply(&ctx, app.dark);
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(SHOT_W as f32, SHOT_H as f32),
        )),
        ..Default::default()
    };
    // Same widget tree as the windowed Runner (top tab strip, bottom
    // transport, then the active tab). No pointer input is fed, so this is
    // the at-rest layout a user sees on launch.
    let mut full = ctx.run_ui(raw, |ui| {
        egui::Panel::top("tabs").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut app.tab, Tab::Scripts, "Scripts");
                ui.selectable_value(&mut app.tab, Tab::Studio, "Camera Studio");
                ui.separator();
                ui.small(if app.dark { "dark" } else { "light" });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.small(egui::RichText::new("LENSPEAK").monospace().strong());
                });
            });
        });
        crate::transport::transport_ui(app, ui);
        match app.tab {
            Tab::Scripts => crate::tabs::scripts::scripts_ui(app, ui),
            Tab::Studio => crate::tabs::studio::studio_ui(app, ui, device, queue),
        }
    });
    let mut delta = std::mem::take(&mut full.textures_delta);
    for (id, deltas) in delta.set.drain() {
        for d in deltas {
            renderer.update_texture(device, queue, id, &d);
        }
    }
    let paint_jobs = ctx.tessellate(full.shapes, 1.0);
    let screen_desc = egui_wgpu::ScreenDescriptor {
        size_in_pixels: [SHOT_W, SHOT_H],
        pixels_per_point: 1.0,
    };
    let bg = if app.dark {
        crate::theme::DARK_CANVAS
    } else {
        crate::theme::LIGHT_CANVAS
    };
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("lenspeak shot"),
    });
    let staging = renderer.update_buffers(device, queue, &mut encoder, &paint_jobs, &screen_desc);
    {
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("lenspeak shot pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: bg.r() as f64 / 255.0,
                        g: bg.g() as f64 / 255.0,
                        b: bg.b() as f64 / 255.0,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        renderer.render(&mut pass.forget_lifetime(), &paint_jobs, &screen_desc);
    }
    queue.submit(staging.into_iter().chain([encoder.finish()]));

    // Texture -> readback buffer, then free the frame's textures.
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("lenspeak shot copy"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row_pitch),
                rows_per_image: Some(SHOT_H),
            },
        },
        wgpu::Extent3d {
            width: SHOT_W,
            height: SHOT_H,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    for id in &delta.free {
        renderer.free_texture(id);
    }
    Ok(())
}

/// Block on the readback buffer, strip row padding, and write a PNG.
fn save_png(
    device: &wgpu::Device,
    buf: &wgpu::Buffer,
    row_pitch: u32,
    path: &std::path::Path,
) -> Result<(), String> {
    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: Some(std::time::Duration::from_secs(30)),
    });
    rx.recv_timeout(std::time::Duration::from_secs(35))
        .map_err(|e| format!("readback recv: {e}"))?
        .map_err(|e| format!("readback map: {e:?}"))?;
    let view = slice
        .get_mapped_range()
        .map_err(|e| format!("readback view: {e:?}"))?;
    let tight = (SHOT_W * 4) as usize;
    let pitch = row_pitch as usize;
    let mut rgba = Vec::with_capacity(tight * SHOT_H as usize);
    for row in 0..SHOT_H as usize {
        let start = row * pitch;
        rgba.extend_from_slice(&view[start..start + tight]);
    }
    drop(view);
    buf.unmap();

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut enc = png::Encoder::new(file, SHOT_W, SHOT_H);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(&rgba).map_err(|e| e.to_string())?;
    Ok(())
}
