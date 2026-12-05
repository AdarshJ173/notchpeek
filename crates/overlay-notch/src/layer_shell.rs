//! zwlr_layer_shell_v1 backend for wlroots/Hyprland compositors.
//!
//! Creates a real `Layer::Overlay` surface anchored `TOP`, `exclusive_zone 0`
//! (never reserves space), keyboard interactivity `None`, namespace
//! `lenspeak-notch`, rendered with the same [`PillRenderer`]/[`TextLayer`] as
//! the winit fallback. Input regions give true click-through outside the two
//! micro-chrome buttons (empty region + button rects in normal mode; full
//! input in calibration preview, where click-through is disabled).
//!
//! Any failure — no Wayland connection, protocol not advertised (GNOME),
//! bind error, GPU error — returns [`LayerExit::Unavailable`] and the owner
//! falls back to the winit window. This module NEVER panics.

use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender, TryRecvError};
use smithay_client_toolkit::compositor::{CompositorHandler, CompositorState, Region, Surface};
use smithay_client_toolkit::output::{OutputHandler, OutputInfo, OutputState};
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use smithay_client_toolkit::reexports::client::protocol::{wl_output, wl_seat, wl_surface};
use smithay_client_toolkit::reexports::client::{Connection, Proxy, QueueHandle};
use smithay_client_toolkit::registry::{ProvidesRegistryState, RegistryHandler, RegistryState};
use smithay_client_toolkit::seat::pointer::{PointerEvent, PointerEventKind, PointerHandler};
use smithay_client_toolkit::seat::{Capability, SeatHandler, SeatState};
use smithay_client_toolkit::shell::wlr_layer::{
    Anchor, KeyboardInteractivity, Layer, LayerShell, LayerShellHandler, LayerSurface,
    LayerSurfaceConfigure,
};

use crate::controls::NotchButton;
use crate::engine::{EngineEvent, NotchEngine};
use crate::gpu::shared_wgpu_instance;
use crate::renderer::{PillRenderer, TextLayer, acquire_frame, device_for_surface, present_frame};
use crate::windowing::{HYPRALAND_HINT, NOTCH_APP_ID, WindowCommand};

/// Outcome of [`run_layer_shell`].
#[derive(Debug)]
pub enum LayerExit {
    /// Compositor closed the layer surface.
    Closed,
    /// Owner asked us to stop.
    Stopped,
    /// Backend could not start here (GNOME, X11, headless, GPU failure…).
    /// The owner must use the winit fallback instead. Never a panic.
    Unavailable(String),
}

struct ShellState {
    registry: RegistryState,
    compositor: CompositorState,
    outputs: OutputState,
    seats: SeatState,
    layer_shell: LayerShell,
    output_size: Option<(i32, i32)>,
    pointer_pos: Option<(f64, f64)>,
    pointer_down: bool,
    closed: bool,
}

smithay_client_toolkit::delegate_dispatch2!(ShellState);
smithay_client_toolkit::delegate_registry!(ShellState);

impl ProvidesRegistryState for ShellState {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry
    }

    fn runtime_add_global(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: u32,
        _: &str,
        _: u32,
    ) {
    }

    fn runtime_remove_global(&mut self, _: &Connection, _: &QueueHandle<Self>, _: u32, _: &str) {}
}
impl RegistryHandler<ShellState> for ShellState {}

impl CompositorHandler for ShellState {
    fn scale_factor_changed(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_surface::WlSurface,
        _: i32,
    ) {
    }
    fn transform_changed(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_surface::WlSurface,
        _: wl_output::Transform,
    ) {
    }
    fn frame(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: u32) {}
    fn surface_enter(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_surface::WlSurface,
        _: &wl_output::WlOutput,
    ) {
    }
    fn surface_leave(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_surface::WlSurface,
        _: &wl_output::WlOutput,
    ) {
    }
}

impl OutputHandler for ShellState {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.outputs
    }
    fn new_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn update_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn output_destroyed(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: wl_output::WlOutput,
    ) {
    }
}

impl SeatHandler for ShellState {
    fn seat_state(&mut self) -> &mut SeatState {
        &mut self.seats
    }
    fn new_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat) {}
    fn new_capability(
        &mut self,
        _: &Connection,
        qh: &QueueHandle<Self>,
        seat: wl_seat::WlSeat,
        capability: Capability,
    ) {
        // Buttons need pointer clicks; keyboard is deliberately never bound
        // (KeyboardInteractivity::None).
        if capability == Capability::Pointer {
            if let Ok(pointer) = self.seats.get_pointer(qh, &seat) {
                let _ = pointer;
            }
        }
    }
    fn remove_capability(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: wl_seat::WlSeat,
        _: Capability,
    ) {
    }
    fn remove_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat) {}
}

impl PointerHandler for ShellState {
    fn pointer_frame(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &smithay_client_toolkit::reexports::client::protocol::wl_pointer::WlPointer,
        events: &[PointerEvent],
    ) {
        for ev in events {
            match ev.kind {
                PointerEventKind::Enter { .. } | PointerEventKind::Motion { .. } => {
                    self.pointer_pos = Some(ev.position);
                }
                PointerEventKind::Leave { .. } => {
                    self.pointer_pos = None;
                    self.pointer_down = false;
                }
                PointerEventKind::Press { button, .. } if button == BTN_LEFT => {
                    self.pointer_down = true;
                    self.pointer_pos = Some(ev.position);
                }
                PointerEventKind::Release { button, .. } if button == BTN_LEFT => {
                    self.pointer_down = false;
                }
                _ => {}
            }
        }
    }
}

/// Linux input.h BTN_LEFT.
const BTN_LEFT: u32 = 0x110;

impl LayerShellHandler for ShellState {
    fn closed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &LayerSurface) {
        self.closed = true;
    }
    fn configure(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        layer: &LayerSurface,
        configure: LayerSurfaceConfigure,
        _: u32,
    ) {
        // Honor a compositor-requested size (0 means "keep ours").
        let (w, h) = configure.new_size;
        if w > 0 && h > 0 {
            layer.set_size(w, h);
        }
    }
}

/// Run the layer-shell overlay on the current thread. See module docs: any
/// setup failure degrades to [`LayerExit::Unavailable`], never a panic.
pub fn run_layer_shell(
    mut engine: NotchEngine,
    commands: Receiver<WindowCommand>,
    events: Sender<EngineEvent>,
) -> LayerExit {
    let conn = match Connection::connect_to_env() {
        Ok(c) => c,
        Err(e) => return LayerExit::Unavailable(format!("no Wayland connection: {e}")),
    };
    let (globals, mut queue) = match registry_queue_init::<ShellState>(&conn) {
        Ok(gq) => gq,
        Err(e) => return LayerExit::Unavailable(format!("registry init failed: {e}")),
    };
    if !globals
        .contents()
        .with_list(|l| l.iter().any(|g| g.interface == "zwlr_layer_shell_v1"))
    {
        // GNOME/Mutter and other non-wlroots compositors land here.
        return LayerExit::Unavailable(
            "zwlr_layer_shell_v1 not advertised (Mutter/GNOME?). ".to_string() + HYPRALAND_HINT,
        );
    }
    let qh = queue.handle();
    let mut state = ShellState {
        registry: RegistryState::new(&globals),
        compositor: match CompositorState::bind(&globals, &qh) {
            Ok(c) => c,
            Err(e) => return LayerExit::Unavailable(format!("no wl_compositor: {e}")),
        },
        outputs: OutputState::new(&globals, &qh),
        seats: SeatState::new(&globals, &qh),
        layer_shell: match LayerShell::bind(&globals, &qh) {
            Ok(l) => l,
            Err(e) => return LayerExit::Unavailable(format!("layer-shell bind failed: {e}")),
        },
        output_size: None,
        pointer_pos: None,
        pointer_down: false,
        closed: false,
    };

    // Pick the first output's logical size for horizontal centering.
    let output = state.outputs.outputs().next();
    if let Some(ref o) = output {
        // Roundtrip once so OutputInfo is populated.
        let _ = queue.roundtrip(&mut state);
        if let Some(OutputInfo { logical_size: Some((w, _)), .. }) = state.outputs.info(o) {
            state.output_size = Some((w, 0));
        }
    }

    let wl_surface = state.compositor.create_surface(&qh);
    let geo = engine.config.geometry();
    let margin_left = state
        .output_size
        .map(|(w, _)| (w - geo.width as i32).max(0) / 2)
        .unwrap_or(0);
    let layer_surface = state.layer_shell.create_layer_surface(
        &qh,
        Surface::from(wl_surface.clone()),
        Layer::Overlay,
        Some(NOTCH_APP_ID.to_string()),
        output.as_ref(),
    );
    // Spec: Anchor::TOP, exclusive_zone 0, keyboard none, app_id lenspeak-notch.
    layer_surface.set_anchor(Anchor::TOP);
    layer_surface.set_exclusive_zone(0);
    layer_surface.set_keyboard_interactivity(KeyboardInteractivity::None);
    layer_surface.set_size(geo.width, geo.height);
    layer_surface.set_margin(0, 0, 0, margin_left);
    wl_surface.commit();
    let _ = queue.roundtrip(&mut state);

    // wgpu surface from the raw Wayland handles.
    let display_ptr = conn.display().id().as_ptr() as *mut std::ffi::c_void;
    let surface_ptr = wl_surface.id().as_ptr() as *mut std::ffi::c_void;
    if display_ptr.is_null() || surface_ptr.is_null() {
        return LayerExit::Unavailable("null Wayland handles for wgpu surface".to_string());
    }
    let instance = shared_wgpu_instance();
    // SAFETY: both pointers are live Wayland objects owned by `conn` /
    // `wl_surface`, which outlive the surface created below on this thread.
    let wgpu_surface = unsafe {
        use raw_window_handle::{RawDisplayHandle, RawWindowHandle, WaylandDisplayHandle, WaylandWindowHandle};
        use std::ptr::NonNull;
        let Some(display_nn) = NonNull::new(display_ptr) else {
            return LayerExit::Unavailable("null Wayland display handle".to_string());
        };
        let Some(surface_nn) = NonNull::new(surface_ptr) else {
            return LayerExit::Unavailable("null Wayland surface handle".to_string());
        };
        let raw_display = RawDisplayHandle::Wayland(WaylandDisplayHandle::new(display_nn));
        let raw_window = RawWindowHandle::Wayland(WaylandWindowHandle::new(surface_nn));
        match instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: Some(raw_display),
            raw_window_handle: raw_window,
        }) {
            Ok(s) => s,
            Err(e) => return LayerExit::Unavailable(format!("wgpu surface failed: {e}")),
        }
    };
    let (_adapter, device, queue_gpu, format) = device_for_surface(&instance, &wgpu_surface);
    wgpu_surface.configure(
        &device,
        &wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::default(),
            width: geo.width.max(1),
            height: geo.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: wgpu::CompositeAlphaMode::Auto,
            desired_maximum_frame_latency: 2,
            view_formats: vec![],
        },
    );
    let pill = PillRenderer::new(&device, format);
    let mut text = TextLayer::new(&device, &queue_gpu, format);
    let region = Region::new(&state.compositor).ok();

    let mut last = Instant::now();
    let mut last_click: Option<(f32, f32)> = None;
    loop {
        if state.closed {
            return LayerExit::Closed;
        }
        // Owner commands (non-blocking drain with a short sleep for frames).
        let mut stop = false;
        loop {
            match commands.try_recv() {
                Ok(WindowCommand::Engine(cmd)) => {
                    if matches!(cmd, crate::NotchCommand::Close) {
                        stop = true;
                    } else {
                        engine.apply_command(cmd);
                    }
                }
                Ok(WindowCommand::Stop) => stop = true,
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    stop = true;
                    break;
                }
            }
        }
        if stop {
            return LayerExit::Stopped;
        }
        let _ = queue.dispatch_pending(&mut state);

        // Pointer → hover + click routing (shared hit-testing).
        let cursor = state.pointer_pos.map(|(x, y)| (x as f32, y as f32));
        let now = Instant::now();
        let dt = now.duration_since(last).as_secs_f32().min(0.1);
        last = now;
        engine.update_hover(cursor, dt);
        if state.pointer_down {
            // Edge-trigger on press.
            if last_click != cursor {
                last_click = cursor;
                if let Some(pos) = cursor {
                    let hit = engine.controls().hit_test(pos.0, pos.1);
                    // Calibration disables click-through: capture everything.
                    if hit.is_some() || engine.calibration() {
                        if let Some(b) = hit {
                            if let Some(ev) = engine.press(b) {
                                let _ = events.send(ev);
                                if matches!(b, NotchButton::Close) {
                                    return LayerExit::Closed;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            last_click = None;
        }

        for ev in engine.update(dt) {
            let _ = events.send(ev);
        }

        // True click-through outside buttons: shrink the input region to the
        // two button rects (empty when idle); calibration gets full input.
        if let Some(ref r) = region {
            update_input_region(&wl_surface, r, &engine);
        }

        if engine.take_dirty() && engine.visible() {
            render_frame(&wgpu_surface, &device, &queue_gpu, &pill, &mut text, &engine);
            wl_surface.commit();
        }
        let _ = conn.flush();

        if engine.is_idle() {
            // No redraw loop when static & hidden: sleep until a command or a
            // Wayland event arrives.
            match commands.recv_timeout(Duration::from_millis(200)) {
                Ok(WindowCommand::Engine(cmd)) => {
                    if matches!(cmd, crate::NotchCommand::Close) {
                        return LayerExit::Stopped;
                    }
                    engine.apply_command(cmd);
                }
                Ok(WindowCommand::Stop) => return LayerExit::Stopped,
                Err(_) => {}
            }
        } else {
            std::thread::sleep(Duration::from_millis(16));
        }
    }
}

fn update_input_region(
    surface: &wl_surface::WlSurface,
    region: &Region,
    engine: &NotchEngine,
) {
    use crate::controls::BUTTON_SIZE;
    // Reset conservatively: regions accumulate, so rebuild each time by
    // subtracting the whole pill then adding back the button rects.
    let geo = engine.config.geometry();
    region.subtract(0, 0, geo.width as i32, geo.height as i32);
    if engine.calibration() {
        region.add(0, 0, geo.width as i32, geo.height as i32);
    } else {
        for b in [NotchButton::Close, NotchButton::Pause] {
            let (x, y, _, _) = engine.controls().rect(b);
            region.add(x as i32, y as i32, BUTTON_SIZE as i32, BUTTON_SIZE as i32);
        }
    }
    surface.set_input_region(Some(region.wl_region()));
}

fn render_frame(
    surface: &wgpu::Surface<'_>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pill: &PillRenderer,
    text: &mut TextLayer,
    engine: &NotchEngine,
) {
    let geo = engine.config.geometry();
    let Some(frame) = acquire_frame(surface) else {
        return;
    };
    let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
    pill.set_uniforms(queue, &engine.uniforms());
    let items = engine.text_items();
    text.prepare(device, queue, geo.width, geo.height, &items);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("notch frame"),
    });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("notch pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pill.draw(&mut pass);
        let _ = text.render(&mut pass);
    }
    present_frame(queue, frame, encoder);
}
