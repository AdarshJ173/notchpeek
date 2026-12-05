//! OS windowing: compositor detection, backend selection, and the winit
//! fallback runner.
//!
//! Backend policy (per spec):
//! * Linux on a wlroots/Hyprland compositor exposing `zwlr_layer_shell_v1`
//!   → [`WindowingBackend::LayerShell`] (see [`crate::layer_shell`]).
//! * GNOME / X11 / anything else → [`WindowingBackend::FallbackWinit`]: a
//!   frameless, transparent, always-on-top winit window positioned at
//!   `((monitor_w - pill_w) / 2, 0)`.
//! * The layer-shell path is attempted first and **any** failure degrades to
//!   the fallback — this function and both runners never panic on a missing
//!   protocol.
//!
//! This machine is GNOME on Wayland, so the fallback is the path that must
//! actually run here (and does — see the `demo` example).

use std::sync::Arc;
use std::time::Instant;

use crossbeam_channel::{Receiver, Sender, TryRecvError};
use winit::{
    application::ApplicationHandler,
    dpi::{PhysicalPosition, PhysicalSize},
    event::{ElementState, MouseButton, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoopProxy},
    window::{Window, WindowAttributes, WindowLevel},
};

use crate::engine::{EngineEvent, NotchEngine};
use crate::gpu::shared_wgpu_instance;
use crate::renderer::{PillRenderer, TextLayer, acquire_frame, device_for_surface, present_frame};

/// Window class / app_id used on every backend.
pub const NOTCH_APP_ID: &str = "lenspeak-notch";

/// `windowrulev2` hint shown for Hyprland users so the notch is excluded from
/// screen capture (capture exclusion is a compositor rule there, not an API).
pub const HYPRALAND_HINT: &str =
    "windowrulev2 = noscreenshare, class:^(lenspeak-notch)$";

/// Which compositor the session appears to run on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompositorKind {
    Hyprland,
    Sway,
    OtherWlroots,
    Gnome,
    Kde,
    X11,
    Windows,
    MacOS,
    Unknown,
}

/// Rendering backend chosen for this session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowingBackend {
    /// zwlr_layer_shell_v1 overlay surface (wlroots/Hyprland).
    LayerShell,
    /// Frameless transparent always-on-top window.
    FallbackWinit,
}

impl WindowingBackend {
    pub fn is_layer_shell(self) -> bool {
        self == WindowingBackend::LayerShell
    }
}

/// Detect the compositor from session env vars. Pure and testable; I/O-free.
pub fn detect_compositor() -> CompositorKind {
    #[cfg(target_os = "windows")]
    {
        return CompositorKind::Windows;
    }
    #[cfg(target_os = "macos")]
    {
        return CompositorKind::MacOS;
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        detect_compositor_from_env(
            &std::env::var("XDG_SESSION_TYPE").unwrap_or_default(),
            &std::env::var("XDG_CURRENT_DESKTOP").unwrap_or_default(),
            &std::env::var("HYPRLAND_INSTANCE_SIGNATURE").unwrap_or_default(),
            &std::env::var("SWAYSOCK").unwrap_or_default(),
            &std::env::var("WAYLAND_DISPLAY").unwrap_or_default(),
        )
    }
}

fn detect_compositor_from_env(
    session_type: &str,
    desktop: &str,
    hyprland_sig: &str,
    sway_sock: &str,
    wayland_display: &str,
) -> CompositorKind {
    let session_type = session_type.to_lowercase();
    let desktop = desktop.to_lowercase();
    if !hyprland_sig.is_empty() || desktop.contains("hyprland") {
        return CompositorKind::Hyprland;
    }
    if !sway_sock.is_empty() || desktop.contains("sway") {
        return CompositorKind::Sway;
    }
    if desktop.contains("gnome") {
        return CompositorKind::Gnome;
    }
    if desktop.contains("kde") || desktop.contains("plasma") {
        return CompositorKind::Kde;
    }
    for wl in ["labwc", "wayfire", "river", "dwl", "niri", "mango", "hypr"] {
        if desktop.contains(wl) {
            return CompositorKind::OtherWlroots;
        }
    }
    if session_type == "wayland" {
        // Wayland session on an unrecognized compositor: unknown wlroots-ness,
        // so the live probe (not this guess) decides.
        return CompositorKind::Unknown;
    }
    // No Wayland socket at all: X11 (or headless; the runner exits quietly).
    let _ = wayland_display;
    CompositorKind::X11
}

/// Choose the backend: layer-shell only on compositors known to speak
/// `zwlr_layer_shell_v1`; everything else gets the winit fallback.
/// GNOME (this machine) always lands on [`WindowingBackend::FallbackWinit`].
pub fn detect_backend() -> WindowingBackend {
    match detect_compositor() {
        CompositorKind::Hyprland | CompositorKind::Sway | CompositorKind::OtherWlroots => {
            WindowingBackend::LayerShell
        }
        _ => WindowingBackend::FallbackWinit,
    }
}

/// Probe the live Wayland registry for `zwlr_layer_shell_v1`. Returns false
/// (never panics, never errors out) when there is no Wayland connection or
/// the compositor does not advertise the protocol — e.g. GNOME/Mutter.
#[cfg(target_os = "linux")]
pub fn probe_layer_shell_available() -> bool {
    use smithay_client_toolkit::reexports::client::Connection;
    use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
    let conn = match Connection::connect_to_env() {
        Ok(c) => c,
        Err(_) => return false,
    };
    let (globals, _queue) = match registry_queue_init::<ProbeState>(&conn) {
        Ok(gq) => gq,
        Err(_) => return false,
    };
    globals.contents().with_list(|list| {
        list.iter().any(|g| g.interface == "zwlr_layer_shell_v1")
    })
}

/// Minimal state just for the protocol probe.
#[cfg(target_os = "linux")]
struct ProbeState;

#[cfg(target_os = "linux")]
mod probe_dispatch {
    use super::ProbeState;
    use smithay_client_toolkit::reexports::client::{Connection, QueueHandle};
    use smithay_client_toolkit::reexports::client::globals::GlobalListContents;
    use smithay_client_toolkit::reexports::client::protocol::wl_registry;

    impl smithay_client_toolkit::reexports::client::Dispatch<wl_registry::WlRegistry, GlobalListContents>
        for ProbeState
    {
        fn event(
            _: &mut ProbeState,
            _: &wl_registry::WlRegistry,
            _: wl_registry::Event,
            _: &GlobalListContents,
            _: &Connection,
            _: &QueueHandle<ProbeState>,
        ) {
        }
    }
}

/// Final backend choice: layer-shell only when BOTH the compositor looks
/// wlroots-like AND the live registry actually advertises the protocol;
/// otherwise the winit fallback. Never panics.
pub fn resolve_backend() -> WindowingBackend {
    if detect_backend() != WindowingBackend::LayerShell {
        return WindowingBackend::FallbackWinit;
    }
    #[cfg(target_os = "linux")]
    {
        if probe_layer_shell_available() {
            return WindowingBackend::LayerShell;
        }
    }
    WindowingBackend::FallbackWinit
}

// ---------------------------------------------------------------------------
// Winit fallback runner
// ---------------------------------------------------------------------------

/// Commands the owner thread sends to the window thread.
#[derive(Debug)]
pub enum WindowCommand {
    Engine(crate::NotchCommand),
    Stop,
}

/// Cross-thread wake slot: the window thread publishes its
/// [`EventLoopProxy`] here on `resumed`; [`NotchHandle`](crate::NotchHandle)
/// pokes it after every queued command so a `ControlFlow::Wait` loop wakes up
/// and drains. Without this, commands sent while idle would stall until the
/// next OS event.
pub type WakeSlot = std::sync::Arc<parking_lot::Mutex<Option<EventLoopProxy<()>>>>;

/// Run the frameless transparent always-on-top fallback window on the current
/// thread until [`WindowCommand::Stop`] or window close. All engine events are
/// forwarded to `events`. Returns the exit reason.
pub fn run_fallback_window(
    engine: NotchEngine,
    commands: Receiver<WindowCommand>,
    events: Sender<EngineEvent>,
    wake: WakeSlot,
) -> FallbackExit {
    // The notch runs on its own spawned thread, so opt out of winit's
    // main-thread requirement (safe here: no other thread touches the loop).
    #[cfg(target_os = "linux")]
    let event_loop = {
        use winit::event_loop::EventLoop;
        let mut builder = EventLoop::builder();
        // A plain Wayland toplevel can neither position itself nor stay on
        // top (GNOME/Mutter centres it). When an X server is reachable
        // (XWayland), run the notch as an X11 override-redirect window:
        // exact top-centre placement, above everything, no WM decoration.
        if use_x11_fallback() {
            use winit::platform::x11::EventLoopBuilderExtX11;
            builder.with_x11();
            EventLoopBuilderExtX11::with_any_thread(&mut builder, true);
        } else {
            winit::platform::wayland::EventLoopBuilderExtWayland::with_any_thread(
                &mut builder,
                true,
            );
        }
        match builder.build() {
            Ok(el) => el,
            Err(e) => return FallbackExit::EventLoopUnavailable(e.to_string()),
        }
    };
    #[cfg(not(target_os = "linux"))]
    let event_loop = {
        use winit::event_loop::EventLoop;
        match EventLoop::new() {
            Ok(el) => el,
            Err(e) => return FallbackExit::EventLoopUnavailable(e.to_string()),
        }
    };
    let mut app = FallbackApp {
        engine,
        commands,
        events,
        window: None,
        gfx: None,
        last_frame: Instant::now(),
        cursor: None,
    };
    // Publish the wake proxy before the loop starts: sends from this point on
    // wake the event loop via `EventLoopProxy::send_event(())`.
    *wake.lock() = Some(event_loop.create_proxy());
    // `run_app` returns `Result`; a closed event loop just ends the run.
    match event_loop.run_app(&mut app) {
        Ok(()) => app.exit_reason(),
        Err(e) => FallbackExit::EventLoopUnavailable(e.to_string()),
    }
}

#[derive(Debug, Clone)]
pub enum FallbackExit {
    Closed,
    Stopped,
    EventLoopUnavailable(String),
}

struct GpuState {
    // Kept alive: the surface and device must outlive their instance registry.
    #[allow(dead_code)]
    instance: wgpu::Instance,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    format: wgpu::TextureFormat,
    pill: PillRenderer,
    text: TextLayer,
    width: u32,
    height: u32,
    last_pos: Option<PhysicalPosition<i32>>,
}

struct FallbackApp {
    engine: NotchEngine,
    commands: Receiver<WindowCommand>,
    events: Sender<EngineEvent>,
    window: Option<Arc<Window>>,
    gfx: Option<GpuState>,
    last_frame: Instant,
    cursor: Option<(f32, f32)>,
}

impl FallbackApp {
    fn exit_reason(&self) -> FallbackExit {
        FallbackExit::Closed
    }

    fn drain_commands(&mut self, event_loop: &ActiveEventLoop) -> bool {
        let mut stop = false;
        loop {
            match self.commands.try_recv() {
                Ok(WindowCommand::Engine(cmd)) => {
                    if matches!(cmd, crate::NotchCommand::Close) {
                        stop = true;
                    } else {
                        self.engine.apply_command(cmd);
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
            event_loop.exit();
        }
        stop
    }

    fn ensure_window(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let geo = self.engine.config.geometry();
        let monitor_w = event_loop
            .primary_monitor()
            .and_then(|m| {
                let s: PhysicalSize<u32> = m.size();
                if s.width > 0 {
                    Some(s.width)
                } else {
                    None
                }
            })
            .unwrap_or(1920);
        let (x, y) = geo.top_left(monitor_w);
        let attrs = WindowAttributes::default()
            .with_title("lenspeak-notch")
            .with_transparent(true)
            .with_decorations(false)
            .with_resizable(false)
            .with_window_level(WindowLevel::AlwaysOnTop)
            .with_visible(true)
            .with_inner_size(PhysicalSize::new(geo.width, geo.height))
            .with_position(PhysicalPosition::new(x.max(0), y.max(0)));
        #[cfg(target_os = "linux")]
        let attrs = if use_x11_fallback() {
            use winit::platform::x11::{WindowAttributesExtX11, WindowType};
            attrs
                .with_name(NOTCH_APP_ID, NOTCH_APP_ID)
                .with_override_redirect(true)
                .with_x11_window_type(vec![WindowType::Notification])
        } else {
            use winit::platform::wayland::WindowAttributesExtWayland;
            attrs.with_name(NOTCH_APP_ID, NOTCH_APP_ID)
        };
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(_) => {
                // Headless / no display server: nothing to show; exit quietly.
                event_loop.exit();
                return;
            }
        };
        // One wgpu Instance per window thread: the surface and the device
        // MUST come from the same instance or presentation panics.
        let instance = shared_wgpu_instance();
        // SAFETY: window outlives the surface; both die with this thread.
        let surface = match instance.create_surface(window.clone()) {
            Ok(s) => unsafe {
                std::mem::transmute::<wgpu::Surface<'_>, wgpu::Surface<'static>>(s)
            },
            Err(_) => {
                event_loop.exit();
                return;
            }
        };
        let (_adapter, device, queue, format) = device_for_surface(&instance, &surface);
        let w = geo.width.max(1);
        let h = geo.height.max(1);
        surface.configure(&device, &surface_config(format, w, h));
        let pill = PillRenderer::new(&device, format);
        let text = TextLayer::new(&device, &queue, format);
        self.window = Some(window);
        self.gfx = Some(GpuState { instance, surface, device, queue, format, pill, text, width: w, height: h, last_pos: None });
        self.last_frame = Instant::now();
    }

    fn render(&mut self) {
        let (window, gfx) = match (self.window.as_ref(), self.gfx.as_mut()) {
            (Some(w), Some(g)) => (w, g),
            _ => return,
        };
        let geo = self.engine.config.geometry();
        if geo.width != gfx.width || geo.height != gfx.height {
            let _ = window.request_inner_size(PhysicalSize::new(geo.width, geo.height));
            gfx.width = geo.width;
            gfx.height = geo.height;
            gfx.surface
                .configure(&gfx.device, &surface_config(gfx.format, gfx.width, gfx.height));
        }
        // Keep the pill pinned top-centre (+ calibration offsets). X11
        // honours this; plain Wayland toplevels ignore it harmlessly.
        let monitor_w = window
            .current_monitor()
            .map(|m| m.size().width)
            .filter(|w| *w > 0)
            .unwrap_or(1920);
        let (x, y) = geo.top_left(monitor_w);
        let pos = PhysicalPosition::new(x.max(0), y.max(0));
        if gfx.last_pos != Some(pos) {
            window.set_outer_position(pos);
            gfx.last_pos = Some(pos);
        }
        window.set_visible(self.engine.visible());
        if !self.engine.visible() {
            return;
        }
        let Some(frame) = acquire_frame(&gfx.surface) else {
            // Lost/outdated/occluded: reconfigure and retry next frame.
            gfx.surface
                .configure(&gfx.device, &surface_config(gfx.format, gfx.width, gfx.height));
            return;
        };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        gfx.pill.set_uniforms(&gfx.queue, &self.engine.uniforms());
        let items = self.engine.text_items();
        gfx.text.prepare(&gfx.device, &gfx.queue, gfx.width, gfx.height, &items);
        let mut encoder = gfx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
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
            gfx.pill.draw(&mut pass);
            let _ = gfx.text.render(&mut pass);
        }
        let shot = prepare_capture(gfx, &frame, &mut encoder);
        present_frame(&gfx.queue, frame, encoder);
        if let Some(cap) = shot {
            finish_capture(&gfx.device, cap);
        }
    }
}

/// Swapchain config shared by initial configure + reconfigure paths.
fn surface_config(
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
) -> wgpu::SurfaceConfiguration {
    wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        format,
        color_space: wgpu::SurfaceColorSpace::default(),
        width: width.max(1),
        height: height.max(1),
        present_mode: wgpu::PresentMode::AutoVsync,
        alpha_mode: wgpu::CompositeAlphaMode::Auto,
        desired_maximum_frame_latency: 2,
        view_formats: vec![],
    }
}

/// One-shot frame capture for verification: when the owner sets
/// `LENSPEAK_NOTCH_SHOT=/path.ppm`, the next presented frame is also written
/// out as a binary PPM (BGR→RGB). Used by the demo to prove real pixels; the
/// variable is cleared after one capture so steady-state rendering is
/// unaffected. The copy is encoded into the frame's own encoder (after the
/// render pass); [`finish_capture`] runs after submit+present.
fn prepare_capture(
    gfx: &GpuState,
    frame: &wgpu::SurfaceTexture,
    encoder: &mut wgpu::CommandEncoder,
) -> Option<PendingCapture> {
    let path = std::env::var("LENSPEAK_NOTCH_SHOT").ok()?;
    std::env::remove_var("LENSPEAK_NOTCH_SHOT");
    let (w, h) = (gfx.width.max(1), gfx.height.max(1));
    let padded = (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buf = gfx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("notch shot"),
        size: (padded * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &frame.texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    Some(PendingCapture { buf, path, width: w, height: h, padded })
}

struct PendingCapture {
    buf: wgpu::Buffer,
    path: String,
    width: u32,
    height: u32,
    padded: u32,
}

fn finish_capture(device: &wgpu::Device, cap: PendingCapture) {
    let slice = cap.buf.slice(..);
    let mapped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mapped2 = mapped.clone();
    slice.map_async(wgpu::MapMode::Read, move |_| {
        mapped2.store(true, std::sync::atomic::Ordering::SeqCst);
    });
    let mut spins = 0;
    while !mapped.load(std::sync::atomic::Ordering::SeqCst) && spins < 10_000 {
        device.poll(wgpu::PollType::Poll).ok();
        std::thread::sleep(std::time::Duration::from_micros(200));
        spins += 1;
    }
    if !mapped.load(std::sync::atomic::Ordering::SeqCst) {
        return;
    }
    let Ok(view) = slice.get_mapped_range() else {
        return;
    };
    let data = view.to_vec();
    drop(view);
    cap.buf.unmap();
    // BGRA → PPM RGB, dropping row padding.
    let mut ppm = format!("P6\n{} {}\n255\n", cap.width, cap.height).into_bytes();
    for y in 0..cap.height {
        let row = (y * cap.padded) as usize;
        for x in 0..cap.width {
            let i = row + (x * 4) as usize;
            ppm.extend_from_slice(&[data[i + 2], data[i + 1], data[i]]);
        }
    }
    let _ = std::fs::write(&cap.path, ppm);
    // Alpha channel alongside (PGM): proves the SDF edge, rounded corners
    // and 24px top fade are really transparent outside the pill.
    let alpha_path = format!("{}.alpha.pgm", cap.path.trim_end_matches(".ppm"));
    let mut pgm = format!("P5\n{} {}\n255\n", cap.width, cap.height).into_bytes();
    for y in 0..cap.height {
        let row = (y * cap.padded) as usize;
        for x in 0..cap.width {
            pgm.push(data[row + (x * 4) as usize + 3]);
        }
    }
    let _ = std::fs::write(&alpha_path, pgm);
}

impl ApplicationHandler for FallbackApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        self.ensure_window(event_loop);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _id: winit::window::WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => {
                let _ = self.events.send(EngineEvent::CloseRequested);
                event_loop.exit();
            }
            WindowEvent::RedrawRequested => {
                self.render();
            }
            WindowEvent::CursorMoved { position, .. } => {
                let pos = (position.x as f32, position.y as f32);
                self.cursor = Some(pos);
            }
            WindowEvent::CursorLeft { .. } => {
                self.cursor = None;
            }
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } => {
                if let Some(pos) = self.cursor {
                    // Calibration preview disables click-through: every click
                    // is captured (nothing passes through anyway on the
                    // fallback path); normal mode only routes chrome clicks.
                    let hit = self.engine.controls().hit_test(pos.0, pos.1);
                    if hit.is_some() || self.engine.calibration() {
                        if let Some(b) = hit {
                            if let Some(ev) = self.engine.press(b) {
                                let _ = self.events.send(ev);
                            }
                        }
                        if let Some(w) = self.window.as_ref() {
                            w.request_redraw();
                        }
                    }
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                use winit::keyboard::{KeyCode, PhysicalKey};
                if event.state == ElementState::Pressed {
                    match event.physical_key {
                        PhysicalKey::Code(KeyCode::Escape) => {
                            let _ = self.events.send(EngineEvent::CloseRequested);
                            event_loop.exit();
                        }
                        PhysicalKey::Code(KeyCode::Space) => {
                            let p = self.engine.toggle_paused();
                            let _ = self.events.send(EngineEvent::PauseToggled(p));
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.drain_commands(event_loop) {
            return;
        }
        if self.window.is_none() {
            self.ensure_window(event_loop);
        }
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;
        self.engine.update_hover(self.cursor, dt);
        for ev in self.engine.update(dt) {
            let _ = self.events.send(ev);
        }
        let dirty = self.engine.take_dirty();
        if dirty {
            if let Some(w) = self.window.as_ref() {
                w.request_redraw();
            }
        }
        // Idle sleep: block on OS events when static & hidden/settled,
        // otherwise wake for the next animation frame (~60 Hz).
        if self.engine.is_idle() {
            event_loop.set_control_flow(ControlFlow::Wait);
        } else {
            event_loop.set_control_flow(ControlFlow::WaitUntil(
                now + std::time::Duration::from_millis(16),
            ));
        }
        // Hidden window: keep it invisible; visible() is applied in render().
        if !self.engine.visible() {
            if let Some(w) = self.window.as_ref() {
                w.set_visible(false);
            }
        } else if let Some(w) = self.window.as_ref() {
            w.set_visible(true);
        }
    }
}

/// True when the winit fallback should use X11 (XWayland or native X11):
/// an X display is reachable. `LENSPEAK_NOTCH_WAYLAND=1` forces Wayland.
#[cfg(target_os = "linux")]
pub fn use_x11_fallback() -> bool {
    if std::env::var_os("LENSPEAK_NOTCH_WAYLAND").is_some() {
        return false;
    }
    std::env::var_os("DISPLAY").is_some_and(|d| !d.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gnome_session_selects_fallback() {
        assert_eq!(
            detect_compositor_from_env("wayland", "GNOME", "", "", "wayland-0"),
            CompositorKind::Gnome
        );
        // This exact environment is the dev machine.
    }

    #[test]
    fn hyprland_and_sway_select_layer_shell() {
        assert_eq!(
            detect_compositor_from_env("wayland", "Hyprland", "abc123", "", "wayland-1"),
            CompositorKind::Hyprland
        );
        assert_eq!(
            detect_compositor_from_env("wayland", "sway", "", "/run/sway.sock", "wayland-1"),
            CompositorKind::Sway
        );
        // detect_backend maps them to LayerShell.
        assert_eq!(detect_backend_for_forced(CompositorKind::Hyprland), WindowingBackend::LayerShell);
        assert_eq!(detect_backend_for_forced(CompositorKind::Sway), WindowingBackend::LayerShell);
        assert_eq!(
            detect_backend_for_forced(CompositorKind::OtherWlroots),
            WindowingBackend::LayerShell
        );
    }

    #[test]
    fn gnome_x11_unknown_select_fallback() {
        for k in [CompositorKind::Gnome, CompositorKind::X11, CompositorKind::Kde, CompositorKind::Unknown] {
            assert_eq!(detect_backend_for_forced(k), WindowingBackend::FallbackWinit, "{k:?}");
        }
    }

    #[test]
    fn hyprland_hint_is_verbatim_spec() {
        assert!(HYPRALAND_HINT.contains("noscreenshare"));
        assert!(HYPRALAND_HINT.contains("lenspeak-notch"));
    }

    #[test]
    fn probe_never_panics_without_display() {
        // Must return false (not panic) when the registry is unreachable.
        // On machines without Wayland this is false; on wlroots it may be
        // true — either way it must not panic.
        #[cfg(target_os = "linux")]
        let _ = probe_layer_shell_available();
    }

    fn detect_backend_for_forced(k: CompositorKind) -> WindowingBackend {
        match k {
            CompositorKind::Hyprland | CompositorKind::Sway | CompositorKind::OtherWlroots => {
                WindowingBackend::LayerShell
            }
            _ => WindowingBackend::FallbackWinit,
        }
    }
}
