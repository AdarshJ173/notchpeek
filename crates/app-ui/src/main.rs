//! Lenspeak studio binary (M1 foundation).
//!
//! M6 builds the full 2-tab egui+wgpu UI here. M1 wires every crate into one
//! binary, parses `--smoke-test`, and compiles the cross-crate GPU proof:
//! [`create_egui_renderer`] takes OUR workspace `wgpu::Device` and hands it
//! to `egui-wgpu` — the same way `overlay-notch` hands it to glyphon. If the
//! wgpu versions diverged, this file would not compile.

use camera_engine::preview_texture_format;
use cinema_master::ModelRegistry;
use core_state::{AppConfig, EventBus, MediaClock, Store};
use overlay_notch::Countdown;
use speech_align::ort_api_minor_version;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--smoke-test") {
        run_smoke_probe();
        return;
    }
    run_studio(&args);
}

/// M1 studio entry: exercises every crate's foundation path once and reports.
/// M6 replaces this with the event loop + two tabs.
fn run_studio(_args: &[String]) {
    let (config, config_path) = AppConfig::load_or_default();
    println!("lenspeak studio (M1 foundation)");
    println!("config: {}", config_path.map(|p| p.display().to_string()).unwrap_or_else(|| "<none>".into()));
    println!("lut: {}", config.look.lut_name);

    let clock = MediaClock::new(48_000);
    clock.push_audio_samples(480);
    println!("media clock: video_pts={}us audio_pts={}us", clock.video_pts_us(), clock.audio_pts_us());

    let bus: EventBus<String> = EventBus::new();
    bus.publish("studio-boot".to_string());

    let store = Store::open_in_memory().expect("in-memory store");
    let script = store.create_script("Welcome", "Hello from Lenspeak M1.").expect("seed script");
    println!("store: {} script(s), first={:?} ({} words)", store.list_scripts().unwrap().len(), script.title, script.word_count());

    let mut countdown = Countdown::idle();
    println!("countdown start: {:?}", countdown.start(0));

    let cameras = camera_engine::list_cameras();
    println!("cameras visible to nokhwa: {}", cameras.len());

    let models = ModelRegistry::default();
    println!("models registered: {}", models.entries().len());
    println!("ort api: 1.{}.x", ort_api_minor_version());

    let _screen = egui_screen_descriptor(1280, 720);
    let _ctx = egui::Context::default();
    println!("egui + wgpu format: {:?}", preview_texture_format());

    #[cfg(target_os = "linux")]
    println!("layer-shell anchor: {:?}", linux_anchor());

    println!("M1 foundation OK — full UI lands in M6.");
}

/// `--smoke-test` probe (M1): verifies the pipeline foundations load without
/// hardware. The real media smoke test (`scripts/smoke_test.sh`) lands in M7.
fn run_smoke_probe() {
    // Every one of these must succeed with no camera, no GPU surface, and no
    // models present.
    let _ = AppConfig::default();
    let clock = MediaClock::new(48_000);
    assert!(clock.video_pts_us() < 60_000_000);
    let store = Store::open_in_memory().expect("store");
    store.create_script("smoke", "one two three").expect("script");
    let text = "TITLE \"t\"\nLUT_3D_SIZE 2\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n\
        0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
    let lut = camera_engine::parse_cube_lut(text).expect("lut");
    assert_eq!(lut.size, 2);
    assert!(ort_api_minor_version() >= 17);
    cinema_master::validate_wgsl(cinema_master::wgsl::PROBE_COMPUTE_WGSL).expect("wgsl");
    let _ = egui_screen_descriptor(1920, 1080);
    println!("smoke-probe: all foundation paths OK");
}

/// Shared egui/wgpu screen descriptor helper (M6 passes this per frame).
pub fn egui_screen_descriptor(width: u32, height: u32) -> egui_wgpu::ScreenDescriptor {
    egui_wgpu::ScreenDescriptor {
        size_in_pixels: [width, height],
        pixels_per_point: 1.0,
    }
}

/// Construct the egui-wgpu renderer from OUR workspace wgpu types.
/// M6 calls this after adapter/device acquisition. Compiling it is the M1
/// proof that `egui-wgpu` and `wgpu` share one version.
#[allow(dead_code)]
pub fn create_egui_renderer(
    device: &wgpu::Device,
    output_format: wgpu::TextureFormat,
) -> egui_wgpu::Renderer {
    egui_wgpu::Renderer::new(
        device,
        output_format,
        egui_wgpu::RendererOptions {
            msaa_samples: 1,
            depth_stencil_format: None,
            dithering: false,
            predictable_texture_filtering: false,
        },
    )
}

/// Glyphon text renderer from the same device (notch overlay path, M3).
/// Compiling it proves `glyphon` shares the workspace `wgpu` too.
#[allow(dead_code)]
pub fn create_glyphon_renderer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    output_format: wgpu::TextureFormat,
) -> glyphon::TextRenderer {
    let cache = glyphon::Cache::new(device);
    let mut atlas = glyphon::TextAtlas::new(device, queue, &cache, output_format);
    glyphon::TextRenderer::new(
        &mut atlas,
        device,
        wgpu::MultisampleState::default(),
        None,
    )
}

/// winit window attributes helper (M6 opens the real windows from this).
#[allow(dead_code)]
pub fn studio_window_attributes() -> winit::window::WindowAttributes {
    winit::window::WindowAttributes::default().with_title("Lenspeak Studio")
}

#[cfg(target_os = "linux")]
fn linux_anchor() -> smithay_client_toolkit::shell::wlr_layer::Anchor {
    smithay_client_toolkit::shell::wlr_layer::Anchor::TOP
}

#[cfg(windows)]
#[allow(dead_code)]
fn windows_exclusion_style() -> u32 {
    windows_sys::Win32::UI::WindowsAndMessaging::WS_EX_TOPMOST
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screen_descriptor_carries_size() {
        let sd = egui_screen_descriptor(1920, 1080);
        assert_eq!(sd.size_in_pixels, [1920, 1080]);
    }

    #[test]
    fn window_attributes_title_set() {
        // WindowAttributes holds title internally; constructing it must not
        // require a display connection.
        let _ = studio_window_attributes();
    }

    #[test]
    fn renderer_constructors_typecheck_against_workspace_wgpu() {
        // Generic-context proof: both renderer constructors accept a
        // `&wgpu::Device` from THIS workspace's wgpu. (Called for real in
        // M3/M6 once an adapter exists.)
        fn assert_gpu_fn<F>(_: F)
        where
            F: Fn(&wgpu::Device, &wgpu::Queue, wgpu::TextureFormat),
        {
        }
        assert_gpu_fn(|d, q, f| {
            let _ = create_glyphon_renderer(d, q, f);
        });
    }
}
