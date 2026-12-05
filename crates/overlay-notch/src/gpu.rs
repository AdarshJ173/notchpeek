//! Shared GPU context helpers.
//!
//! These functions are the M1 proof that `wgpu` (this crate), `glyphon`
//! (text atlas) and, in `app-ui`, `egui-wgpu` all resolve to the SAME
//! `wgpu::Device` / `wgpu::TextureFormat` types: [`create_text_cache`]
//! takes our workspace `wgpu::Device` and hands it directly to glyphon.
//! Any version skew would fail to compile here. M3 builds the real
//! notch renderer on top of these.

/// Create a wgpu instance with default backends (Vulkan on this host).
/// Headless-safe: no surface, adapter, or window needed.
pub fn shared_wgpu_instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env())
}

/// Create a glyphon text cache bound to our workspace `wgpu::Device`.
///
/// Called by M3 once an adapter/device exists; the signature itself is the
/// matrix check (glyphon accepts OUR `wgpu::Device`).
pub fn create_text_cache(device: &wgpu::Device) -> glyphon::Cache {
    glyphon::Cache::new(device)
}

/// Fresh CPU-side font system (system fonts via fontconfig; no GPU needed).
pub fn create_font_system() -> glyphon::FontSystem {
    glyphon::FontSystem::new()
}

/// Pill size as a winit DPI type, keeping winit in the same compile unit.
pub fn pill_extent(width: u32, height: u32) -> winit::dpi::PhysicalSize<u32> {
    winit::dpi::PhysicalSize::new(width, height)
}

/// sRGB voice-glow colour shared by the glow uniform and glyphon text tint.
pub fn glow_tint(glow: GlowTint) -> (glyphon::Color, [f32; 3]) {
    match glow {
        GlowTint::Amber => (glyphon::Color::rgb(245, 158, 11), [0.961, 0.620, 0.043]),
        GlowTint::Blue => (glyphon::Color::rgb(59, 130, 246), [0.231, 0.510, 0.965]),
        GlowTint::Off => (glyphon::Color::rgb(245, 245, 245), [0.0, 0.0, 0.0]),
    }
}

/// Voice-reactive bottom radial glow colour (matches `GlowColor` in core-state).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlowTint {
    Amber,
    Blue,
    Off,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_fontsystem_and_dpi_coexist() {
        // No GPU calls: instance creation + font loading are headless-safe.
        let _instance = shared_wgpu_instance();
        let _fonts = create_font_system();
        let size = pill_extent(380, 120);
        assert_eq!((size.width, size.height), (380, 120));
        let (c, rgb) = glow_tint(GlowTint::Amber);
        assert_eq!((c.r(), c.g(), c.b()), (245, 158, 11));
        assert!((rgb[0] - 0.961).abs() < 1e-3);
    }
}
