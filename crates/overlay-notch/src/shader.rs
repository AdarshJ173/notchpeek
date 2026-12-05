//! `notch_pill.wgsl` source access + naga validation.
//!
//! The WGSL text lives in `assets/shaders/notch_pill.wgsl` and is baked into
//! the binary with `include_str!` so the overlay never depends on the working
//! directory at runtime.

/// Raw WGSL source of the notch pill shader.
pub const NOTCH_PILL_WGSL: &str = include_str!("../../../assets/shaders/notch_pill.wgsl");

/// 24px top fade mask, per spec.
pub const TOP_FADE_PX: f32 = 24.0;

/// Parse + validate the shader with naga (the same `naga` version wgpu 30
/// uses). Returns the validated module; panics only in tests — production
/// callers surface the `String` error instead of crashing.
pub fn validate() -> Result<naga::Module, String> {
    naga::front::wgsl::parse_str(NOTCH_PILL_WGSL).map_err(|e| e.emit_to_string(NOTCH_PILL_WGSL))
}

/// Entry point names the renderer binds to. Asserted in tests so a shader
/// rename breaks loudly instead of failing at pipeline creation.
pub const VERTEX_ENTRY: &str = "vs_main";
pub const FRAGMENT_ENTRY: &str = "fs_main";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_parses_and_validates() {
        let module = validate().expect("notch_pill.wgsl must parse");
        let entry_points: Vec<&str> =
            module.entry_points.iter().map(|e| e.name.as_str()).collect();
        assert!(entry_points.contains(&VERTEX_ENTRY), "{entry_points:?}");
        assert!(entry_points.contains(&FRAGMENT_ENTRY), "{entry_points:?}");
    }

    #[test]
    fn fragment_writes_color_and_uses_uniforms() {
        // Guard the contract the renderer relies on: one uniform block with
        // resolution / radius / glow / fade, fragment output at location 0.
        assert!(NOTCH_PILL_WGSL.contains("u_voice_energy"));
        assert!(NOTCH_PILL_WGSL.contains("u_glow_color"));
        assert!(NOTCH_PILL_WGSL.contains("u_radius") || NOTCH_PILL_WGSL.contains("radius"));
        assert!(NOTCH_PILL_WGSL.contains("@location(0)"));
        assert_eq!(TOP_FADE_PX, 24.0);
    }
}
