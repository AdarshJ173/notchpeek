//! WGSL validation harness (naga). M5 stages every shader through this:
//! a shader that fails here fails the build, never the recording session.
//!
//! The three cinema-master shaders live in `assets/shaders/` and are pulled
//! in with [`include_str!`] so tests always validate the exact files shipped.

/// Parse WGSL; Ok(module) when valid, Err with the naga diagnostic otherwise.
pub fn parse_wgsl(source: &str) -> Result<naga::Module, String> {
    naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))
}

/// Parse WGSL; Ok(()) when valid, Err with the naga diagnostic otherwise.
pub fn validate_wgsl(source: &str) -> Result<(), String> {
    parse_wgsl(source).map(|_| ())
}

/// Pass 1 temporal denoise shader source (exact shipped file).
pub const TEMPORAL_DENOISE_WGSL: &str =
    include_str!("../../../assets/shaders/temporal_denoise.wgsl");

/// Pass 2 optical bokeh shader source (exact shipped file).
pub const OPTICAL_BOKEH_WGSL: &str =
    include_str!("../../../assets/shaders/optical_bokeh.wgsl");

/// Pass 5 film finish shader source (exact shipped file).
pub const FILM_FINISH_WGSL: &str =
    include_str!("../../../assets/shaders/film_finish.wgsl");

/// Minimal compute shader used as the M1 validation probe. M4/M5 replaced it
/// with the real `assets/shaders/*.wgsl` files, validated the same way.
pub const PROBE_COMPUTE_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    buf[gid.x] = buf[gid.x] * 2.0;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_compute_shader_validates() {
        validate_wgsl(PROBE_COMPUTE_WGSL).unwrap();
    }

    #[test]
    fn broken_wgsl_reports_a_diagnostic() {
        let err = validate_wgsl("fn broken( {").expect_err("must fail");
        assert!(!err.is_empty());
    }

    #[test]
    fn temporal_denoise_validates_with_main_entry() {
        let module = parse_wgsl(TEMPORAL_DENOISE_WGSL).unwrap();
        assert!(
            module.entry_points.iter().any(|e| e.name == "main"),
            "temporal_denoise.wgsl has no `main` entry point"
        );
    }

    #[test]
    fn optical_bokeh_validates_with_main_entry() {
        let module = parse_wgsl(OPTICAL_BOKEH_WGSL).unwrap();
        assert!(
            module.entry_points.iter().any(|e| e.name == "main"),
            "optical_bokeh.wgsl has no `main` entry point"
        );
    }

    #[test]
    fn film_finish_validates_with_main_entry() {
        let module = parse_wgsl(FILM_FINISH_WGSL).unwrap();
        assert!(
            module.entry_points.iter().any(|e| e.name == "main"),
            "film_finish.wgsl has no `main` entry point"
        );
    }
}
