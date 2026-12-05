//! WGSL validation harness (naga). M5 stages every shader through this:
//! a shader that fails here fails the build, never the recording session.

/// Parse WGSL; Ok(()) when valid, Err with the naga diagnostic otherwise.
pub fn validate_wgsl(source: &str) -> Result<(), String> {
    naga::front::wgsl::parse_str(source)
        .map(|_| ())
        .map_err(|e| e.emit_to_string(source))
}

/// Minimal compute shader used as the M1 validation probe. M4/M5 replace it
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
}
