//! Device enumeration: nokhwa on all platforms, V4L2 UVC controls on Linux.
//!
//! Failures are returned as strings and unsupported controls are ignored
//! gracefully (M4 policy) — enumeration must never panic, with or without
//! hardware present.

/// Friendly names of all cameras nokhwa can see (may be empty).
pub fn list_cameras() -> Vec<String> {
    nokhwa::query(nokhwa::utils::ApiBackend::Auto)
        .map(|infos| infos.into_iter().map(|info| info.human_name()).collect())
        .unwrap_or_default()
}

/// Number of cameras nokhwa can see. Convenience for UI badges.
pub fn camera_count() -> usize {
    nokhwa::query(nokhwa::utils::ApiBackend::Auto)
        .map(|v| v.len())
        .unwrap_or(0)
}

/// Try to open a Linux V4L2 device by index. On success returns the card
/// label (e.g. `"ASUS FHD webcam"`); on failure returns the error string.
/// Non-Linux platforms return an explanatory error (nokhwa covers Windows).
pub fn open_v4l_device(index: usize) -> Result<String, String> {
    #[cfg(target_os = "linux")]
    {
        let dev = v4l::Device::new(index).map_err(|e| format!("v4l open {index}: {e}"))?;
        let caps = dev.query_caps().map_err(|e| format!("v4l caps {index}: {e}"))?;
        Ok(caps.card)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = index;
        Err("V4L2 is Linux-only; use nokhwa on this platform".to_string())
    }
}

/// Preview texture format shared by the viewport pipeline (M4). Referencing
/// our workspace `wgpu` types here keeps the preview on the same version.
pub fn preview_texture_format() -> wgpu::TextureFormat {
    wgpu::TextureFormat::Rgba8UnormSrgb
}

/// Usage flags for the preview texture (sampled in the grade shader, and a
/// render target for the compositor).
pub fn preview_texture_usage() -> wgpu::TextureUsages {
    wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enumeration_never_panics_without_hardware() {
        // Content depends on the machine; the contract is "no panic".
        let _ = list_cameras();
        let _ = camera_count();
    }

    #[test]
    fn invalid_v4l_index_errors_gracefully() {
        // Index 9999 cannot exist; must be Err, never a panic.
        // (On non-Linux this is the platform error — still Err.)
        assert!(open_v4l_device(9999).is_err());
    }

    #[test]
    fn preview_format_is_filterable_srgb() {
        let f = preview_texture_format();
        assert!(f.is_srgb());
        let u = preview_texture_usage();
        assert!(u.contains(wgpu::TextureUsages::TEXTURE_BINDING));
    }
}
