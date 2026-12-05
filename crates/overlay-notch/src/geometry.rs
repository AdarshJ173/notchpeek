//! Notch pill geometry: bezel-merged pill at top-center (y = 0).

/// Pill geometry in physical pixels, relative to the target monitor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NotchGeometry {
    /// Pill width, clamped 300..=460.
    pub width: u32,
    pub height: u32,
    /// Horizontal offset from centered.
    pub x_offset: i32,
    /// Vertical offset from y = 0.
    pub y_offset: i32,
    /// Rounded bottom corners, radius 20..=26.
    pub corner_radius: f32,
}

impl Default for NotchGeometry {
    fn default() -> Self {
        Self {
            width: 380,
            height: 120,
            x_offset: 0,
            y_offset: 0,
            corner_radius: 22.0,
        }
    }
}

impl NotchGeometry {
    pub fn validated(width: u32, height: u32, x_offset: i32, y_offset: i32) -> Self {
        Self::validated_full(width, height, x_offset, y_offset, 22.0)
    }

    /// Full validation: width 300..=460, height >= 48, y_offset >= 0,
    /// corner radius 20..=26.
    pub fn validated_full(
        width: u32,
        height: u32,
        x_offset: i32,
        y_offset: i32,
        corner_radius: f32,
    ) -> Self {
        Self {
            width: width.clamp(300, 460),
            height: height.max(48),
            x_offset,
            y_offset: y_offset.max(0),
            corner_radius: corner_radius.clamp(20.0, 26.0),
        }
    }

    /// Build from the shared [`core_state::AppConfig`] notch section.
    pub fn from_config(cfg: &core_state::AppConfig) -> Self {
        Self::validated_full(
            cfg.notch.width,
            cfg.notch.height,
            cfg.notch.x_offset,
            cfg.notch.y_offset,
            22.0,
        )
    }

    /// Top-left position of the pill on a monitor of `monitor_w` width so the
    /// pill is horizontally centered (plus offset) and flush with y = 0.
    pub fn top_left(&self, monitor_w: u32) -> (i32, i32) {
        let x = (monitor_w.saturating_sub(self.width)) as i32 / 2 + self.x_offset;
        (x, self.y_offset)
    }

    /// True when the physical point (pill-local coords) is inside the pill
    /// rectangle. Used for click routing (buttons vs. dead area).
    pub fn contains(&self, x: f32, y: f32) -> bool {
        x >= 0.0 && y >= 0.0 && x < self.width as f32 && y < self.height as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centers_on_monitor_and_clamps() {
        let g = NotchGeometry::validated(200, 120, 0, 0);
        assert_eq!(g.width, 300);
        assert_eq!(g.top_left(1920), ((1920 - 300) / 2, 0));
        let g = NotchGeometry::validated(900, 120, 10, 0);
        assert_eq!(g.width, 460);
        assert_eq!(g.top_left(1920), ((1920 - 460) / 2 + 10, 0));
    }

    #[test]
    fn radius_clamped_to_spec_range() {
        assert_eq!(NotchGeometry::validated_full(380, 120, 0, 0, 10.0).corner_radius, 20.0);
        assert_eq!(NotchGeometry::validated_full(380, 120, 0, 0, 99.0).corner_radius, 26.0);
        assert_eq!(NotchGeometry::validated_full(380, 120, 0, 0, 23.5).corner_radius, 23.5);
    }

    #[test]
    fn contains_routes_clicks() {
        let g = NotchGeometry::validated(380, 120, 0, 0);
        assert!(g.contains(10.0, 10.0));
        assert!(!g.contains(-1.0, 10.0));
        assert!(!g.contains(10.0, 200.0));
        assert!(!g.contains(380.0, 10.0));
    }
}
