//! Critically-damped spring scroller (omega 10–14 rad/s) for the notch text.
//!
//! Semi-implicit Euler integration of `x'' = ω²(target − x) − 2ζω·x'`
//! with ζ = 1 (critical damping: no overshoot, fastest settle).

/// Spring state for one scroll axis (vertical pixels).
#[derive(Debug, Clone)]
pub struct SpringScroller {
    position: f32,
    velocity: f32,
    target: f32,
    /// Natural frequency ω in rad/s, clamped to 10..=14.
    pub omega: f32,
}

impl SpringScroller {
    pub fn new(initial: f32, omega: f32) -> Self {
        Self {
            position: initial,
            velocity: 0.0,
            target: initial,
            omega: omega.clamp(10.0, 14.0),
        }
    }

    pub fn set_target(&mut self, target: f32) {
        self.target = target;
    }

    pub fn position(&self) -> f32 {
        self.position
    }

    pub fn velocity(&self) -> f32 {
        self.velocity
    }

    pub fn target(&self) -> f32 {
        self.target
    }

    /// Advance by `dt` seconds. Clamped internally to avoid instability on
    /// hitches (dt > 50 ms is treated as 50 ms).
    pub fn update(&mut self, dt: f32) {
        let dt = dt.clamp(0.0, 0.05);
        let w = self.omega;
        let accel = w * w * (self.target - self.position) - 2.0 * w * self.velocity;
        self.velocity += accel * dt;
        self.position += self.velocity * dt;
    }

    /// Settled when within half a pixel and nearly stopped.
    pub fn is_settled(&self) -> bool {
        (self.target - self.position).abs() < 0.5 && self.velocity.abs() < 0.5
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converges_without_overshoot() {
        let mut s = SpringScroller::new(0.0, 12.0);
        s.set_target(240.0);
        let mut max_pos = 0.0f32;
        for _ in 0..600 {
            s.update(1.0 / 120.0);
            max_pos = max_pos.max(s.position);
        }
        assert!(s.is_settled(), "pos={} vel={}", s.position, s.velocity);
        assert!(
            max_pos <= 240.5,
            "critically damped spring must not overshoot, peaked at {max_pos}"
        );
    }

    #[test]
    fn omega_clamped_to_spec_range() {
        assert_eq!(SpringScroller::new(0.0, 4.0).omega, 10.0);
        assert_eq!(SpringScroller::new(0.0, 99.0).omega, 14.0);
        assert_eq!(SpringScroller::new(0.0, 12.0).omega, 12.0);
    }

    #[test]
    fn retarget_mid_flight_still_settles() {
        let mut s = SpringScroller::new(0.0, 10.0);
        s.set_target(100.0);
        for _ in 0..60 {
            s.update(1.0 / 60.0);
        }
        s.set_target(-60.0);
        for _ in 0..600 {
            s.update(1.0 / 60.0);
        }
        assert!(s.is_settled());
        assert!((s.position + 60.0).abs() < 0.5);
    }
}
