//! 3 → 2 → 1 countdown state machine (800 ms per step, scale/alpha decay).
//!
//! Emits [`CountdownEvent::Tick`] on every step change and
//! [`CountdownEvent::CountdownFinished`] once, when the last step elapses.

/// Milliseconds each countdown number stays on screen.
pub const STEP_MS: u64 = 800;

/// Events produced by [`Countdown::advance`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CountdownEvent {
    /// A new number is showing (3, 2 or 1).
    Tick(u8),
    /// The countdown completed; recording may start.
    CountdownFinished,
}

/// Countdown state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Countdown {
    Idle,
    Counting { current: u8, step_started_ms: u64 },
    Finished,
}

impl Countdown {
    pub fn idle() -> Self {
        Self::Idle
    }

    /// Begin a 3-2-1 countdown at clock time `now_ms`.
    pub fn start(&mut self, now_ms: u64) -> CountdownEvent {
        *self = Self::Counting {
            current: 3,
            step_started_ms: now_ms,
        };
        CountdownEvent::Tick(3)
    }

    /// Advance the machine to clock time `now_ms`, returning any event.
    /// Pure function of time: safe to call every frame.
    pub fn advance(&mut self, now_ms: u64) -> Option<CountdownEvent> {
        match *self {
            Self::Idle | Self::Finished => None,
            Self::Counting {
                current,
                step_started_ms,
            } => {
                if now_ms.saturating_sub(step_started_ms) < STEP_MS {
                    return None;
                }
                if current > 1 {
                    let next = current - 1;
                    *self = Self::Counting {
                        current: next,
                        step_started_ms: step_started_ms + STEP_MS,
                    };
                    Some(CountdownEvent::Tick(next))
                } else {
                    *self = Self::Finished;
                    Some(CountdownEvent::CountdownFinished)
                }
            }
        }
    }

    /// Number currently displayed, if counting.
    pub fn current(&self) -> Option<u8> {
        match *self {
            Self::Counting { current, .. } => Some(current),
            _ => None,
        }
    }

    /// 0.0..=1.0 progress through the current step (drives scale/alpha decay).
    pub fn step_progress(&self, now_ms: u64) -> f32 {
        match *self {
            Self::Counting {
                step_started_ms, ..
            } => ((now_ms.saturating_sub(step_started_ms)) as f32 / STEP_MS as f32).clamp(0.0, 1.0),
            _ => 0.0,
        }
    }

    pub fn is_finished(&self) -> bool {
        matches!(self, Self::Finished)
    }

    /// Scale for the currently displayed number: starts at 1.15 and decays to
    /// 1.0 across the 800 ms step (pop-in that settles, matching the spring).
    pub fn scale(&self, now_ms: u64) -> f32 {
        1.15 - 0.15 * self.step_progress(now_ms)
    }

    /// Alpha for the currently displayed number: 1.0 fading to ~0.35 by the
    /// end of the step so the next tick reads as a fresh pop.
    pub fn alpha(&self, now_ms: u64) -> f32 {
        1.0 - 0.65 * self.step_progress(now_ms)
    }

    pub fn reset(&mut self) {
        *self = Self::Idle;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_3_2_1_sequence_then_finished() {
        let mut cd = Countdown::idle();
        assert_eq!(cd.start(0), CountdownEvent::Tick(3));
        assert_eq!(cd.current(), Some(3));
        // Mid-step: no event.
        assert_eq!(cd.advance(799), None);
        assert_eq!(cd.advance(800), Some(CountdownEvent::Tick(2)));
        assert_eq!(cd.advance(1600), Some(CountdownEvent::Tick(1)));
        // 1 persists for one more step, then finishes.
        assert_eq!(cd.advance(2399), None);
        assert_eq!(cd.advance(2400), Some(CountdownEvent::CountdownFinished));
        assert!(cd.is_finished());
        // Terminal: no further events.
        assert_eq!(cd.advance(9999), None);
    }

    #[test]
    fn step_progress_decays_0_to_1() {
        let mut cd = Countdown::idle();
        cd.start(1000);
        assert_eq!(cd.step_progress(1000), 0.0);
        assert!((cd.step_progress(1400) - 0.5).abs() < 1e-6);
        assert_eq!(cd.step_progress(1800), 1.0);
        assert_eq!(cd.step_progress(9999), 1.0);
    }

    #[test]
    fn reset_returns_to_idle() {
        let mut cd = Countdown::idle();
        cd.start(0);
        cd.reset();
        assert_eq!(cd, Countdown::Idle);
        assert_eq!(cd.advance(5000), None);
    }

    #[test]
    fn scale_and_alpha_decay_across_step() {
        let mut cd = Countdown::idle();
        cd.start(0);
        assert!((cd.scale(0) - 1.15).abs() < 1e-6);
        assert!((cd.alpha(0) - 1.0).abs() < 1e-6);
        assert!((cd.scale(400) - 1.075).abs() < 1e-6);
        assert!((cd.alpha(400) - 0.675).abs() < 1e-6);
        assert!((cd.scale(800) - 1.0).abs() < 1e-6);
        assert!((cd.alpha(800) - 0.35).abs() < 1e-6);
    }
}
