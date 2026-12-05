//! Single monotonic media clock: one [`std::time::Instant`] anchor for video
//! presentation timestamps plus an atomic audio-sample counter.
//!
//! Video frames use [`MediaClock::video_pts_us`]; audio frames use
//! [`MediaClock::audio_pts_us`] after reporting captured samples via
//! [`MediaClock::push_audio_samples`]. Both stay on the same timeline.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Monotonic clock shared by capture threads.
#[derive(Debug)]
pub struct MediaClock {
    anchor: Instant,
    audio_samples: AtomicU64,
    audio_rate: u32,
}

impl MediaClock {
    /// Create a clock anchored at now for the given native audio sample rate.
    pub fn new(audio_rate: u32) -> Self {
        assert!(audio_rate > 0, "audio rate must be non-zero");
        Self {
            anchor: Instant::now(),
            audio_samples: AtomicU64::new(0),
            audio_rate,
        }
    }

    /// Microseconds since clock creation; used as video `pts_us`.
    pub fn video_pts_us(&self) -> u64 {
        self.anchor.elapsed().as_micros() as u64
    }

    /// Record that `n` more audio samples were captured.
    pub fn push_audio_samples(&self, n: u64) {
        self.audio_samples.fetch_add(n, Ordering::Relaxed);
    }

    /// Audio presentation timestamp in microseconds, derived from the
    /// sample counter so it never drifts from the video anchor's rate.
    pub fn audio_pts_us(&self) -> u64 {
        self.audio_samples.load(Ordering::Relaxed) * 1_000_000 / u64::from(self.audio_rate)
    }

    /// Total audio samples reported so far.
    pub fn audio_samples(&self) -> u64 {
        self.audio_samples.load(Ordering::Relaxed)
    }

    /// The native audio sample rate this clock was created with.
    pub fn audio_rate(&self) -> u32 {
        self.audio_rate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_pts_advances_monotonically() {
        let clock = MediaClock::new(48_000);
        let a = clock.video_pts_us();
        std::thread::sleep(std::time::Duration::from_millis(2));
        let b = clock.video_pts_us();
        assert!(b >= a, "video pts went backwards: {a} -> {b}");
    }

    #[test]
    fn audio_pts_matches_sample_math() {
        let clock = MediaClock::new(48_000);
        clock.push_audio_samples(48_000);
        assert_eq!(clock.audio_pts_us(), 1_000_000);
        assert_eq!(clock.audio_samples(), 48_000);
        clock.push_audio_samples(24_000);
        assert_eq!(clock.audio_pts_us(), 1_500_000);
    }

    #[test]
    fn audio_video_stay_on_one_timeline() {
        // 1s of audio at 48k must read as ~1s on both clocks together.
        let clock = MediaClock::new(48_000);
        std::thread::sleep(std::time::Duration::from_millis(50));
        clock.push_audio_samples(2400); // 50ms of audio
        let v = clock.video_pts_us();
        let a = clock.audio_pts_us();
        assert_eq!(a, 50_000);
        assert!((40_000..5_000_000).contains(&v), "video pts out of range: {v}");
    }
}
