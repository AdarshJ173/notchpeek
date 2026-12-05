//! Notch overlay demo: `cargo run -p overlay-notch --example demo`.
//!
//! Shows the real notch on the current desktop (winit fallback on GNOME):
//! mock script, animated voice glow, 3-2-1 countdown, auto-scroll through
//! the lines, then pause toggle + close. Prints backend + bus events so a
//! headless run is still verifiable from logs.

use std::time::{Duration, Instant};

use core_state::EventBus;
use overlay_notch::{NotchEvent, NotchHandle, NotchRuntimeConfig};

fn main() {
    let bus = EventBus::<NotchEvent>::new();
    let rx = bus.subscribe();
    let cfg = NotchRuntimeConfig { width: 400, height: 132, ..NotchRuntimeConfig::default() };
    let handle = NotchHandle::spawn(cfg, &bus);
    println!("demo: backend = {:?}", handle.backend());

    handle.load_script(vec![
        "Lenspeak notch demo — line one".to_string(),
        "The pill is pure black, flush with y=0".to_string(),
        "Spoken lines dim to grey as you advance".to_string(),
        "Amber glow follows the voice energy".to_string(),
        "Close lives top-left, pause top-right".to_string(),
        "Scrolling is a critically damped spring".to_string(),
    ]);
    // Calibration preview shows mock text even before LoadScript matters;
    // keep it off here so our own script shows (toggle at the end instead).
    handle.set_calibration(false);

    // Countdown first: 3-2-1 emitting CountdownFinished on the bus.
    handle.start_countdown();

    let start = Instant::now();
    let mut line = 0usize;
    let mut finished = false;
    let mut paused_echo = false;
    let mut shot_taken = false;
    loop {
        let t = start.elapsed().as_secs_f32();
        if t > 6.0 && !shot_taken {
            shot_taken = true;
            // Same process as the window thread: the fallback runner picks
            // this up on the next frame and writes one PPM, then clears it.
            std::env::set_var("LENSPEAK_NOTCH_SHOT", "/home/aaj7/notch_shot.ppm");
            println!("demo: frame capture requested at t={t:.1}s");
        }
        // Animated mic energy: slow sine 0..1.
        handle.set_voice_energy(0.5 + 0.5 * (t * 1.7).sin());
        // Advance the active line every ~2 s after the countdown (≈2.4 s).
        if t > 2.6 {
            let want = ((t - 2.6) / 2.0) as usize;
            if want != line && want < 6 {
                line = want;
                handle.set_active_line(line);
                println!("demo: active line -> {line} at t={t:.1}s");
            }
        }
        // Drain bus events.
        while let Ok(ev) = rx.try_recv() {
            println!("demo: bus event = {ev:?} at t={t:.1}s");
            if matches!(ev, NotchEvent::CountdownFinished) {
                finished = true;
            }
        }
        if t > 12.0 && !paused_echo {
            paused_echo = true;
            handle.send(overlay_notch::NotchCommand::SetPaused(true));
            println!("demo: paused at t={t:.1}s");
        }
        if t > 14.0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    println!("demo: countdown finished seen = {finished}");
    println!("demo: closing");
}
