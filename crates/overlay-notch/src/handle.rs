//! Public notch API: [`NotchHandle`] spawns the overlay on its own thread.
//!
//! Commands go in over a **bounded** crossbeam channel (backpressure instead
//! of unbounded growth); events come out both on [`NotchHandle::events`] and
//! — so M6 orchestration can subscribe without polling — on the caller's
//! [`core_state::EventBus`]. Countdown completion is therefore delivered as
//! `NotchEvent::CountdownFinished` through the shared bus, per spec.

use std::thread::JoinHandle;

use core_state::EventBus;
use crossbeam_channel::{Receiver, Sender, bounded};

use crate::engine::{EngineEvent, NotchEngine, NotchRuntimeConfig};
use crate::windowing::{WakeSlot, WindowCommand, WindowingBackend, resolve_backend};

/// Commands accepted by the notch thread.
#[derive(Debug, Clone)]
pub enum NotchCommand {
    LoadScript(Vec<String>),
    SetVoiceEnergy(f32),
    /// Scroll target in pill-local pixels (manual / energy-scroll engines).
    SetTargetY(f32),
    /// Active script line (voice-locked ASR engine).
    SetActiveLine(usize),
    StartCountdown,
    SetCalibration(bool),
    Show,
    Hide,
    SetPaused(bool),
    UpdateConfig(NotchRuntimeConfig),
    Close,
}

/// Events raised by the notch thread. `Clone` so they can cross the
/// [`EventBus`].
#[derive(Debug, Clone, PartialEq)]
pub enum NotchEvent {
    CountdownFinished,
    PauseToggled(bool),
    CloseRequested,
    /// Which backend actually started (layer-shell vs fallback).
    BackendReady(WindowingBackend),
}

impl From<EngineEvent> for NotchEvent {
    fn from(e: EngineEvent) -> Self {
        match e {
            EngineEvent::CountdownFinished => NotchEvent::CountdownFinished,
            EngineEvent::PauseToggled(p) => NotchEvent::PauseToggled(p),
            EngineEvent::CloseRequested => NotchEvent::CloseRequested,
        }
    }
}

pub struct NotchHandle {
    cmd_tx: Sender<WindowCommand>,
    wake: WakeSlot,
    event_rx: Receiver<NotchEvent>,
    thread: Option<JoinHandle<LayerOutcome>>,
    backend: WindowingBackend,
}

#[derive(Debug)]
enum LayerOutcome {
    Done,
}

impl NotchHandle {
    /// Spawn the overlay thread: resolve backend → run → forward every
    /// [`EngineEvent`] to `bus` and to [`NotchHandle::events`].
    /// Returns immediately; the window appears asynchronously.
    pub fn spawn(config: NotchRuntimeConfig, bus: &EventBus<NotchEvent>) -> Self {
        let backend = resolve_backend();
        let (cmd_tx, cmd_rx) = bounded::<WindowCommand>(64);
        let (runner_tx, runner_rx) = crossbeam_channel::unbounded::<EngineEvent>();
        let (event_tx, event_rx) = crossbeam_channel::unbounded::<NotchEvent>();
        let wake: WakeSlot = Default::default();
        let wake_thread = wake.clone();
        let wake_handle = wake.clone();
        let bus_tx = bus.sender();
        // Forwarder: runner events → shared bus + public receiver.
        std::thread::Builder::new()
            .name("lenspeak-notch-events".into())
            .spawn(move || {
                let _ = event_tx.send(NotchEvent::BackendReady(backend));
                for ev in runner_rx {
                    let nev = NotchEvent::from(ev);
                    let _ = bus_tx.send(nev.clone());
                    if event_tx.send(nev).is_err() {
                        break;
                    }
                }
            })
            .expect("notch event forwarder thread");
        let thread = std::thread::Builder::new()
            .name("lenspeak-notch".into())
            .spawn(move || {
                let engine = NotchEngine::new(config.clone());
                // Clones share the same queues: if the layer backend fails
                // after a positive probe, the fallback below still sees every
                // command queued so far (nothing was consumed yet).
                let cmd_rx_fb = cmd_rx.clone();
                let runner_tx_fb = runner_tx.clone();
                match backend {
                    #[cfg(target_os = "linux")]
                    WindowingBackend::LayerShell => {
                        if let crate::layer_shell::LayerExit::Unavailable(_) =
                            crate::layer_shell::run_layer_shell(engine, cmd_rx, runner_tx)
                        {
                            let engine2 = NotchEngine::new(config);
                            crate::windowing::run_fallback_window(
                                engine2,
                                cmd_rx_fb,
                                runner_tx_fb,
                                wake_thread,
                            );
                        }
                    }
                    #[cfg(not(target_os = "linux"))]
                    WindowingBackend::LayerShell => {
                        let engine2 = engine;
                        crate::windowing::run_fallback_window(
                            engine2,
                            cmd_rx,
                            runner_tx,
                            wake_thread,
                        );
                    }
                    WindowingBackend::FallbackWinit => {
                        crate::windowing::run_fallback_window(engine, cmd_rx, runner_tx, wake_thread);
                    }
                }
                LayerOutcome::Done
            })
            .expect("notch window thread");
        Self { cmd_tx, wake: wake_handle, event_rx, thread: Some(thread), backend }
    }

    /// Send a command (non-blocking unless the 64-slot buffer is full, in
    /// which case this blocks briefly — backpressure by design). Returns
    /// false when the notch thread is gone. Every send also pokes the event
    /// loop awake so commands sent while idle are drained promptly.
    pub fn send(&self, cmd: NotchCommand) -> bool {
        let ok = self.cmd_tx.send(WindowCommand::Engine(cmd)).is_ok();
        self.poke();
        ok
    }

    pub fn load_script(&self, lines: Vec<String>) -> bool {
        self.send(NotchCommand::LoadScript(lines))
    }

    pub fn set_voice_energy(&self, v: f32) -> bool {
        self.send(NotchCommand::SetVoiceEnergy(v))
    }

    pub fn set_target_y(&self, y: f32) -> bool {
        self.send(NotchCommand::SetTargetY(y))
    }

    pub fn set_active_line(&self, i: usize) -> bool {
        self.send(NotchCommand::SetActiveLine(i))
    }

    pub fn start_countdown(&self) -> bool {
        self.send(NotchCommand::StartCountdown)
    }

    pub fn set_calibration(&self, on: bool) -> bool {
        self.send(NotchCommand::SetCalibration(on))
    }

    pub fn show(&self) -> bool {
        self.send(NotchCommand::Show)
    }

    pub fn hide(&self) -> bool {
        self.send(NotchCommand::Hide)
    }

    pub fn update_config(&self, cfg: NotchRuntimeConfig) -> bool {
        self.send(NotchCommand::UpdateConfig(cfg))
    }

    /// Non-blocking event drain for owners that prefer polling.
    pub fn events(&self) -> &Receiver<NotchEvent> {
        &self.event_rx
    }

    pub fn backend(&self) -> WindowingBackend {
        self.backend
    }

    /// Ask the notch thread to stop and wait for it.
    pub fn shutdown(mut self) {
        let _ = self.cmd_tx.send(WindowCommand::Stop);
        self.poke();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }

    fn poke(&self) {
        if let Some(proxy) = self.wake.lock().as_ref() {
            let _ = proxy.send_event(());
        }
    }
}

impl Drop for NotchHandle {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(WindowCommand::Stop);
        self.poke();
        // Don't join in Drop (may run on the window thread itself in tests);
        // `shutdown()` joins explicitly.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_event_maps_to_bus_event() {
        assert_eq!(
            NotchEvent::from(EngineEvent::CountdownFinished),
            NotchEvent::CountdownFinished
        );
        assert_eq!(
            NotchEvent::from(EngineEvent::PauseToggled(true)),
            NotchEvent::PauseToggled(true)
        );
        assert_eq!(
            NotchEvent::from(EngineEvent::CloseRequested),
            NotchEvent::CloseRequested
        );
    }

    #[test]
    fn spawn_reports_backend_and_bus_receives_countdown() {
        let bus = EventBus::new();
        let rx = bus.subscribe();
        let handle = NotchHandle::spawn(NotchRuntimeConfig::default(), &bus);
        // BackendReady is the first forwarded event.
        let first = handle
            .events()
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("BackendReady");
        assert!(matches!(first, NotchEvent::BackendReady(_)));
        // Drive a countdown through the public API and watch the bus.
        assert!(handle.start_countdown());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let mut finished = false;
        while std::time::Instant::now() < deadline {
            handle.set_voice_energy(0.3);
            if let Ok(NotchEvent::CountdownFinished) =
                rx.recv_timeout(std::time::Duration::from_millis(200))
            {
                finished = true;
                break;
            }
        }
        assert!(finished, "countdown must finish through the bus");
        handle.shutdown();
    }
}
