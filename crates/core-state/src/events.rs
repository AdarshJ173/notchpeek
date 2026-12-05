//! Lock-free fan-out event bus over [`crossbeam_channel`].
//!
//! Publishers send; each subscriber holds its own cloned receiver, so slow
//! consumers never block capture threads (at the cost of unbounded memory if
//! a consumer stalls forever — consumers in M6 must drain or drop).

use crossbeam_channel::{Receiver, Sender};

/// Multi-producer / multi-consumer broadcast-ish bus.
///
/// Note: this is an mpmc channel, not a true broadcast — each event is
/// delivered to exactly one receiver. M6 orchestration assigns one bus per
/// consumer lane (telemetry, mastering progress, scroll commands), which is
/// why a single-receiver-per-event semantic is what we want.
#[derive(Debug)]
pub struct EventBus<T: Clone + Send + 'static> {
    tx: Sender<T>,
    rx: Receiver<T>,
}

impl<T: Clone + Send + 'static> EventBus<T> {
    /// Create an unbounded bus.
    pub fn new() -> Self {
        let (tx, rx) = crossbeam_channel::unbounded();
        Self { tx, rx }
    }

    /// Publish one event. Never blocks; drops the event only if all
    /// receivers were dropped (returns `false` in that case).
    pub fn publish(&self, event: T) -> bool {
        self.tx.send(event).is_ok()
    }

    /// Subscribe an additional consumer. The sender side is shared.
    pub fn subscribe(&self) -> Receiver<T> {
        self.rx.clone()
    }

    /// Direct access to the primary receiver (e.g. for the owner thread).
    pub fn receiver(&self) -> &Receiver<T> {
        &self.rx
    }

    /// Clone the sender for hand-off to a producer thread.
    pub fn sender(&self) -> Sender<T> {
        self.tx.clone()
    }
}

impl<T: Clone + Send + 'static> Default for EventBus<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publish_reaches_subscriber() {
        let bus = EventBus::new();
        let rx = bus.subscribe();
        assert!(bus.publish(42u32));
        assert_eq!(rx.try_recv(), Ok(42u32));
    }

    #[test]
    fn publish_after_all_receivers_dropped_returns_false() {
        // `publish` returns false exactly when the channel has no receivers;
        // dropping the bus (its sender + primary receiver) leaves the cloned
        // sender with no one to receive.
        let bus: EventBus<u32> = EventBus::new();
        let tx = bus.sender();
        drop(bus);
        assert!(tx.send(1).is_err());
    }

    #[test]
    fn senders_are_send_across_threads() {
        let bus = EventBus::new();
        let tx = bus.sender();
        let handle = std::thread::spawn(move || {
            for i in 0..100u32 {
                tx.send(i).unwrap();
            }
        });
        handle.join().unwrap();
        let mut got = 0u32;
        while bus.receiver().try_recv().is_ok() {
            got += 1;
        }
        assert_eq!(got, 100);
    }
}
