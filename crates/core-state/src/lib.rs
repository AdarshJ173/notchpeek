//! Shared state for Lenspeak: config, SQLite store, event bus, media clock.
//!
//! Owned by M2. M1 provides a minimal but fully real foundation:
//! every item below is used by downstream crates and covered by tests.

pub mod clock;
pub mod config;
pub mod events;
pub mod store;

pub use clock::MediaClock;
pub use config::AppConfig;
pub use events::EventBus;
pub use store::{Recording, Script, Store};
