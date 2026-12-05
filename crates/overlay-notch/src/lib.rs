//! Bezel-merged notch overlay: countdown state machine, critically-damped
//! spring scroller, geometry, and the shared wgpu/glyphon GPU context.
//!
//! Owned by M3. M1 provides the deterministic logic (countdown + spring,
//! both unit-tested) plus compiled proof that `wgpu` and `glyphon` resolve
//! to the SAME `wgpu` types as the rest of the workspace (see [`gpu`]).

pub mod countdown;
pub mod gpu;
pub mod scroll;
pub mod geometry;

pub use countdown::{Countdown, CountdownEvent};
pub use geometry::NotchGeometry;
pub use gpu::{create_text_cache, shared_wgpu_instance};
pub use scroll::SpringScroller;
