//! Bezel-merged notch overlay: countdown state machine, critically-damped
//! spring scroller, script text layout, micro-chrome hit-testing, the shared
//! wgpu/glyphon renderer, OS windowing (layer-shell + winit fallback), and the
//! thread-safe [`NotchHandle`] public API.
//!
//! Owned by M3. M1 provided the deterministic logic (countdown + spring,
//! unit-tested) plus compiled proof that `wgpu` and `glyphon` resolve to the
//! SAME `wgpu::Device` / `wgpu::TextureFormat` types as the rest of the
//! workspace (see [`gpu`]).

pub mod controls;
pub mod countdown;
pub mod engine;
pub mod geometry;
pub mod gpu;
pub mod handle;
pub mod renderer;
pub mod scroll;
pub mod shader;
pub mod text;
pub mod windowing;

#[cfg(target_os = "linux")]
pub mod layer_shell;

#[cfg(target_os = "windows")]
pub mod platform_windows;

pub use controls::{MicroControls, NotchButton};
pub use countdown::{Countdown, CountdownEvent};
pub use engine::{EngineEvent, NotchEngine, NotchRuntimeConfig, mock_script};
pub use geometry::NotchGeometry;
pub use gpu::{create_text_cache, shared_wgpu_instance};
pub use handle::{NotchCommand, NotchEvent, NotchHandle};
pub use renderer::{PillRenderer, PillUniforms};
pub use scroll::SpringScroller;
pub use shader::{NOTCH_PILL_WGSL, TOP_FADE_PX};
pub use text::{ScriptLine, VisibleLine};
pub use windowing::{
    CompositorKind, HYPRALAND_HINT, WakeSlot, WindowingBackend, detect_backend, resolve_backend,
};
