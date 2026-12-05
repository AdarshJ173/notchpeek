# M1 Host Audit — 2026-12-05

Machine: CachyOS Linux, GNOME on Wayland (`XDG_SESSION_TYPE=wayland`,
`WAYLAND_DISPLAY=wayland-0`, `DISPLAY=:0`).

## Toolchain

| Tool | Version |
|---|---|
| rustc / cargo | 1.99.1 |
| ffmpeg / ffprobe | n9.1 (shared build, gcc 16) |
| clang | 23.1.5 (bindgen/cc available) |
| cmake | 4.5.1 |
| pkg-config libs | alsa 1.2.16.1 · wayland-client 1.26.0 · xkbcommon 1.13.2 · fontconfig 2.18.4 · openssl 4.1.1 · libudev 262 · libv4l headers present (`videodev2.h`, `libv4l2.h`) |

No missing system packages. No `sudo` needed for M1.

## GPU / compute

- **Vulkan (usable):** AMD Radeon 880M (RADV STRIX1, Mesa 26.3.1, Vulkan 1.4.363).
  This is the wgpu target for M3/M4.
- **NVIDIA (unusable, as spec predicted):** GeForce RTX 4050 Max-Q present on
  PCI, but `nvidia-smi` fails with `Failed to initialize NVML:
  Driver/library version mismatch (NVML library 620.85)`. CUDA / NVENC are
  therefore **not** relied upon. ffmpeg still lists `h264_nvenc`/`hevc_nvenc`
  encoders, but M4 must probe by actual test-encode and fall back to
  `hevc_vaapi`/`h264_vaapi` (AMD) → `libx264`, exactly as the spec orders.
- CPU: AMD Ryzen AI 9 365 (20 threads), 22 GiB RAM — comfortable for the
  workspace build.

## Cameras / audio

- `ASUS FHD webcam` on USB: `/dev/video0`–`/dev/video3` (+ `/dev/media0/1`).
  - `video0`: MJPG up to **1920×1080 @ 30 fps** (also 1280×960/720, 640×480/360…).
  - UVC controls confirmed present: `sharpness` (0–100, default 50 — spec
    wants firmware default forced to **0** in M4), `auto_exposure` /
    `exposure_time_absolute` (50–10000, default 166), `white_balance_automatic`
    + `white_balance_temperature` (2800–6500 K, default 4600), `gain`.
  - nokhwa (with `input-v4l` feature) enumerates **4** devices — matches sysfs.
- Audio (PipeWire): ALC294 analog, **KZ Acoustics M2 USB** (mono fallback
  input, 48 kHz-capable), plus Bluetooth. cpal sees host devices; the M1
  enumeration test passes with hardware present.

## Pinned version matrix (Cargo.lock committed)

One `wgpu` in the tree — **30.0.2** — shared by `wgpu`, `egui-wgpu`,
`glyphon`. `raw-window-handle` is single-version 0.6.2.

| Crate | Locked | Notes |
|---|---|---|
| wgpu | 30.0.2 | required by egui-wgpu 0.38 + glyphon 0.12 |
| winit | 0.30.13 | required by egui-winit/wgpu 0.38 |
| egui / egui-wgpu / egui-winit | 0.38.0 | mutually consistent set |
| glyphon | 0.12.0 | wgpu 30, cosmic-text 0.19 |
| naga | 30.0.2 | matches wgpu 30; `wgsl-in` feature enabled explicitly (M5 WGSL validation must not depend on feature unification) |
| ort | 2.0.0-rc.15 | **download-binaries** (default feature) |
| cpal | 0.18.2 | API change vs 0.15: `Device::description()` → `DeviceDescription::name()` |
| rusqlite | 0.43.0 | `bundled` (no system sqlite needed) |
| nokhwa | 0.10.11 | **must enable `input-v4l`** — 0.10 made backends opt-in; without it `query()` reports "No suitable Backends" |
| v4l | 0.14.0 | Linux-only dep |
| ringbuf | 0.6.0 | `HeapRb::split()` needs `traits::Split` in scope |
| crossbeam-channel | 0.5.17 | |
| parking_lot | 0.13.0 (direct; 0.12.5 also in tree via wgpu) | |
| rubato | 5.1.0 | **v5 API**: `synchro::Fft::new(in,out,chunk,ch,FixedSync::Input)` + `audioadapter_buffers::InterleavedOwned` (re-exported); chunk is rounded to valid FFT blocks — query `input_frames_next()` |
| hound | 3.5.1 | |
| serde | 1.0.229 | derive |
| toml | 1.2.3 | |
| directories | 6.0.0 | |
| reqwest | 0.13.5 | `default-features=false + stream + rustls` (feature is `rustls`, not `rustls-tls`; avoids openssl-sys) |
| tokio | 1.54.1 | full |
| biquad | 0.6.0 | `from_params(Type, fs: Hertz, f0: Hertz, q)` — arg order is (filter, **sampling rate**, cutoff, Q); `Hertz::from_hz` returns `Result` |
| ebur128 | 0.1.11 | struct renamed to **`EbuR128`**; `loudness_global(&self)`; silence → very negative `Ok`, no `NoAudio` variant |
| nnnoiseless | 0.5.2 | `DenoiseState::new() -> Box<DenoiseState<'static>>`; `process_frame(&mut out, &in)` (two buffers, 16-bit-scale floats) |
| smithay-client-toolkit | 0.21.1 (direct; 0.19.2/0.20.0 also in tree via winit chain) | `shell::wlr_layer::Anchor::TOP` verified compiling |
| windows-sys | 0.101.0 (direct; 0.52/0.59/0.61 transitive) | `cfg(windows)`-only, not type-checked on Linux |

Release profile: `lto = "thin"`, `opt-level = 3`, `codegen-units = 1` (per spec).

## ort strategy (decision recorded)

**`download-binaries` (ort default features).** The build script fetched a
prebuilt ONNX Runtime 1.31 during `cargo check` and `ort::init().build()`
succeeds in tests (`speech-align` M1 test proves the linkage loads on this
host). Rationale:

- No system ONNX installation exists here, and `load-dynamic` would add one.
- After the first online build the dylib lives in `target/`; subsequent
  **offline** `cargo test`/`cargo check` runs keep working.
- M2+ must keep models in `<data_dir>/lenspeak/models` (outside the repo;
  `*.onnx` is git-ignored) and must never commit binaries.

## Gotchas found during M1 (all resolved)

1. `reqwest` 0.13 renamed the feature: `rustls`, not `rustls-tls`.
2. `naga` needs explicit `features = ["wgsl-in"]`; relying on wgpu's
   unification masked this under `cargo check --workspace`.
3. `cpal` 0.18 removed `Device::name()` → `device.description()?.name()`.
4. `rubato` 5.x has no `FftFixed`; sync API is `synchro::Fft` with
   `FixedSync`, buffers are `InterleavedOwned`, and the first output chunk is
   shorter (filter delay) — tests assert the ratio over 16 chunks.
5. `biquad` 0.6 arg order is `(filter, fs, f0, q)` (docs show both orders;
   the signature in `coefficients.rs` is authoritative).
6. `ebur128::EbuR128` spelling; `loudness_global` takes `&self`.
7. `nnnoiseless::process_frame` takes `(output, input)` pair.
8. `wgpu` 30: `Instance::new(InstanceDescriptor)` by value; use
   `InstanceDescriptor::new_without_display_handle_from_env()` for
   headless-safe creation.
9. `glyphon::Color` channels are methods (`c.r()`), `Cache::new(&device)`,
   `TextAtlas::new(&device, &queue, &cache, format)`,
   `TextRenderer::new(&mut atlas, &device, MultisampleState, Option<DS>)`.
10. `egui-wgpu` 0.38: `Renderer::new(device, format, RendererOptions {
    msaa_samples, depth_stencil_format, dithering, predictable_texture_filtering })`.
11. `nokhwa` 0.10: backends are cargo features — `input-v4l` required on Linux.
12. Test-logic traps (not library bugs): Soundex `h`/`w` transparency,
    mid-grey is a deliberate grade pivot (fixed point), HPF step transients
    need fresh filter state, short resampler runs show the delay offset.
13. `vulkaninfo` prints a benign loader warning about `liblsfg-vk-layer.so`
    (missing `vkGetInstanceProcAddr`); RADV still enumerates fine.
