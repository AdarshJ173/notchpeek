# WGSL shaders — owned by M4 (`camera-engine`) and M5 (`cinema-master`)

M1 intentionally ships no shader sources: each file below is written,
naga-validated, and tested by its owning milestone.

| File | Owner | Purpose |
|---|---|---|
| `notch_pill.wgsl` | M3 `overlay-notch` | SDF pill, glow, countdown, spring-composited text |
| `preview_grade.wgsl` | M4 `camera-engine` | YUV→RGB, 5×5 bilateral, exposure/WB, trilinear 3D LUT, ACES |
| `temporal_denoise.wgsl` | M5 `cinema-master` | Pass 1 temporal denoise (+Zero-DCE++ gate) |
| `optical_bokeh.wgsl` | M5 `cinema-master` | Pass 2 RVM + Depth-Anything-V2 bokeh |
| `film_finish.wgsl` | M5 `cinema-master` | Pass 5 ACES + `.cube` + vignette + deterministic grain |

Validation rule (M5): every shader must pass `cinema_master::validate_wgsl`
in `cargo test` before it ships.
