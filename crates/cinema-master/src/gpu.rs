//! Headless wgpu compute runner for M5 shader tests (and the CPU-fallback
//! path of the pipeline): real Vulkan/RADV execution on synthetic textures,
//! with numeric assertions on the pixels that come back.
//!
//! Binding convention shared by all three cinema shaders (`@group(0)`):
//! `0..N` read-only RGBA8 storage textures (shader inputs, in order),
//! then one write-only RGBA8 storage texture (output), then one uniform
//! buffer, then optionally one read-only storage buffer (e.g. the 3D LUT).

use std::sync::mpsc::channel;
use std::time::Duration;

use wgpu::{
    BindGroupEntry, BindGroupLayoutEntry, BindingResource, BindingType, BufferBindingType,
    BufferDescriptor, BufferUsages, ComputePassDescriptor, ComputePipelineDescriptor,
    Extent3d, Origin3d, PipelineCompilationOptions, ShaderModuleDescriptor, ShaderSource,
    StorageTextureAccess, TexelCopyBufferLayout, TexelCopyTextureInfo, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureViewDimension,
};

/// Live headless device + queue.
pub struct Headless {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// Human-readable adapter name (e.g. `AMD Radeon 880M (RADV STRIX1)`).
    pub adapter_name: String,
}

fn block_on<F: std::future::Future>(f: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("test tokio runtime")
        .block_on(f)
}

/// Open the high-performance adapter without any display handle. Fails with a
/// message (never panics) when no GPU is available.
pub fn headless() -> Result<Headless, String> {
    let instance = wgpu::Instance::new(
        wgpu::InstanceDescriptor::new_without_display_handle_from_env(),
    );
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .map_err(|e| format!("no usable GPU adapter: {e:?}"))?;
    let adapter_name = adapter.get_info().name;
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: None,
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        experimental_features: wgpu::ExperimentalFeatures::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .map_err(|e| format!("request_device failed: {e:?}"))?;
    Ok(Headless {
        device,
        queue,
        adapter_name,
    })
}

/// Encode `f32` values as little-endian bytes for a uniform buffer.
pub fn uniform_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Encode mixed u32 words + f32 values (u32s re-interpreted as f32 bits).
pub fn uniform_mixed(words: &[u32], values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity((words.len() + values.len()) * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Uniform buffer for `temporal_denoise.wgsl`, field order exact.
pub fn uniform_denoise(
    w: u32,
    h: u32,
    temporal_strength: f32,
    spatial_sigma: f32,
    motion_sensitivity: f32,
    low_light_boost: f32,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    put_u32(&mut out, w);
    put_u32(&mut out, h);
    put_f32(&mut out, temporal_strength);
    put_f32(&mut out, spatial_sigma);
    put_f32(&mut out, motion_sensitivity);
    put_f32(&mut out, low_light_boost);
    put_f32(&mut out, 0.0);
    put_f32(&mut out, 0.0);
    out
}

/// Uniform buffer for `optical_bokeh.wgsl`, field order exact.
pub fn uniform_bokeh(
    w: u32,
    h: u32,
    focus_depth: f32,
    focus_range: f32,
    max_coc: f32,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    put_u32(&mut out, w);
    put_u32(&mut out, h);
    put_f32(&mut out, focus_depth);
    put_f32(&mut out, focus_range);
    put_f32(&mut out, max_coc);
    put_f32(&mut out, 0.0);
    put_f32(&mut out, 0.0);
    put_f32(&mut out, 0.0);
    out
}

/// Uniform buffer for `film_finish.wgsl`, field order exact
/// (note `frame_seed` is a u32 word between two f32s).
pub fn uniform_finish(
    w: u32,
    h: u32,
    lut_size: u32,
    grain_amount: f32,
    frame_seed: u32,
    vignette: f32,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    put_u32(&mut out, w);
    put_u32(&mut out, h);
    put_u32(&mut out, lut_size);
    put_f32(&mut out, grain_amount);
    put_u32(&mut out, frame_seed);
    put_f32(&mut out, vignette);
    put_f32(&mut out, 0.0);
    put_f32(&mut out, 0.0);
    out
}

fn align_up(v: u32, align: u32) -> u32 {
    v.div_ceil(align) * align
}

/// A compiled cinema compute pass, reusable across frames: the shader
/// module, bind-group layout, and pipeline are built ONCE, while textures,
/// bind groups, and the readback buffer are created per `run` call (frames
/// differ in content and sometimes in size).
pub struct PreparedPass {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    n_inputs: u32,
    with_extra: bool,
}

impl PreparedPass {
    /// Compile `shader_src` for `n_inputs` read-only RGBA8 inputs
    /// (+ output + uniform, + an extra read-only storage buffer when
    /// `with_extra`).
    pub fn new(
        h: &Headless,
        shader_src: &str,
        n_inputs: usize,
        with_extra: bool,
    ) -> Result<Self, String> {
        let device = h.device.clone();
        let queue = h.queue.clone();
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("m5-shader"),
            source: ShaderSource::Wgsl(shader_src.into()),
        });
        let n_in = n_inputs as u32;
        let mut layout_entries: Vec<BindGroupLayoutEntry> = Vec::new();
        for i in 0..n_in {
            layout_entries.push(BindGroupLayoutEntry {
                binding: i,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: BindingType::StorageTexture {
                    access: StorageTextureAccess::ReadOnly,
                    format: TextureFormat::Rgba8Unorm,
                    view_dimension: TextureViewDimension::D2,
                },
                count: None,
            });
        }
        layout_entries.push(BindGroupLayoutEntry {
            binding: n_in,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: BindingType::StorageTexture {
                access: StorageTextureAccess::WriteOnly,
                format: TextureFormat::Rgba8Unorm,
                view_dimension: TextureViewDimension::D2,
            },
            count: None,
        });
        layout_entries.push(BindGroupLayoutEntry {
            binding: n_in + 1,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        if with_extra {
            layout_entries.push(BindGroupLayoutEntry {
                binding: n_in + 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("m5-layout"),
            entries: &layout_entries,
        });
        let pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("m5-pipe-layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("m5-pipe"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: PipelineCompilationOptions::default(),
            cache: None,
        });
        Ok(Self {
            device,
            queue,
            pipeline,
            layout,
            n_inputs: n_in,
            with_extra,
        })
    }

    /// Run the pass over RGBA8 `inputs` (`width*height*4` bytes each).
    pub fn run(
        &self,
        width: u32,
        height: u32,
        inputs: &[&[u8]],
        uniform: &[u8],
        extra_ro: Option<&[u8]>,
    ) -> Result<Vec<u8>, String> {
        assert!(width > 0 && height > 0, "empty dispatch");
        assert_eq!(inputs.len() as u32, self.n_inputs, "input count mismatch");
        if self.with_extra {
            assert!(extra_ro.is_some(), "pass needs the extra storage buffer");
        }
        for (i, input) in inputs.iter().enumerate() {
            assert_eq!(
                input.len(),
                (width * height * 4) as usize,
                "input {i} has wrong byte length"
            );
        }
        let device = &self.device;
        let queue = &self.queue;

        let tex_desc = TextureDescriptor {
            label: Some("m5-tex"),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::STORAGE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        };
        let mut views = Vec::with_capacity(inputs.len());
        for input in inputs.iter() {
            let tex = device.create_texture(&TextureDescriptor {
                label: Some("m5-in"),
                ..tex_desc.clone()
            });
            queue.write_texture(
                TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: Origin3d::ZERO,
                    aspect: TextureAspect::All,
                },
                input,
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: Some(height),
                },
                Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            views.push(tex.create_view(&wgpu::TextureViewDescriptor::default()));
        }

        let out_tex = device.create_texture(&TextureDescriptor {
            label: Some("m5-out"),
            usage: TextureUsages::STORAGE_BINDING | TextureUsages::COPY_SRC,
            ..tex_desc.clone()
        });
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let uniform_buf = device.create_buffer(&BufferDescriptor {
            label: Some("m5-uniform"),
            size: uniform.len().max(16) as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&uniform_buf, 0, uniform);

        let extra_buf = extra_ro.map(|bytes| {
            let buf = device.create_buffer(&BufferDescriptor {
                label: Some("m5-extra"),
                size: bytes.len().max(16) as u64,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buf, 0, bytes);
            buf
        });

        let n_in = self.n_inputs;
        let mut group_entries: Vec<BindGroupEntry> = Vec::new();
        for (i, view) in views.iter().enumerate() {
            group_entries.push(BindGroupEntry {
                binding: i as u32,
                resource: BindingResource::TextureView(view),
            });
        }
        group_entries.push(BindGroupEntry {
            binding: n_in,
            resource: BindingResource::TextureView(&out_view),
        });
        group_entries.push(BindGroupEntry {
            binding: n_in + 1,
            resource: uniform_buf.as_entire_binding(),
        });
        if let Some(buf) = extra_buf.as_ref() {
            group_entries.push(BindGroupEntry {
                binding: n_in + 2,
                resource: buf.as_entire_binding(),
            });
        }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("m5-group"),
            layout: &self.layout,
            entries: &group_entries,
        });

        let padded_row = align_up(width * 4, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let readback = device.create_buffer(&BufferDescriptor {
            label: Some("m5-readback"),
            size: (padded_row * height) as u64,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("m5-enc"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("m5-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        encoder.copy_texture_to_buffer(
            TexelCopyTextureInfo {
                texture: &out_tex,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_secs(60)),
            })
            .map_err(|e| format!("device poll failed: {e:?}"))?;

        let slice = readback.slice(..);
        let (tx, rx) = channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_secs(60)),
            })
            .map_err(|e| format!("map poll failed: {e:?}"))?;
        rx.recv()
            .map_err(|e| format!("map callback lost: {e}"))?
            .map_err(|e| format!("map_async failed: {e:?}"))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("get_mapped_range failed: {e:?}"))?;
        let mut out = vec![0u8; (width * height * 4) as usize];
        for y in 0..height as usize {
            let src_off = y * padded_row as usize;
            let dst_off = y * width as usize * 4;
            out[dst_off..dst_off + width as usize * 4]
                .copy_from_slice(&mapped[src_off..src_off + width as usize * 4]);
        }
        drop(mapped);
        readback.unmap();
        Ok(out)
    }
}

/// Run a cinema compute shader over RGBA8 input frames (compiles the pass
/// fresh; for per-frame work prefer [`PreparedPass`]).
///
/// * `inputs` — one RGBA8 byte buffer (`width*height*4`) per read-only input.
/// * `uniform` — raw bytes for the trailing uniform buffer.
/// * `extra_ro` — optional raw bytes for a trailing read-only storage buffer.
pub fn run_compute_rgba8(
    h: &Headless,
    shader_src: &str,
    width: u32,
    height: u32,
    inputs: &[&[u8]],
    uniform: &[u8],
    extra_ro: Option<&[u8]>,
) -> Result<Vec<u8>, String> {
    let pass = PreparedPass::new(h, shader_src, inputs.len(), extra_ro.is_some())?;
    pass.run(width, height, inputs, uniform, extra_ro)
}

/// Mean luma of an RGBA8 frame (Rec.709). The pipeline uses this for the
/// low-light gate (Zero-DCE++ would run when mean luma < 0.35).
pub fn mean_luma_rgba8(pixels: &[u8]) -> f32 {
    assert!(pixels.len().is_multiple_of(4), "not RGBA8");
    if pixels.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for px in pixels.as_chunks::<4>().0.iter() {
        sum += 0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1])
            + 0.0722 * f64::from(px[2]);
    }
    (sum / (pixels.len() / 4) as f64 / 255.0) as f32
}

/// Variance of the per-pixel luma residual `a - b` (both RGBA8, same size).
pub fn residual_variance(a: &[u8], b: &[u8]) -> f32 {
    assert_eq!(a.len(), b.len());
    let n = a.len() / 4;
    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
        let la = 0.2126 * f64::from(pa[0]) + 0.7152 * f64::from(pa[1])
            + 0.0722 * f64::from(pa[2]);
        let lb = 0.2126 * f64::from(pb[0]) + 0.7152 * f64::from(pb[1])
            + 0.0722 * f64::from(pb[2]);
        let d = (la - lb) / 255.0;
        sum += d;
        sum2 += d * d;
    }
    let n = n as f64;
    (sum2 / n - (sum / n).powi(2)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wgsl::{FILM_FINISH_WGSL, OPTICAL_BOKEH_WGSL, TEMPORAL_DENOISE_WGSL};

    /// Deterministic LCG so test textures are reproducible without `rand`.
    struct Lcg(u64);

    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f32) / (u32::MAX as f32)
        }
        fn next_gauss(&mut self) -> f32 {
            // Box-Muller.
            let u1 = self.next_f32().max(1e-6);
            let u2 = self.next_f32();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
        }
    }

    fn open_headless() -> Headless {
        headless().expect("M5 shader tests need a real GPU (Vulkan/RADV on host)")
    }

    #[test]
    fn headless_device_opens_on_host_gpu() {
        let h = open_headless();
        assert!(!h.adapter_name.is_empty(), "adapter has no name");
        eprintln!("M5 tests running on adapter: {}", h.adapter_name);
    }

    #[test]
    fn passthrough_copy_is_byte_exact() {
        let h = open_headless();
        let src = r#"
@group(0) @binding(0) var src_tex: texture_storage_2d<rgba8unorm, read>;
@group(0) @binding(1) var dst_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> dims: vec2<u32>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    textureStore(dst_tex, vec2<i32>(gid.xy), textureLoad(src_tex, vec2<i32>(gid.xy)));
}
"#;
        let w = 37u32;
        let hh = 23u32;
        let mut rng = Lcg(0x1234);
        let input: Vec<u8> = (0..w * hh * 4).map(|_| (rng.next_f32() * 255.0) as u8).collect();
        let uniform = uniform_mixed(&[w, hh], &[]);
        let out = run_compute_rgba8(&h, src, w, hh, &[&input], &uniform, None).unwrap();
        assert_eq!(out, input, "runner itself must be lossless");
    }

    #[test]
    fn denoise_reduces_noise_variance_without_blurring_edges() {
        let h = open_headless();
        let w = 64u32;
        let hh = 64u32;

        // Clean scene: horizontal ramp + a hard vertical step edge at x=32.
        let mut clean = vec![0u8; (w * hh * 4) as usize];
        for y in 0..hh {
            for x in 0..w {
                let edge = if x < 32 { 51u8 } else { 204u8 };
                let ramp = (x as f32 / 63.0 * 20.0) as u8;
                let v = edge.saturating_add(ramp);
                let o = ((y * w + x) * 4) as usize;
                clean[o] = v;
                clean[o + 1] = v;
                clean[o + 2] = v;
                clean[o + 3] = 255;
            }
        }
        // Noisy current frame (sigma ~ 18/255), previous = clean (no motion).
        let mut rng = Lcg(0xD9E);
        let mut noisy = Vec::with_capacity(clean.len());
        for px in clean.as_chunks::<4>().0.iter() {
            let n = (rng.next_gauss() * 18.0).round() as i32;
            noisy.extend(
                px.iter()
                    .take(3)
                    .map(|v| (i32::from(*v) + n).clamp(0, 255) as u8),
            );
            noisy.push(255);
        }

        let before = residual_variance(&noisy, &clean);
        assert!(before > 1e-4, "test bug: no noise added ({before})");

        let uniform = uniform_mixed(
            &[w, hh],
            &[0.55, 0.08, 200.0, 0.0, 0.0, 0.0],
        );
        let out =
            run_compute_rgba8(&h, TEMPORAL_DENOISE_WGSL, w, hh, &[&noisy, &clean], &uniform, None)
                .unwrap();
        let after = residual_variance(&out, &clean);
        assert!(
            after < before * 0.6,
            "denoiser did not reduce variance: {before:.6} -> {after:.6}"
        );

        // Edge preservation: mean step across x=32 must survive.
        let mean_side = |img: &[u8], x0: u32, x1: u32| -> f32 {
            let mut s = 0.0f64;
            let mut n = 0u64;
            for y in 0..hh {
                for x in x0..x1 {
                    let o = ((y * w + x) * 4) as usize;
                    s += f64::from(img[o]);
                    n += 1;
                }
            }
            (s / n as f64 / 255.0) as f32
        };
        let step = mean_side(&out, 40, 56) - mean_side(&out, 8, 24);
        assert!(
            step > 0.45,
            "denoiser blurred the step edge away (contrast {step:.3})"
        );
        // Alpha untouched.
        assert!(out.as_chunks::<4>().0.iter().all(|px| px[3] == 255));
    }

    #[test]
    fn bokeh_keeps_subject_sharp_and_blurs_far_depth() {
        let h = open_headless();
        let w = 64u32;
        let hh = 64u32;
        // High-frequency color noise everywhere.
        let mut rng = Lcg(0xB04E4);
        let mut color = vec![0u8; (w * hh * 4) as usize];
        for px in color.as_chunks_mut::<4>().0.iter_mut() {
            for slot in px.iter_mut().take(3) {
                *slot = (rng.next_f32() * 255.0) as u8;
            }
            px[3] = 255;
        }
        // Depth: subject square at 0.3, background at 1.0.
        let mut depth = vec![0u8; (w * hh * 4) as usize];
        for y in 0..hh {
            for x in 0..w {
                let o = ((y * w + x) * 4) as usize;
                let d = if (20..44).contains(&x) && (20..44).contains(&y) {
                    77u8 // ~= 0.3
                } else {
                    255u8
                };
                depth[o] = d;
                depth[o + 1] = d;
                depth[o + 2] = d;
                depth[o + 3] = 255;
            }
        }
        let uniform = uniform_mixed(&[w, hh], &[0.3, 0.05, 6.0, 0.0, 0.0, 0.0]);
        let out =
            run_compute_rgba8(&h, OPTICAL_BOKEH_WGSL, w, hh, &[&color, &depth], &uniform, None)
                .unwrap();

        // Subject pixels are an exact copy (CoC = 0 inside the focus slab).
        for y in 24..40 {
            for x in 24..40 {
                let o = ((y * w + x) * 4) as usize;
                assert_eq!(
                    &out[o..o + 4],
                    &color[o..o + 4],
                    "subject pixel ({x},{y}) changed by bokeh"
                );
            }
        }
        // Background is blurred: its local variance collapses.
        let var_region = |img: &[u8], x0: u32, x1: u32, y0: u32, y1: u32| -> f32 {
            let mut v = Vec::new();
            for y in y0..y1 {
                for x in x0..x1 {
                    let o = ((y * w + x) * 4) as usize;
                    v.extend_from_slice(&img[o..o + 3]);
                }
            }
            let mean = v.iter().map(|b| f32::from(*b)).sum::<f32>() / v.len() as f32;
            v.iter()
                .map(|b| (f32::from(*b) - mean).powi(2))
                .sum::<f32>()
                / v.len() as f32
        };
        let bg_in = var_region(&color, 0, 12, 0, 12);
        let bg_out = var_region(&out, 0, 12, 0, 12);
        assert!(
            bg_out < bg_in * 0.5,
            "background not blurred: {bg_in:.1} -> {bg_out:.1}"
        );
        // Alpha forced to 1 everywhere.
        assert!(out.as_chunks::<4>().0.iter().all(|px| px[3] == 255));
    }

    /// CPU mirror of the shader's Narkowicz ACES fit (f32, same constants).
    fn aces_cpu(x: f32) -> f32 {
        ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
    }

    /// Encode a `size^3` identity LUT as shader-ready f32 bytes (rgba rows).
    fn identity_lut_bytes(size: u32) -> Vec<u8> {
        let mut out = Vec::new();
        for b in 0..size {
            for g in 0..size {
                for r in 0..size {
                    let n = size - 1;
                    for v in [r, g, b] {
                        out.extend_from_slice(&(v as f32 / n as f32).to_le_bytes());
                    }
                    out.extend_from_slice(&1f32.to_le_bytes());
                }
            }
        }
        out
    }

    #[test]
    fn film_finish_applies_lut_aces_grain_deterministically() {
        let h = open_headless();
        let w = 32u32;
        let hh = 32u32;
        // Smooth gradient frame (avoids banding-driven flakiness).
        let mut color = vec![0u8; (w * hh * 4) as usize];
        for y in 0..hh {
            for x in 0..w {
                let o = ((y * w + x) * 4) as usize;
                color[o] = (x as f32 / 31.0 * 255.0) as u8;
                color[o + 1] = (y as f32 / 31.0 * 255.0) as u8;
                color[o + 2] = 128;
                color[o + 3] = 255;
            }
        }
        let lut = identity_lut_bytes(2);

        // Identity LUT + no grain/vignette must equal CPU ACES within 8-bit rounding.
        let uniform = uniform_finish(w, hh, 2, 0.0, 7, 0.0);
        let out = run_compute_rgba8(&h, FILM_FINISH_WGSL, w, hh, &[&color], &uniform, Some(&lut))
            .unwrap();
        let mut max_err = 0u8;
        for (i, px) in out.as_chunks::<4>().0.iter().enumerate() {
            for c in 0..3 {
                let expect = (aces_cpu(f32::from(color[i * 4 + c]) / 255.0) * 255.0).round() as u8;
                max_err = max_err.max(px[c].abs_diff(expect));
            }
        }
        // rgba8 store/load rounding: allow 2 LSB.
        assert!(max_err <= 2, "LUT/ACES mismatch: max err {max_err} LSB");

        // Determinism: identical seed -> bit-identical output with grain on.
        let grainy = uniform_finish(w, hh, 2, 0.05, 7, 0.0);
        let a = run_compute_rgba8(&h, FILM_FINISH_WGSL, w, hh, &[&color], &grainy, Some(&lut))
            .unwrap();
        let b = run_compute_rgba8(&h, FILM_FINISH_WGSL, w, hh, &[&color], &grainy, Some(&lut))
            .unwrap();
        assert_eq!(a, b, "same seed must give bit-identical grain");

        // Grain raises variance by ~amount^2/3 (uniform in [-a, +a]).
        let diff_var = {
            let n = a.len() / 4;
            let mut s = 0.0f64;
            for (pa, po) in a.as_chunks::<4>().0.iter().zip(out.as_chunks::<4>().0.iter()) {
                let d = (f64::from(pa[0]) - f64::from(po[0])) / 255.0;
                s += d * d;
            }
            s / n as f64
        };
        assert!(
            (0.0002..0.003).contains(&diff_var),
            "grain variance {diff_var:.6} far from expected ~0.00083"
        );

        // Vignette darkens corners vs center.
        let vig = uniform_finish(w, hh, 2, 0.0, 7, 1.0);
        let v = run_compute_rgba8(&h, FILM_FINISH_WGSL, w, hh, &[&color], &vig, Some(&lut))
            .unwrap();
        let lum = |img: &[u8], x: u32, y: u32| -> f32 {
            let o = ((y * w + x) * 4) as usize;
            (f32::from(img[o]) + f32::from(img[o + 1]) + f32::from(img[o + 2])) / 3.0
        };
        let corner = lum(&v, 0, 0);
        let center = lum(&v, 16, 16);
        assert!(
            corner < center * 0.95,
            "vignette missing: corner {corner:.1} vs center {center:.1}"
        );
        assert!(v.as_chunks::<4>().0.iter().all(|px| px[3] == 255));
    }

    #[test]
    fn mean_luma_matches_known_values() {
        let white = vec![255u8; 64 * 4];
        assert!((mean_luma_rgba8(&white) - 1.0).abs() < 1e-6);
        let black = vec![0u8; 64 * 4];
        assert_eq!(mean_luma_rgba8(&black), 0.0);
        // Pure green ~= 0.7152.
        let mut green = vec![0u8; 4 * 4];
        for px in green.as_chunks_mut::<4>().0.iter_mut() {
            px[1] = 255;
            px[3] = 255;
        }
        assert!((mean_luma_rgba8(&green) - 0.7152).abs() < 1e-4);
    }
}
