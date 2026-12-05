//! wgpu pill renderer + glyphon text layer shared by both windowing backends.
//!
//! [`PillRenderer`] draws the `notch_pill.wgsl` fullscreen-triangle pill
//! (opaque `#000`, transparent outside, voice glow, top fade, vignette).
//! [`TextLayer`] owns the glyphon atlas/viewport/renderer plus one
//! single-line [`Buffer`] per visible script line and the countdown numeral.

use std::borrow::Cow;

use glyphon::{
    Attrs, Buffer, Cache, Color, FontSystem, Metrics, Resolution, Shaping, SwashCache, TextArea,
    TextAtlas, TextBounds, TextRenderer, Viewport, cosmic_text::Align,
};

use crate::shader::NOTCH_PILL_WGSL;
use crate::text::{ACTIVE_RGB, SPOKEN_RGB};

/// Mirror of the WGSL `PillUniforms` block: 48 bytes, 16-byte aligned.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PillUniforms {
    pub resolution: [f32; 2],
    pub radius: f32,
    pub voice_energy: f32,
    pub glow_color: [f32; 3],
    pub top_fade_px: f32,
    pub time_s: f32,
    pub pad0: f32,
    pub pad1: f32,
}

impl PillUniforms {
    pub const SIZE: u64 = 48;

    pub fn new(
        width: f32,
        height: f32,
        radius: f32,
        voice_energy: f32,
        glow_color: [f32; 3],
        top_fade_px: f32,
        time_s: f32,
    ) -> Self {
        Self {
            resolution: [width, height],
            radius,
            voice_energy: voice_energy.clamp(0.0, 1.0),
            glow_color,
            top_fade_px,
            time_s,
            pad0: 0.0,
            pad1: 0.0,
        }
    }

    pub fn as_bytes(&self) -> [u8; 48] {
        let mut out = [0u8; 48];
        let mut w = |off: usize, v: f32| out[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        w(0, self.resolution[0]);
        w(4, self.resolution[1]);
        w(8, self.radius);
        w(12, self.voice_energy);
        w(16, self.glow_color[0]);
        w(20, self.glow_color[1]);
        w(24, self.glow_color[2]);
        w(28, self.top_fade_px);
        w(32, self.time_s);
        out
    }
}

/// One line of text to draw this frame.
#[derive(Debug, Clone)]
pub struct TextItem {
    pub text: String,
    pub x: f32,
    pub y: f32,
    /// Buffer width the text is centered in (pill width for script lines,
    /// button size for micro-chrome).
    pub width: f32,
    pub font_size: f32,
    pub spoken: bool,
    /// Extra per-item alpha multiplier (countdown decay, chrome fade).
    pub alpha: f32,
}

impl TextItem {
    fn color(&self) -> Color {
        let (r, g, b) = if self.spoken { SPOKEN_RGB } else { ACTIVE_RGB };
        Color::rgba(r, g, b, (self.alpha.clamp(0.0, 1.0) * 255.0) as u8)
    }
}

/// Draws the pill background. Text is drawn by [`TextLayer`] afterwards in the
/// same render pass.
pub struct PillRenderer {
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    uniform_buf: wgpu::Buffer,
}

impl PillRenderer {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("notch_pill"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(NOTCH_PILL_WGSL)),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("notch_pill uniforms layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("notch_pill uniforms"),
            size: PillUniforms::SIZE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("notch_pill uniforms"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("notch_pill layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("notch_pill"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self { pipeline, bind_group, uniform_buf }
    }

    pub fn set_uniforms(&self, queue: &wgpu::Queue, u: &PillUniforms) {
        queue.write_buffer(&self.uniform_buf, 0, &u.as_bytes());
    }

    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Glyphon text layer: font system, atlas, viewport, renderer, line buffers.
pub struct TextLayer {
    font_system: FontSystem,
    cache: Cache,
    swash: SwashCache,
    atlas: TextAtlas,
    viewport: Viewport,
    renderer: TextRenderer,
    buffers: Vec<Buffer>,
}

impl TextLayer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
    ) -> Self {
        let font_system = FontSystem::new();
        let cache = Cache::new(device);
        let mut atlas = TextAtlas::new(device, queue, &cache, format);
        let viewport = Viewport::new(device, &cache);
        let renderer = TextRenderer::new(&mut atlas, device, wgpu::MultisampleState::default(), None);
        Self {
            font_system,
            cache,
            swash: SwashCache::new(),
            atlas,
            viewport,
            renderer,
            buffers: Vec::new(),
        }
    }

    /// Rebuild line buffers and prepare glyphs for `items` at `resolution`.
    /// Must be followed by [`TextLayer::render`] inside the same frame's pass.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        items: &[TextItem],
    ) {
        self.viewport.update(queue, Resolution { width: width.max(1), height: height.max(1) });
        while self.buffers.len() < items.len() {
            self.buffers.push(Buffer::new(&mut self.font_system, Metrics::new(22.0, 26.0)));
        }
        let mut areas: Vec<TextArea<'_>> = Vec::with_capacity(items.len());
        for (buf, item) in self.buffers.iter_mut().zip(items.iter()) {
            let mut borrowed = buf.borrow_with(&mut self.font_system);
            borrowed.set_metrics(Metrics::new(item.font_size, item.font_size * 1.2));
            borrowed.set_size(Some(item.width.max(1.0)), None);
            borrowed.set_text(
                &item.text,
                &Attrs::new(),
                Shaping::Advanced,
                Some(Align::Center),
            );
            borrowed.shape_until_scroll(false);
            areas.push(TextArea {
                buffer: buf,
                left: item.x,
                top: item.y,
                scale: 1.0,
                bounds: TextBounds {
                    left: 0,
                    top: 0,
                    right: width as i32,
                    bottom: height as i32,
                },
                default_color: item.color(),
                custom_glyphs: &[],
            });
        }
        // Buffers beyond items.len() are simply not referenced this frame.
        let _ = &self.cache;
        if self
            .renderer
            .prepare(
                device,
                queue,
                &mut self.font_system,
                &mut self.atlas,
                &self.viewport,
                areas,
                &mut self.swash,
            )
            .is_err()
        {
            // Atlas pressure / transient GPU allocation failure: trim and let
            // the next frame rebuild. Never panic in the render loop.
            self.atlas.trim();
        }
    }

    pub fn render<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
    ) -> Result<(), glyphon::RenderError> {
        self.renderer.render(&self.atlas, &self.viewport, pass)
    }
}

/// Acquire the next swapchain texture, or `None` when the frame must be
/// skipped (timeout / occluded / lost / outdated — the caller reconfigures
/// and retries next frame).
pub fn acquire_frame(surface: &wgpu::Surface<'_>) -> Option<wgpu::SurfaceTexture> {
    match surface.get_current_texture() {
        wgpu::CurrentSurfaceTexture::Success(f)
        | wgpu::CurrentSurfaceTexture::Suboptimal(f) => Some(f),
        _ => None,
    }
}

/// Submit `encoder` and present `frame`. wgpu 30 presents through the queue.
pub fn present_frame(
    queue: &wgpu::Queue,
    frame: wgpu::SurfaceTexture,
    encoder: wgpu::CommandEncoder,
) {
    queue.submit(Some(encoder.finish()));
    queue.present(frame);
}
/// Bring up a wgpu device+queue on the best available adapter (Vulkan on this
/// host). Headless-safe: no surface required. Shared by both backends.
pub fn block_on_gpu() -> (wgpu::Device, wgpu::Queue) {
    let instance = crate::gpu::shared_wgpu_instance();
    let (_, device, queue, _) = block_on_gpu_inner(&instance, None);
    (device, queue)
}

/// Bring up device+queue from `instance`, tuned for `surface`, returning the
/// sRGB-capable surface format the renderer should use.
///
/// `surface` MUST have been created from this same `instance`: mixing
/// instances is a wgpu validation panic (`SurfaceId` from another registry).
pub fn device_for_surface(
    instance: &wgpu::Instance,
    surface: &wgpu::Surface<'_>,
) -> (wgpu::Adapter, wgpu::Device, wgpu::Queue, wgpu::TextureFormat) {
    block_on_gpu_inner(instance, Some(surface))
}

fn block_on_gpu_inner(
    instance: &wgpu::Instance,
    compatible: Option<&wgpu::Surface<'_>>,
) -> (wgpu::Adapter, wgpu::Device, wgpu::Queue, wgpu::TextureFormat) {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio current-thread runtime for wgpu bring-up");
    rt.block_on(async {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: compatible,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .expect("no usable GPU adapter (need Vulkan/Metal/DX12)");
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("lenspeak-notch"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::default(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await
            .expect("wgpu device request failed");
        let format = match compatible {
            Some(s) => pick_format(s.get_capabilities(&adapter)),
            None => wgpu::TextureFormat::Bgra8UnormSrgb,
        };
        (adapter, device, queue, format)
    })
}

/// Prefer an sRGB surface format so glyphon text matches the pill shader.
fn pick_format(caps: wgpu::SurfaceCapabilities) -> wgpu::TextureFormat {
    caps.formats
        .iter()
        .copied()
        .find(|f| f.is_srgb())
        .unwrap_or(caps.formats[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniforms_are_48_bytes() {
        let u = PillUniforms::new(380.0, 120.0, 22.0, 0.5, [1.0, 0.5, 0.0], 24.0, 1.0);
        let b = u.as_bytes();
        assert_eq!(b.len(), 48);
        assert_eq!(f32::from_ne_bytes([b[0], b[1], b[2], b[3]]), 380.0);
        assert_eq!(f32::from_ne_bytes([b[12], b[13], b[14], b[15]]), 0.5);
        // Energy clamped.
        let u = PillUniforms::new(380.0, 120.0, 22.0, 9.0, [0.0, 0.0, 0.0], 24.0, 0.0);
        assert_eq!(f32::from_ne_bytes(u.as_bytes()[12..16].try_into().unwrap()), 1.0);
    }
}
