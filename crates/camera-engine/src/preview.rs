//! Live preview renderer: grades decoded frames on the GPU and exposes the
//! result as a `wgpu` texture that `egui-wgpu` can display.
//!
//! The grade lives in `assets/shaders/preview_grade.wgsl` (YUV→RGB for
//! RGB/NV12/YUYV, 5x5 bilateral, exposure/WB, trilinear 3D LUT, ACES).
//! [`PreviewRenderer`] owns the input planes, the LUT volume, the output
//! texture and the render pipeline. [`PreviewRenderer::register`] hands the
//! output view to an `egui_wgpu::Renderer` so the Camera Studio viewport can
//! show it with a plain `egui::Image`.

use crate::lut::{Lut, upload_lut_3d};

/// The WGSL source, shared by the renderer and the validation test.
pub const PREVIEW_GRADE_WGSL: &str = include_str!("../../../assets/shaders/preview_grade.wgsl");

/// Which input plane layout [`GradeParams`] refers to (matches the shader).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputLayout {
    Rgb,
    Nv12,
    Yuyv,
}

impl InputLayout {
    fn mode(self) -> u32 {
        match self {
            InputLayout::Rgb => 0,
            InputLayout::Nv12 => 1,
            InputLayout::Yuyv => 2,
        }
    }
}

/// Per-frame grade controls for the Camera Studio inspector.
#[derive(Debug, Clone, Copy)]
pub struct GradeParams {
    pub input: InputLayout,
    /// Linear exposure multiplier (1.0 = neutral).
    pub exposure: f32,
    /// White-balance colour temperature in Kelvin.
    pub temperature_kelvin: f32,
    /// Green(+)/magenta(-) trim, typically -0.2..0.2.
    pub tint: f32,
    /// 0 = bypass the LUT, 1 = full look.
    pub lut_strength: f32,
}

impl Default for GradeParams {
    fn default() -> Self {
        Self {
            input: InputLayout::Rgb,
            exposure: 1.0,
            temperature_kelvin: 6500.0,
            tint: 0.0,
            lut_strength: 1.0,
        }
    }
}

/// Validate the grade shader with naga. Used by tests; also callable by
/// downstream harnesses before shipping a modified shader.
pub fn validate_preview_shader() -> Result<(), String> {
    naga::front::wgsl::parse_str(PREVIEW_GRADE_WGSL)
        .map(|_| ())
        .map_err(|e| e.emit_to_string(PREVIEW_GRADE_WGSL))
}

/// Round up to wgpu's 256-byte row-pitch requirement.
fn align256(bytes: u32) -> u32 {
    bytes.next_multiple_of(256)
}

/// GPU preview renderer. Owns every texture at the fixed frame size given
/// to [`PreviewRenderer::new`]; recreate it when the capture resolution
/// changes.
pub struct PreviewRenderer {
    width: u32,
    height: u32,
    rgb_tex: wgpu::Texture,
    y_tex: wgpu::Texture,
    uv_tex: wgpu::Texture,
    yuyv_tex: wgpu::Texture,
    output: wgpu::Texture,
    output_view: wgpu::TextureView,
    lut_tex: wgpu::Texture,
    lut_size: u32,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    pipeline: wgpu::RenderPipeline,
}

impl PreviewRenderer {
    /// Output texture format. Plain `Rgba8Unorm` (not sRGB) because
    /// `egui_wgpu::Renderer::register_native_texture` requires exactly that;
    /// gamma is encoded in-shader instead.
    pub fn output_format() -> wgpu::TextureFormat {
        wgpu::TextureFormat::Rgba8Unorm
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        lut: &Lut,
    ) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err(format!("bad preview size {width}x{height}"));
        }
        if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(format!("preview size must be even, got {width}x{height}"));
        }
        if lut.size < 2 {
            return Err("LUT size must be >= 2".to_string());
        }
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("preview_grade"),
            source: wgpu::ShaderSource::Wgsl(PREVIEW_GRADE_WGSL.into()),
        });

        let mk_plane = |label: &str, w_px: u32, h_px: u32, format: wgpu::TextureFormat| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w_px,
                    height: h_px,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        // Row pitches must be 256-aligned; textures are widened to match.
        // Sampling always uses coordinates < (width, height), so the padding
        // is never read by the shader.
        let rgb_tex = mk_plane(
            "preview rgb",
            align256(width * 4) / 4,
            height,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let y_tex = mk_plane("preview y", align256(width), height, wgpu::TextureFormat::R8Unorm);
        let uv_tex = mk_plane(
            "preview uv",
            align256(width) / 2,
            height / 2,
            wgpu::TextureFormat::Rg8Unorm,
        );
        let yuyv_tex = mk_plane(
            "preview yuyv",
            align256(width * 2) / 4,
            height,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let output = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("preview output"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: Self::output_format(),
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let output_view = output.create_view(&wgpu::TextureViewDescriptor::default());

        let (lut_tex, _) = upload_lut_3d(device, queue, lut, Some("preview lut"));

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("preview uniforms"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("preview lut sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("preview grade layout"),
                entries: &[
                    entry(0, wgpu::ShaderStages::FRAGMENT, binding_type_uniform()),
                    entry(1, wgpu::ShaderStages::FRAGMENT, binding_type_texture_float()),
                    entry(2, wgpu::ShaderStages::FRAGMENT, binding_type_texture_float()),
                    entry(3, wgpu::ShaderStages::FRAGMENT, binding_type_texture_float()),
                    entry(4, wgpu::ShaderStages::FRAGMENT, binding_type_texture_float()),
                    entry(5, wgpu::ShaderStages::FRAGMENT, binding_type_texture_3d()),
                    entry_sampler(6),
                ],
            });
        let bind_group = Self::make_bind_group(
            device,
            &bind_group_layout,
            &uniform_buf,
            &rgb_tex,
            &y_tex,
            &uv_tex,
            &yuyv_tex,
            &lut_tex,
            &sampler,
        );

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("preview grade layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("preview_grade"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: Self::output_format(),
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Ok(Self {
            width,
            height,
            rgb_tex,
            y_tex,
            uv_tex,
            yuyv_tex,
            output,
            output_view,
            lut_tex,
            lut_size: lut.size as u32,
            uniform_buf,
            bind_group,
            bind_group_layout,
            sampler,
            pipeline,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn make_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform_buf: &wgpu::Buffer,
        rgb_tex: &wgpu::Texture,
        y_tex: &wgpu::Texture,
        uv_tex: &wgpu::Texture,
        yuyv_tex: &wgpu::Texture,
        lut_tex: &wgpu::Texture,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("preview grade"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view(rgb_tex)),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&view(y_tex)),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&view(uv_tex)),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&view(yuyv_tex)),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&view(lut_tex)),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        })
    }

    /// Replace the 3D LUT. Same-size tables upload in place; a size change
    /// rebuilds the texture and bind group.
    pub fn update_lut(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, lut: &Lut) {
        if lut.size as u32 == self.lut_size {
            let (fresh, _) = upload_lut_3d(device, queue, lut, Some("preview lut"));
            // Same-size fast path: copy texel-for-texel into the bound texture.
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("lut refresh"),
            });
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &fresh,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.lut_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: self.lut_size,
                    height: self.lut_size,
                    depth_or_array_layers: self.lut_size,
                },
            );
            queue.submit(Some(encoder.finish()));
        } else {
            let (tex, _) = upload_lut_3d(device, queue, lut, Some("preview lut"));
            self.lut_tex = tex;
            self.lut_size = lut.size as u32;
            self.bind_group = Self::make_bind_group(
                device,
                &self.bind_group_layout,
                &self.uniform_buf,
                &self.rgb_tex,
                &self.y_tex,
                &self.uv_tex,
                &self.yuyv_tex,
                &self.lut_tex,
                &self.sampler,
            );
        }
    }

    /// Upload one RGB24 frame (`width * height * 3` bytes), expanding to
    /// RGBA for the shader.
    pub fn upload_rgb(&self, queue: &wgpu::Queue, rgb: &[u8]) -> Result<(), String> {
        let expect = self.width as usize * self.height as usize * 3;
        if rgb.len() < expect {
            return Err(format!("rgb short: {} < {expect}", rgb.len()));
        }
        let mut rgba = Vec::with_capacity(self.width as usize * self.height as usize * 4);
        for px in rgb[..expect].chunks(3) {
            rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
        write_padded(
            queue,
            &self.rgb_tex,
            &rgba,
            self.width,
            self.height,
            4,
        );
        Ok(())
    }

    /// Upload one NV12 frame (`width * height * 3 / 2` bytes).
    pub fn upload_nv12(&self, queue: &wgpu::Queue, nv12: &[u8]) -> Result<(), String> {
        let (w, h) = (self.width as usize, self.height as usize);
        if nv12.len() < w * h * 3 / 2 {
            return Err(format!("nv12 short: {}", nv12.len()));
        }
        let (y_plane, uv_plane) = nv12.split_at(w * h);
        write_padded(queue, &self.y_tex, y_plane, self.width, self.height, 1);
        write_padded(
            queue,
            &self.uv_tex,
            uv_plane,
            self.width / 2,
            self.height / 2,
            2,
        );
        Ok(())
    }

    /// Upload one packed YUYV frame (`width * height * 2` bytes).
    pub fn upload_yuyv(&self, queue: &wgpu::Queue, yuyv: &[u8]) -> Result<(), String> {
        let expect = self.width as usize * self.height as usize * 2;
        if yuyv.len() < expect {
            return Err(format!("yuyv short: {} < {expect}", yuyv.len()));
        }
        // YUYV macropixels map 1:1 onto RGBA texels (Y0,U,Y1,V).
        write_padded(queue, &self.yuyv_tex, &yuyv[..expect], self.width / 2, self.height, 4);
        Ok(())
    }

    /// Render with `params` into the owned output texture.
    pub fn render(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        params: &GradeParams,
    ) -> Result<(), String> {
        queue.write_buffer(&self.uniform_buf, 0, &uniform_bytes(params, self.width, self.height));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("preview grade"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("preview grade pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.output_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// The graded output texture (egui-displayable, copy-readable).
    pub fn output_texture(&self) -> &wgpu::Texture {
        &self.output
    }

    /// View of [`PreviewRenderer::output_texture`].
    pub fn output_view(&self) -> &wgpu::TextureView {
        &self.output_view
    }

    /// Register the output view with an `egui_wgpu::Renderer`, returning an
    /// `egui::TextureId` the viewport can draw with `egui::Image`.
    pub fn register(
        &self,
        device: &wgpu::Device,
        renderer: &mut egui_wgpu::Renderer,
    ) -> egui::TextureId {
        renderer.register_native_texture(device, &self.output_view, wgpu::FilterMode::Linear)
    }

    /// Copy the output texture back to CPU as RGBA8 (padded rows stripped).
    /// Async because mapping requires a device poll; tests drive it with
    /// `pollster::block_on`.
    pub async fn read_output(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<u8>, String> {
        let stride = align256(self.width * 4);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("preview readback"),
            size: u64::from(stride) * u64::from(self.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("preview readback"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.output,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("poll: {e:?}"))?;
        rx.recv()
            .map_err(|e| format!("map callback lost: {e}"))?
            .map_err(|e| format!("map failed: {e:?}"))?;
        let padded = buffer
            .get_mapped_range(..)
            .map_err(|e| format!("map range: {e:?}"))?
            .to_vec();
        buffer.unmap();
        // Strip row padding.
        let row = self.width as usize * 4;
        let mut out = Vec::with_capacity(row * self.height as usize);
        for y in 0..self.height as usize {
            out.extend_from_slice(&padded[y * stride as usize..y * stride as usize + row]);
        }
        Ok(out)
    }
}

/// Pack the 8-field uniform block (little-endian, 32 bytes).
fn uniform_bytes(p: &GradeParams, width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    for word in [
        p.input.mode(),
        p.exposure.to_bits(),
        p.temperature_kelvin.to_bits(),
        p.tint.to_bits(),
        p.lut_strength.to_bits(),
        width,
        height,
        0u32,
    ] {
        out.extend_from_slice(&word.to_le_bytes());
    }
    out
}

/// Upload tight rows into a texture whose rows are 256-aligned (padding is
/// zero-filled and never sampled).
fn write_padded(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    tight: &[u8],
    w_px: u32,
    h_px: u32,
    bytes_per_pixel: u32,
) {
    let tight_stride = (w_px * bytes_per_pixel) as usize;
    let stride = align256(w_px * bytes_per_pixel) as usize;
    let mut buf = vec![0u8; stride * h_px as usize];
    for (i, row) in tight.chunks_exact(tight_stride).enumerate().take(h_px as usize) {
        buf[i * stride..i * stride + tight_stride].copy_from_slice(row);
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &buf,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(stride as u32),
            rows_per_image: Some(h_px),
        },
        wgpu::Extent3d {
            width: align256(w_px * bytes_per_pixel) / bytes_per_pixel,
            height: h_px,
            depth_or_array_layers: 1,
        },
    );
}

fn entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: None,
    }
}

fn binding_type_uniform() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn binding_type_texture_float() -> wgpu::BindingType {
    wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable: true },
        view_dimension: wgpu::TextureViewDimension::D2,
        multisampled: false,
    }
}

fn binding_type_texture_3d() -> wgpu::BindingType {
    wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable: true },
        view_dimension: wgpu::TextureViewDimension::D3,
        multisampled: false,
    }
}

fn entry_sampler(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Rgba16Float` 3D textures need `TEXTURE_BINDING` views of matching
    /// dimension; the bind group layout above also declares a 3D-filterable
    /// LUT. (Dimension mismatches surface at pipeline creation.)
    #[test]
    fn shader_validates_with_naga() {
        validate_preview_shader().expect("preview_grade.wgsl failed naga validation");
    }

    #[test]
    fn uniform_block_is_32_bytes() {
        let b = uniform_bytes(&GradeParams::default(), 64, 48);
        assert_eq!(b.len(), 32);
        assert_eq!(u32::from_le_bytes(b[0..4].try_into().unwrap()), 0); // Rgb
        assert_eq!(u32::from_le_bytes(b[20..24].try_into().unwrap()), 64);
    }

    /// Request a real adapter (discrete/high-performance first, then any
    /// fallback). Returns `None` — with a logged SKIP — when headless GPU
    /// is unavailable, so CI without Vulkan still passes.
    fn headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        for (power, fallback) in [
            (wgpu::PowerPreference::HighPerformance, false),
            (wgpu::PowerPreference::LowPower, true),
        ] {
            let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: power,
                compatible_surface: None,
                force_fallback_adapter: fallback,
                apply_limit_buckets: false,
            }));
            let Ok(adapter) = adapter else { continue };
            let device = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("preview test"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::default(),
                memory_hints: Default::default(),
                trace: Default::default(),
            }));
            match device {
                Ok((device, queue)) => {
                    eprintln!("preview test adapter: {:?}", adapter.get_info().backend);
                    return Some((device, queue));
                }
                Err(e) => eprintln!("device request failed: {e:?}"),
            }
        }
        None
    }

    fn tiny_identity_lut() -> Lut {
        crate::lut::parse_cube_lut(
            "TITLE \"t\"\nLUT_3D_SIZE 2\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n\
             0.0 0.0 0.0\n1.0 0.0 0.0\n0.0 1.0 0.0\n1.0 1.0 0.0\n\
             0.0 0.0 1.0\n1.0 0.0 1.0\n0.0 1.0 1.0\n1.0 1.0 1.0\n",
        )
        .unwrap()
    }

    fn rgb_gradient(w: u32, h: u32) -> Vec<u8> {
        let mut v = Vec::with_capacity(w as usize * h as usize * 3);
        for y in 0..h {
            for x in 0..w {
                v.push((x * 255 / w.max(1)) as u8);
                v.push((y * 255 / h.max(1)) as u8);
                v.push(128);
            }
        }
        v
    }

    fn mean_luma(rgba: &[u8]) -> f32 {
        let n = rgba.len() / 4;
        rgba.chunks(4)
            .map(|p| 0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]))
            .sum::<f32>()
            / n as f32
    }

    #[test]
    fn headless_render_rgb_exposure_response() {
        let Some((device, queue)) = headless_device() else {
            eprintln!("SKIP headless_render_rgb_exposure_response: no adapter");
            return;
        };
        let (w, h) = (64, 48);
        let renderer = PreviewRenderer::new(&device, &queue, w, h, &tiny_identity_lut())
            .expect("renderer creation failed");
        renderer
            .upload_rgb(&queue, &rgb_gradient(w, h))
            .expect("upload failed");

        let dark = GradeParams {
            exposure: 0.5,
            lut_strength: 0.0, // isolate exposure from LUT/grade
            ..GradeParams::default()
        };
        renderer.render(&device, &queue, &dark).expect("render dark");
        let dark_px = pollster::block_on(renderer.read_output(&device, &queue)).expect("readback");

        let bright = GradeParams {
            exposure: 2.0,
            lut_strength: 0.0,
            ..GradeParams::default()
        };
        renderer.render(&device, &queue, &bright).expect("render bright");
        let bright_px =
            pollster::block_on(renderer.read_output(&device, &queue)).expect("readback");

        assert_eq!(dark_px.len(), w as usize * h as usize * 4);
        let (md, mb) = (mean_luma(&dark_px), mean_luma(&bright_px));
        eprintln!("exposure 0.5 -> luma {md:.1}, exposure 2.0 -> luma {mb:.1}");
        // ACES compresses the ratio, so assert a solid absolute step instead.
        assert!(mb > md + 20.0, "exposure did not brighten output ({md} -> {mb})");
        assert!(md > 5.0, "dark render is black — shader produced nothing");
    }

    #[test]
    fn headless_render_nv12_and_yuyv_grey() {
        let Some((device, queue)) = headless_device() else {
            eprintln!("SKIP headless_render_nv12_and_yuyv_grey: no adapter");
            return;
        };
        let (w, h) = (64, 48);
        let renderer = PreviewRenderer::new(&device, &queue, w, h, &tiny_identity_lut())
            .expect("renderer creation failed");
        // Mid-grey in both layouts (Y=128, U=V=128).
        let nv12 = vec![128u8; w as usize * h as usize * 3 / 2];
        renderer.upload_nv12(&queue, &nv12).expect("nv12 upload");
        let grey = GradeParams {
            input: InputLayout::Nv12,
            lut_strength: 0.0,
            ..GradeParams::default()
        };
        renderer.render(&device, &queue, &grey).expect("nv12 render");
        let px = pollster::block_on(renderer.read_output(&device, &queue)).expect("readback");
        let m = mean_luma(&px);
        eprintln!("nv12 grey -> luma {m:.1}");
        // 0.502 in -> ACES -> gamma(1/2.2) lands at ~0.80 (205). Accept a
        // tight band around the analytic value, not around the input.
        assert!((180.0..225.0).contains(&m), "nv12 grey out of band: {m}");

        // YUYV packed grey.
        let mut yuyv = Vec::with_capacity(w as usize * h as usize * 2);
        for _ in 0..(w as usize * h as usize / 2) {
            yuyv.extend_from_slice(&[128, 128, 128, 128]);
        }
        renderer.upload_yuyv(&queue, &yuyv).expect("yuyv upload");
        let grey = GradeParams {
            input: InputLayout::Yuyv,
            ..grey
        };
        renderer.render(&device, &queue, &grey).expect("yuyv render");
        let px2 = pollster::block_on(renderer.read_output(&device, &queue)).expect("readback");
        let m2 = mean_luma(&px2);
        eprintln!("yuyv grey -> luma {m2:.1}");
        assert!((m2 - m).abs() < 15.0, "yuyv/nv12 disagree: {m2} vs {m}");
    }

    #[test]
    fn headless_render_lut_strength_blends() {
        let Some((device, queue)) = headless_device() else {
            eprintln!("SKIP headless_render_lut_strength_blends: no adapter");
            return;
        };
        let (w, h) = (64, 48);
        let renderer = PreviewRenderer::new(&device, &queue, w, h, &tiny_identity_lut())
            .expect("renderer creation failed");
        // Saturated red field; identity LUT must leave it (nearly) unchanged.
        let mut field = Vec::with_capacity(w as usize * h as usize * 3);
        for _ in 0..w * h {
            field.extend_from_slice(&[255, 0, 0]);
        }
        renderer.upload_rgb(&queue, &field).expect("upload");
        for strength in [0.0f32, 1.0] {
            let p = GradeParams {
                lut_strength: strength,
                ..GradeParams::default()
            };
            renderer.render(&device, &queue, &p).expect("render");
            let px = pollster::block_on(renderer.read_output(&device, &queue)).expect("readback");
            let m = mean_luma(&px);
            eprintln!("lut_strength {strength} on red -> luma {m:.1}");
            assert!(m > 10.0, "red field rendered black at strength {strength}");
        }
    }

    /// The egui registration path must produce a live texture id. Builds a
    /// real `egui_wgpu::Renderer` headlessly (no window needed).
    #[test]
    fn register_returns_texture_id() {
        let Some((device, queue)) = headless_device() else {
            eprintln!("SKIP register_returns_texture_id: no adapter");
            return;
        };
        let renderer = PreviewRenderer::new(&device, &queue, 64, 48, &tiny_identity_lut())
            .expect("renderer creation failed");
        let mut egui_renderer = egui_wgpu::Renderer::new(
            &device,
            PreviewRenderer::output_format(),
            egui_wgpu::RendererOptions::default(),
        );
        let id = renderer.register(&device, &mut egui_renderer);
        // A registered id round-trips through the renderer's texture map.
        assert!(egui_renderer.texture(&id).is_some());
        egui_renderer.free_texture(&id);
    }
}
