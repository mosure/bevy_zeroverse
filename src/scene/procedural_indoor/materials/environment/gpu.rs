//! Once-per-probe IBL convolution. Uses the CPU oracle's exact quadrature and
//! cross-face taps. Only radiance changes between scenes; no host readback.
use super::*;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use wgpu::util::DeviceExt;
mod render;
pub(crate) use render::ReflectionBakePlugin;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;

#[derive(Default)]
struct Status {
    encoded: AtomicBool,
    error: Mutex<Option<String>>,
}
#[derive(Clone)]
pub(crate) struct Request {
    pub images: [Handle<Image>; 2],
    source: Arc<Vec<[f32; 4]>>,
    status: Arc<Status>,
}
impl Request {
    pub(crate) fn ready(&self) -> bool {
        self.status.encoded.load(Ordering::Acquire)
    }
    pub(crate) fn failure(&self) -> Option<String> {
        self.status.error.lock().unwrap().clone()
    }
    pub(crate) fn upload_bytes(&self) -> u64 {
        (self.source.len() * std::mem::size_of::<[f32; 4]>()) as u64
    }
}

fn packed_source(pixels: &[Vec3], version: u32) -> Vec<[f32; 4]> {
    let levels = RadianceMips::room(pixels, version).0;
    let mut packed = Vec::with_capacity(levels.iter().map(|(_, p)| p.len()).sum());
    for (_, level) in levels {
        packed.extend(level.into_iter().map(|p| [p.x, p.y, p.z, 0.]));
    }
    packed
}

pub(crate) fn prepare(
    pixels: Vec<Vec3>,
    version: u32,
    images: &mut impl super::super::super::preparation::AssetStore<Image>,
    requests: &mut super::super::gpu::Requests,
) -> [Handle<Image>; 2] {
    let source = packed_source(&pixels, version);
    let handles = [(16, 1), (SIZE, SIZE.ilog2() + 1)].map(|(size, levels)| {
        let mut image = cube(Vec::new(), size, levels);
        image.data = None;
        image.texture_descriptor.usage |= bevy::render::render_resource::TextureUsages::COPY_SRC;
        images.add(image)
    });
    requests.push_reflection(Request {
        images: handles.clone(),
        source: Arc::new(source),
        status: Arc::default(),
    });
    handles
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Tap {
    pub addresses: [u32; 4],
    pub blend: [f32; 4],
    pub weight_lod: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Pixel {
    pub taps: u32,
    pub offset: u32,
    pub denominator: f32,
    /// Zero copies one source pixel, one diffuse, two specular.
    pub kind: u32,
}
pub(super) struct Copy {
    pub target: usize,
    pub face: u32,
    pub mip: u32,
    pub size: u32,
    pub offset: u64,
    pub stride: u32,
}
pub(super) struct Program {
    pub taps: Vec<Tap>,
    pub pixels: Vec<Pixel>,
    pub copies: Vec<Copy>,
    pub bytes: u64,
}
pub(super) fn layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    (0..4)
        .map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage {
                    read_only: binding != 3,
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect()
}
pub(super) struct Workspace {
    taps: wgpu::Buffer,
    pixels: wgpu::Buffer,
    output: wgpu::Buffer,
    workgroups: u32,
    copies: Vec<Copy>,
}
impl Workspace {
    pub fn new(device: &wgpu::Device) -> Self {
        // Scratch owns one workspace per render device. The staging vectors
        // can be released as soon as the immutable GPU buffers are initialized.
        let program = super::stencil::gpu_program();
        let input = |label, contents| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        Self {
            workgroups: (program.pixels.len() as u32).div_ceil(64),
            copies: program.copies,
            taps: input("IBL quadrature", bytemuck::cast_slice(&program.taps)),
            pixels: input("IBL destinations", bytemuck::cast_slice(&program.pixels)),
            output: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("IBL scratch"),
                size: program.bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
        }
    }
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        source: &[[f32; 4]],
        images: [&wgpu::Texture; 2],
    ) {
        let source = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("IBL radiance"),
            contents: bytemuck::cast_slice(source),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let buffers = [&source, &self.taps, &self.pixels, &self.output];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(binding, b)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("IBL convolution"),
            layout,
            entries: &entries,
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("IBL convolution"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups(self.workgroups, 1, 1);
        }
        for c in &self.copies {
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.output,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: c.offset,
                        bytes_per_row: Some(c.stride),
                        rows_per_image: Some(c.size),
                    },
                },
                wgpu::TexelCopyTextureInfo {
                    texture: images[c.target],
                    mip_level: c.mip,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: c.face,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: c.size,
                    height: c.size,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
}
