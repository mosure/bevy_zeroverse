//! On-demand, retained room schematics on the optical application's WGPU device.
//!
//! Add [`SchematicCapturePlugin`], then use [`SchematicSource`] in its
//! [`SchematicCaptureSystems`] set to freeze a live exposure. Keep one
//! [`SchematicRenderer`] per panel/device. Call [`SchematicRenderer::render`] only
//! when the panel needs an update. No editor, optical draw, readback or idle poll
//! is involved. See `examples/offscreen_schematic.rs`.
mod drawing;
mod font;
mod pipeline;
mod source;
pub use source::{
    SchematicCapturePlugin, SchematicCaptureSystems, SchematicExposure, SchematicSource,
    SchematicStamp,
};

use super::{Overlay, Projection, RenderOptions};
use bevy::prelude::{Color, ColorToComponents, Vec2};
use bytemuck::{Pod, Zeroable};
use drawing::Drawing;
use std::{
    ops::Range,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

/// Single-sample format of owned and caller-supplied output textures.
pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// Metadata and same-device GPU view for one submitted drawing. A subsequent
/// draw to this texture overwrites its pixels. Use separate destinations to hold
/// multiple exposures simultaneously.
#[derive(Clone, Debug)]
pub struct SchematicFrame {
    pub stamp: SchematicStamp,
    pub projection: Projection,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub submission: wgpu::SubmissionIndex,
    complete: Arc<AtomicBool>,
}
impl SchematicFrame {
    /// Nonblocking observation of queue completion. Same-queue sampling can
    /// proceed immediately in submission order. Normal device/queue servicing
    /// (the browser event loop on WebGPU) delivers the completion callback.
    pub fn is_complete(&self) -> bool {
        self.complete.load(Ordering::Acquire)
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Vertex {
    position: [f32; 2],
    color: [f32; 4],
    uv: [f32; 2],
}
#[derive(Clone)]
struct Batch {
    shapes: Range<u32>,
    labels: Range<u32>,
}
enum Block {
    Fixed(Batch),
    Moving(usize),
}
#[derive(Default)]
struct Buffer {
    raw: Option<wgpu::Buffer>,
    vertices: Vec<Vertex>,
}
impl Buffer {
    fn append(
        &mut self,
        drawing: Drawing,
        size: Vec2,
        atlas: &mut font::Atlas,
        queue: &wgpu::Queue,
    ) -> Result<Batch, String> {
        let start = self.vertices.len() as u32;
        self.vertices.extend(
            drawing
                .points
                .into_iter()
                .zip(drawing.colors)
                .map(|(p, color)| Vertex {
                    position: [2. * p[0] / size.x, 2. * p[1] / size.y],
                    color,
                    uv: [-1.; 2],
                }),
        );
        let boundary = self.vertices.len() as u32;
        for label in drawing.labels {
            atlas.text(queue, &label, size, &mut self.vertices)?;
        }
        Ok(Batch {
            shapes: start..boundary,
            labels: boundary..self.vertices.len() as u32,
        })
    }
    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), String> {
        let bytes = bytemuck::cast_slice::<_, u8>(&self.vertices);
        let n = (bytes.len() as u64).max(32);
        if n > device.limits().max_buffer_size {
            return Err("schematic exceeds device vertex buffer limit".into());
        }
        if self.raw.as_ref().is_none_or(|b| b.size() < n) {
            self.raw = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("retained schematic vertices"),
                size: n.next_power_of_two().min(device.limits().max_buffer_size),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if !bytes.is_empty() {
            queue.write_buffer(self.raw.as_ref().unwrap(), 0, bytes);
        }
        Ok(())
    }
}

struct Background {
    room: Arc<source::Room>,
    size: [u32; 2],
    labels: bool,
    order: Vec<Block>,
}
struct Attachment {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}
impl Attachment {
    fn new(texture: wgpu::Texture) -> Self {
        let view = texture.create_view(&Default::default());
        Self { texture, view }
    }
}

/// Retains the font atlas, pipeline, static triangles, grow-only vertex buffers
/// and multisample attachment. Only moving batches are uploaded on subsequent
/// exposures of the same room and size. Dropping the renderer releases its cache.
pub struct SchematicRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    group: wgpu::BindGroup,
    atlas: font::Atlas,
    owned: Option<wgpu::Texture>,
    target: Option<Attachment>,
    msaa: Option<Attachment>,
    fixed: Buffer,
    moving: Buffer,
    background: Option<Background>,
}
impl SchematicRenderer {
    /// Pass Bevy's `RenderDevice::wgpu_device()` and `RenderQueue` from the
    /// existing app. This constructor never requests a device or adapter.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let atlas = font::Atlas::new(device);
        let (pipeline, group) = pipeline::pipeline(device, &atlas);
        Self {
            device: device.clone(),
            queue: queue.clone(),
            pipeline,
            group,
            atlas,
            owned: None,
            target: None,
            msaa: None,
            fixed: Default::default(),
            moving: Default::default(),
            background: None,
        }
    }
    fn projection(
        &self,
        e: &SchematicExposure,
        options: &RenderOptions,
    ) -> Result<Projection, String> {
        let p = e.projection(options)?;
        if options.width.max(options.height) > self.device.limits().max_texture_dimension_2d {
            return Err("schematic exceeds device texture size limit".into());
        }
        Ok(p)
    }
    /// Draw into a renderer-owned texture, reused across exposures and rooms of the same dimensions.
    pub fn render(
        &mut self,
        e: &SchematicExposure,
        o: &RenderOptions,
        overlay: &Overlay,
    ) -> Result<SchematicFrame, String> {
        let p = self.projection(e, o)?;
        let size = p.image_size;
        if self
            .owned
            .as_ref()
            .is_none_or(|t| [t.width(), t.height()] != size)
        {
            self.owned = Some(pipeline::texture(&self.device, size, 1));
        }
        self.draw(e, o, overlay, p, self.owned.as_ref().unwrap().clone())
    }
    /// Draw into a caller-owned texture on the same device. It must be single-layer,
    /// single-sample D2 RGBA8 sRGB, with TEXTURE_BINDING and RENDER_ATTACHMENT usage.
    pub fn render_to(
        &mut self,
        target: &wgpu::Texture,
        e: &SchematicExposure,
        o: &RenderOptions,
        overlay: &Overlay,
    ) -> Result<SchematicFrame, String> {
        let p = self.projection(e, o)?;
        if [target.width(), target.height()] != p.image_size
            || target.format() != FORMAT
            || target.dimension() != wgpu::TextureDimension::D2
            || target.depth_or_array_layers() != 1
            || target.sample_count() != 1
            || target.mip_level_count() != 1
            || !target.usage().contains(
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            )
        {
            return Err(
                "schematic target dimensions, format, samples, mip count, or usages do not match"
                    .into(),
            );
        }
        self.draw(e, o, overlay, p, target.clone())
    }
    fn prepare_background(
        &mut self,
        e: &SchematicExposure,
        o: &RenderOptions,
        p: &Projection,
        size: Vec2,
    ) -> Result<(), String> {
        if self.background.as_ref().is_some_and(|b| {
            Arc::ptr_eq(&b.room, &e.room) && b.size == p.image_size && b.labels == o.labels
        }) {
            return Ok(());
        }
        self.background = None;
        self.fixed.vertices.clear();
        let mut order = Vec::new();
        let mut drawing = Drawing::new(o);
        let mut parts = e.room.moving.iter().copied().enumerate().peekable();
        for (i, footprint) in e.room.plan.footprints.iter().enumerate() {
            if let Some(&(index, pos)) = parts.peek() {
                if i == pos {
                    let batch = self
                        .fixed
                        .append(drawing, size, &mut self.atlas, &self.queue)?;
                    order.push(Block::Fixed(batch));
                    order.push(Block::Moving(index));
                    parts.next();
                    drawing = Drawing::new(o);
                    continue;
                }
            }
            drawing.footprint(footprint, p, false, o.labels)?;
        }
        order.push(Block::Fixed(self.fixed.append(
            drawing,
            size,
            &mut self.atlas,
            &self.queue,
        )?));
        self.fixed.upload(&self.device, &self.queue)?;
        self.background = Some(Background {
            room: e.room.clone(),
            size: p.image_size,
            labels: o.labels,
            order,
        });
        Ok(())
    }
    fn draw(
        &mut self,
        e: &SchematicExposure,
        o: &RenderOptions,
        overlay: &Overlay,
        p: Projection,
        texture: wgpu::Texture,
    ) -> Result<SchematicFrame, String> {
        let size = Vec2::new(o.width as f32, o.height as f32);
        self.prepare_background(e, o, &p, size)?;
        self.moving.vertices.clear();
        let mut moving = Vec::with_capacity(e.footprints.len());
        for f in &e.footprints {
            let mut d = Drawing::new(o);
            d.footprint(f, &p, false, o.labels)?;
            moving.push(self.moving.append(d, size, &mut self.atlas, &self.queue)?);
        }
        let mut predictions = Drawing::new(o);
        for f in &overlay.footprints {
            predictions.footprint(f, &p, true, o.labels)?;
        }
        let end = [
            self.moving
                .append(predictions, size, &mut self.atlas, &self.queue)?,
            self.moving.append(
                drawing::legend(e.stamp().seed, o, &p, overlay),
                size,
                &mut self.atlas,
                &self.queue,
            )?,
            self.moving.append(
                drawing::moving(&e.cameras, &e.poses, &p, o, overlay)?,
                size,
                &mut self.atlas,
                &self.queue,
            )?,
        ];
        self.moving.upload(&self.device, &self.queue)?;
        if self.target.as_ref().is_none_or(|t| t.texture != texture) {
            self.target = Some(Attachment::new(texture.clone()));
        }
        if self
            .msaa
            .as_ref()
            .is_none_or(|t| [t.texture.width(), t.texture.height()] != p.image_size)
        {
            self.msaa = Some(Attachment::new(pipeline::texture(
                &self.device,
                p.image_size,
                4,
            )));
        }
        let view = &self.target.as_ref().unwrap().view;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("room schematic"),
            });
        {
            let [r, g, b, a] = Color::srgb(0.953, 0.961, 0.945)
                .to_linear()
                .to_f32_array()
                .map(f64::from);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("room schematic"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.msaa.as_ref().unwrap().view,
                    resolve_target: Some(view),
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a }),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.group, &[]);
            let mut bound = None;
            for text in [false, true] {
                let mut batch = |b: &Batch, fixed: bool| {
                    let range = if text { &b.labels } else { &b.shapes };
                    if range.is_empty() {
                        return;
                    }
                    if bound != Some(fixed) {
                        let buffer = if fixed { &self.fixed } else { &self.moving };
                        pass.set_vertex_buffer(0, buffer.raw.as_ref().unwrap().slice(..));
                        bound = Some(fixed);
                    }
                    pass.draw(range.clone(), 0..1);
                };
                for block in &self.background.as_ref().unwrap().order {
                    match block {
                        Block::Fixed(b) => batch(b, true),
                        Block::Moving(i) => batch(&moving[*i], false),
                    }
                }
                for tail in &end {
                    batch(tail, false);
                }
            }
        }
        let submission = self.queue.submit([encoder.finish()]);
        let complete = Arc::new(AtomicBool::new(false));
        let signal = complete.clone();
        self.queue
            .on_submitted_work_done(move || signal.store(true, Ordering::Release));
        Ok(SchematicFrame {
            stamp: e.stamp(),
            projection: p,
            texture,
            view: view.clone(),
            submission,
            complete,
        })
    }
}

#[cfg(test)]
mod tests;
