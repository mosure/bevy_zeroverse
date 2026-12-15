//! The same embedded face as the archive schematic; cache glyph coverage on the device.
use super::{drawing::Label, Vertex};
use ab_glyph::{point, Font, FontRef, GlyphId, PxScale, ScaleFont};
use bevy::prelude::*;
use std::collections::HashMap;

const SIDE: u32 = 1024;
const CELL: u32 = 32;
const EM: f32 = 24.;
#[derive(Clone, Copy)]
struct Glyph {
    offset: Vec2,
    extent: Vec2,
    uv: Vec2,
    uv_extent: Vec2,
    advance: f32,
}
pub(super) struct Atlas {
    pub texture: wgpu::Texture,
    font: FontRef<'static>,
    glyphs: HashMap<GlyphId, Glyph>,
}
impl Atlas {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            texture: device.create_texture(&wgpu::TextureDescriptor {
                label: Some("schematic glyph atlas"),
                size: wgpu::Extent3d {
                    width: SIDE,
                    height: SIDE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            }),
            font: FontRef::try_from_slice(include_bytes!("../DejaVuSans.ttf"))
                .expect("embedded schematic font"),
            glyphs: HashMap::new(),
        }
    }
    fn glyph(&mut self, queue: &wgpu::Queue, id: GlyphId) -> Result<Glyph, String> {
        if let Some(g) = self.glyphs.get(&id) {
            return Ok(*g);
        }
        let slot = self.glyphs.len() as u32;
        if slot >= (SIDE / CELL).pow(2) {
            return Err("schematic label glyph atlas is full".into());
        }
        let loc = UVec2::new(slot % (SIDE / CELL), slot / (SIDE / CELL)) * CELL;
        let scaled = self.font.as_scaled(PxScale::from(EM));
        let mut g = Glyph {
            offset: Vec2::ZERO,
            extent: Vec2::ZERO,
            uv: Vec2::ZERO,
            uv_extent: Vec2::ZERO,
            advance: scaled.h_advance(id) / EM,
        };
        if let Some(mut outline) = self
            .font
            .outline_glyph(id.with_scale_and_position(EM, point(0., 0.)))
        {
            let mut scale = EM;
            let limit = (CELL - 2) as f32;
            let b = outline.px_bounds();
            if b.width().max(b.height()) > limit {
                scale *= (limit - 1.) / b.width().max(b.height());
                outline = self
                    .font
                    .outline_glyph(id.with_scale_and_position(scale, point(0., 0.)))
                    .ok_or("missing schematic glyph outline")?;
            }
            let b = outline.px_bounds();
            let (w, h) = (b.width() as u32, b.height() as u32);
            if w > CELL - 2 || h > CELL - 2 {
                return Err("schematic glyph exceeds its atlas cell".into());
            }
            let mut pixels = [0u8; (CELL * CELL) as usize];
            outline.draw(|x, y, v| {
                pixels[((y + 1) * CELL + x + 1) as usize] = (255. * v).round() as u8
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: loc.x,
                        y: loc.y,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(CELL),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: CELL,
                    height: CELL,
                    depth_or_array_layers: 1,
                },
            );
            g.offset = Vec2::new(b.min.x, b.min.y) / scale;
            g.extent = Vec2::new(w as f32, h as f32) / scale;
            g.uv = (loc.as_vec2() + Vec2::ONE) / SIDE as f32;
            g.uv_extent = Vec2::new(w as f32, h as f32) / SIDE as f32;
        }
        self.glyphs.insert(id, g);
        Ok(g)
    }
    pub fn text(
        &mut self,
        queue: &wgpu::Queue,
        label: &Label,
        size: Vec2,
        out: &mut Vec<Vertex>,
    ) -> Result<(), String> {
        let color = label.color.to_linear().to_f32_array();
        let mut pen = label.position;
        let mut last = None;
        for ch in label.text.chars() {
            let id = self.font.glyph_id(ch);
            if let Some(prev) = last {
                pen.x += self
                    .font
                    .as_scaled(PxScale::from(label.size))
                    .kern(prev, id);
            }
            let g = self.glyph(queue, id)?;
            if g.extent != Vec2::ZERO {
                let lo = pen + g.offset * label.size;
                let extent = g.extent * label.size;
                for corner in [
                    Vec2::ZERO,
                    Vec2::X,
                    Vec2::ONE,
                    Vec2::ZERO,
                    Vec2::ONE,
                    Vec2::Y,
                ] {
                    let p = (lo + extent * corner) / size * 2. - Vec2::ONE;
                    out.push(Vertex {
                        position: [p.x, -p.y],
                        color,
                        uv: (g.uv + corner * g.uv_extent).to_array(),
                    });
                }
            }
            pen.x += g.advance * label.size;
            last = Some(id);
        }
        Ok(())
    }
}
