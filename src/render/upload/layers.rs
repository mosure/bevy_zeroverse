//! One allocation and copy per mip for compatible immutable room maps.
//! Every material still sees its own 2D view and original sampler. No atlas
//! coordinates, filtering across maps or additional pixels are introduced.
use super::*;
use crate::scene::procedural_indoor::preparation::IndoorImageUploads;
use bevy::{
    asset::RenderAssetUsages,
    render::{Extract, ExtractSchedule},
};
use std::collections::{HashMap, HashSet};

const MAX_BATCH_BYTES: u64 = 16 << 20;
const MAX_LAYERS: usize = 64;

#[derive(Resource, Default)]
pub(super) struct Candidates(HashSet<AssetId<Image>>);

pub(super) fn install(app: &mut App) {
    let Some(args) = app
        .world()
        .get_resource::<crate::app::BevyZeroverseConfig>()
    else {
        return;
    };
    if !args.headless || !args.image_copiers || args.editor {
        return;
    }
    app.init_resource::<IndoorImageUploads>();
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        render
            .init_resource::<Candidates>()
            .add_systems(ExtractSchedule, extract);
    }
}

fn extract(source: Extract<Res<IndoorImageUploads>>, mut candidates: ResMut<Candidates>) {
    candidates.0.clear();
    candidates.0.extend(source.0.iter().copied());
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    size: Extent3d,
    levels: u32,
    format: TextureFormat,
    usage: TextureUsages,
    pixels: bool,
}

impl Key {
    fn new(image: &Image) -> Option<Self> {
        let d = &image.texture_descriptor;
        if image.asset_usage != RenderAssetUsages::RENDER_WORLD
            || d.size.width == 0
            || d.size.height == 0
            || image.copy_on_resize
            || image.texture_view_descriptor.is_some()
            || d.dimension != TextureDimension::D2
            || d.size.depth_or_array_layers != 1
            || d.sample_count != 1
            || !d.view_formats.is_empty()
            || !matches!(
                d.format,
                TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb
            )
            || !d
                .usage
                .contains(TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST)
            || d.usage
                .intersects(TextureUsages::STORAGE_BINDING | TextureUsages::RENDER_ATTACHMENT)
            || (image.data.is_none() && !d.usage.contains(TextureUsages::COPY_SRC))
        {
            return None;
        }
        Some(Self {
            size: d.size,
            levels: d.mip_level_count,
            format: d.format,
            usage: d.usage,
            pixels: image.data.is_some(),
        })
    }
}

fn capacity(stride: u64, limits: &wgpu::Limits) -> usize {
    (MAX_BATCH_BYTES.min(limits.max_buffer_size) / stride)
        .min(MAX_LAYERS as u64)
        .min(u64::from(limits.max_texture_array_layers)) as usize
}

impl Candidates {
    pub(super) fn upload(
        &self,
        extracted: &mut ExtractedAssets<GpuImage>,
        assets: &mut RenderAssets<GpuImage>,
        uploads: &mut Uploads,
    ) {
        if self.0.is_empty() {
            return;
        }
        let mut groups: HashMap<Key, Vec<usize>> = HashMap::new();
        for (i, (id, image)) in extracted.extracted.iter().enumerate() {
            if self.0.contains(id) && !extracted.removed.contains(id) && assets.get(*id).is_none() {
                if let Some(key) = Key::new(image) {
                    groups.entry(key).or_default().push(i);
                }
            }
        }
        let mut uploaded = HashSet::new();
        for (key, mut indices) in groups {
            let first = &extracted.extracted[indices[0]].1;
            let (regions, stride) = if key.pixels {
                let Some(plan) = plan(first) else {
                    continue;
                };
                let len = first.data.as_ref().unwrap().len();
                indices.retain(|&i| {
                    extracted.extracted[i]
                        .1
                        .data
                        .as_ref()
                        .is_some_and(|bytes| bytes.len() == len)
                });
                plan
            } else {
                // GPU programs write their results directly into these layers.
                // Bound the allocation with a conservative full mip-chain size.
                (
                    Vec::new(),
                    (u64::from(key.size.width) * u64::from(key.size.height)).saturating_mul(8),
                )
            };
            let count = capacity(stride, &uploads.device.limits());
            if count < 2 {
                continue;
            }
            for batch in indices.chunks(count) {
                if batch.len() < 2 {
                    continue;
                }
                let layers = batch.len() as u32;
                let mut desc = first.texture_descriptor.clone();
                desc.size.depth_or_array_layers = layers;
                let texture = uploads.device.create_texture(&desc);
                if key.pixels {
                    let sources = batch
                        .iter()
                        .map(|&i| extracted.extracted[i].1.data.as_deref().unwrap());
                    uploads.copy(&texture, &regions, stride, sources);
                }
                for (layer, &index) in batch.iter().enumerate() {
                    let (id, image) = &extracted.extracted[index];
                    assets.insert(
                        *id,
                        uploads.image(texture.clone(), image, Some(layer as u32)),
                    );
                    uploaded.insert(*id);
                }
            }
        }
        if !uploaded.is_empty() {
            extracted.extracted.retain(|(id, _)| !uploaded.contains(id));
        }
    }
}

#[cfg(test)]
mod tests;
