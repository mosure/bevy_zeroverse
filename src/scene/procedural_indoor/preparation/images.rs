//! Ownership of generated image data at the CPU-to-renderer boundary.
use super::super::materials::gpu::Requests;
use super::{residency::FutureAssets, StagedAssets};
use bevy::{asset::RenderAssetUsages, prelude::*};

/// Policy for new renderer-owned indoor jobs. Set this resource before the
/// first update if an embedded consumer needs the original CPU texels.
/// The standalone `prepare_indoor` API always returns the full source data.
#[derive(Resource, Clone, Copy, Default, Debug, PartialEq, Eq)]
pub enum IndoorImagePolicy {
    /// Bevy moves the completed pixels to the renderer during extraction.
    #[default]
    UploadOnce,
    /// Keep CPU pixels alongside their render-world images.
    KeepCpuCopy,
}

impl IndoorImagePolicy {
    pub(super) fn apply(self, images: &mut StagedAssets<Image>, bakes: &Requests) {
        if self == Self::UploadOnce {
            // The material, motion and diffuse transport builders have finished
            // reading these maps. Preserve explicit usage and live render targets.
            for (_, image) in images.entries.values_mut() {
                if image.asset_usage == RenderAssetUsages::all() && image.data.is_some() {
                    image.asset_usage = RenderAssetUsages::RENDER_WORLD;
                }
            }
            // Only the GPU material kernel knows how to address an individual
            // layer. Other empty images (probes, render targets) stay separate.
            for handle in bakes.materials().iter().flat_map(|request| &request.images) {
                let Some(image) = images.get_mut(handle) else {
                    continue;
                };
                if image.asset_usage == RenderAssetUsages::all() {
                    image.asset_usage = RenderAssetUsages::RENDER_WORLD;
                }
            }
        }
    }
}

/// Permit only the immutable images that the capture engine installs on this
/// update. IDs do not own the maps and are cleared before each regeneration.
#[derive(Resource, Default)]
pub(crate) struct IndoorImageUploads(pub Vec<AssetId<Image>>);

impl IndoorImageUploads {
    pub(in crate::scene::procedural_indoor) fn record(&mut self, images: &StagedAssets<Image>) {
        self.0.extend(images.entries.keys().copied());
    }
}

/// Main-world image ownership at one sampling instant. Includes shared assets
/// and render targets. GPU texture counts and byte budgets are separate metrics.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct ImageResidency {
    pub image_count: usize,
    pub cpu_pixel_bytes: u64,
    pub future_image_count: usize,
    pub future_cpu_pixel_bytes: u64,
}

impl ImageResidency {
    /// Inspect the installed images, including the native capture lookahead.
    /// Uncommitted worker jobs and in-flight GPU transfers are excluded.
    pub fn snapshot(world: &World) -> Self {
        let mut result = Self::default();
        let Some(images) = world.get_resource::<Assets<Image>>() else {
            return result;
        };
        let future = world.get_resource::<FutureAssets>();
        for (id, image) in images.iter() {
            let bytes = image.data.as_ref().map_or(0, |data| data.len() as u64);
            result.image_count += 1;
            result.cpu_pixel_bytes += bytes;
            if future.is_some_and(|assets| assets.images.contains(&id)) {
                result.future_image_count += 1;
                result.future_cpu_pixel_bytes += bytes;
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::preparation::AssetStore;
    use bevy::render::{render_asset::RenderAsset, texture::GpuImage};

    #[test]
    fn upload_moves_pixels_once_and_preserves_cpu_consumers_and_descriptors() {
        let mut world = World::new();
        world.init_resource::<Assets<Image>>();
        let mut staged = StagedAssets::new(world.resource::<Assets<Image>>());
        let original = Image::default();
        let handle = staged.add(original.clone());
        let cpu_only = staged.add(Image {
            asset_usage: RenderAssetUsages::MAIN_WORLD,
            ..original.clone()
        });
        let destination = staged.add(Image {
            data: None,
            ..original.clone()
        });
        IndoorImagePolicy::KeepCpuCopy.apply(&mut staged, &Requests::default());
        assert_eq!(
            staged.get(&handle).unwrap().asset_usage,
            RenderAssetUsages::all()
        );
        IndoorImagePolicy::default().apply(&mut staged, &Requests::default());
        assert_eq!(
            staged.get(&cpu_only).unwrap().asset_usage,
            RenderAssetUsages::MAIN_WORLD
        );
        assert_eq!(
            staged.get(&destination).unwrap().asset_usage,
            RenderAssetUsages::all()
        );
        staged.commit(&mut world.resource_mut::<Assets<Image>>());
        world.init_resource::<FutureAssets>();
        world
            .resource_mut::<FutureAssets>()
            .images
            .insert(handle.id());
        let before = ImageResidency::snapshot(&world);
        assert_eq!((before.image_count, before.future_image_count), (3, 1));
        assert!(before.future_cpu_pixel_bytes > 0);
        let mut images = world.resource_mut::<Assets<Image>>();
        let image = images.get_mut_untracked(&handle).unwrap();
        assert_eq!(image.asset_usage, RenderAssetUsages::RENDER_WORLD);
        let extracted = GpuImage::take_gpu_data(image, None).unwrap();
        assert_eq!(extracted.data, original.data);
        assert_eq!(image.texture_descriptor, original.texture_descriptor);
        assert!(image.data.is_none());
        let after = ImageResidency::snapshot(&world);
        assert_eq!(after.future_cpu_pixel_bytes, 0);
        assert_eq!(
            after.cpu_pixel_bytes,
            before.cpu_pixel_bytes - before.future_cpu_pixel_bytes
        );
    }
}
