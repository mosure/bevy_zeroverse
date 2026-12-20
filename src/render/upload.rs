//! Pack complete initial mip chains into a staging buffer. Browser WebGPU avoids
//! synchronous queue.writeTexture calls per mip. Native Vulkan avoids large
//! libc copies into uncached BAR mappings.
use bevy::{
    image::ImageSampler,
    prelude::*,
    render::{
        render_asset::{
            prepare_assets, ExtractedAssets, RenderAssetBytesPerFrameLimiter, RenderAssets,
        },
        render_resource::*,
        renderer::{RenderAdapterInfo, RenderDevice, RenderQueue},
        texture::GpuImage,
        Render, RenderApp, RenderSystems,
    },
};

#[cfg(all(test, not(target_arch = "wasm32")))]
mod replay;

#[cfg(not(target_arch = "wasm32"))]
mod layers;

/// Fixed-size copies stay below libc's ERMS threshold. The opaque destination
/// prevents LLVM coalescing the loop back into one large memcpy. Safe slices
/// preserve all alignment/tail cases; no CPU features, unsafe stores or env vars.
#[cfg(target_arch = "x86_64")]
pub(super) fn copy_upload(destination: wgpu::WriteOnly<'_, [u8]>, source: &[u8]) {
    assert_eq!(destination.len(), source.len());
    let (dst, mut dst_tail) = destination.into_chunks::<256>();
    let (src, src_tail) = source.as_chunks::<256>();
    for (dst, src) in dst.into_iter().zip(src) {
        std::hint::black_box(dst).write(*src);
    }
    dst_tail.copy_from_slice(src_tail);
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) fn copy_upload(mut destination: wgpu::WriteOnly<'_, [u8]>, source: &[u8]) {
    destination.copy_from_slice(source);
}

pub(super) fn install(app: &mut App) {
    let Some(adapter) = app.world().get_resource::<RenderAdapterInfo>() else {
        return;
    };
    #[cfg(target_arch = "wasm32")]
    let supported = adapter.backend == wgpu::Backend::BrowserWebGpu;
    #[cfg(not(target_arch = "wasm32"))]
    let supported = adapter.vendor == 0x10de && adapter.backend == wgpu::Backend::Vulkan;
    if !supported {
        return;
    }
    #[cfg(not(target_arch = "wasm32"))]
    layers::install(app);
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        render.add_systems(
            Render,
            upload_images
                .after(super::material_aliases::RememberSamplers)
                .in_set(RenderSystems::PrepareAssets)
                .before(prepare_assets::<GpuImage>),
        );
    }
}

#[derive(Debug)]
struct CopyRegion {
    source: usize,
    destination: u64,
    row_bytes: u32,
    row_pitch: u32,
    size: Extent3d,
    layer: u32,
    mip: u32,
}

/// Only complete initial, uncompressed color images take this path. Bevy keeps
/// ownership of removals, updates, resizing, unsupported formats and byte budgets.
fn plan(image: &Image) -> Option<(Vec<CopyRegion>, u64)> {
    let desc = &image.texture_descriptor;
    let data = image.data.as_ref()?;
    if desc.dimension != TextureDimension::D2
        || desc.sample_count != 1
        || image.copy_on_resize
        || !matches!(
            desc.format,
            TextureFormat::Rgba8Unorm
                | TextureFormat::Rgba8UnormSrgb
                | TextureFormat::Rgba16Float
                | TextureFormat::Rgba32Float
        )
    {
        return None;
    }
    let block = desc.format.block_copy_size(None)?;
    let (outer, inner) = match image.data_order {
        wgpu::util::TextureDataOrder::LayerMajor => {
            (desc.size.depth_or_array_layers, desc.mip_level_count)
        }
        wgpu::util::TextureDataOrder::MipMajor => {
            (desc.mip_level_count, desc.size.depth_or_array_layers)
        }
    };
    let mut regions = Vec::new();
    let (mut source, mut destination) = (0usize, 0u64);
    for a in 0..outer {
        for b in 0..inner {
            let (layer, mip) = match image.data_order {
                wgpu::util::TextureDataOrder::LayerMajor => (a, b),
                wgpu::util::TextureDataOrder::MipMajor => (b, a),
            };
            let mut size = desc.mip_level_size(mip)?;
            size.depth_or_array_layers = 1;
            let row_bytes = size.width.checked_mul(block)?;
            let row_pitch = row_bytes.checked_add(255)? / 256 * 256;
            regions.push(CopyRegion {
                source,
                destination,
                row_bytes,
                row_pitch,
                size,
                layer,
                mip,
            });
            source = source.checked_add((row_bytes as usize).checked_mul(size.height as usize)?)?;
            destination = destination.checked_add(u64::from(row_pitch) * u64::from(size.height))?;
        }
    }
    (source == data.len() && destination > 0).then_some((regions, destination))
}

impl CopyRegion {
    /// A single source may have its own array layers. When we combine
    /// single-layer images the staging order is mip, then image, then row.
    fn offset(&self, count: u32, index: u32) -> u64 {
        self.destination * u64::from(count)
            + u64::from(self.row_pitch) * u64::from(self.size.height) * u64::from(index)
    }
}

#[cfg(test)]
fn pack(destination: wgpu::WriteOnly<'_, [u8]>, source: &[u8], regions: &[CopyRegion]) {
    pack_batch(destination, std::iter::once(source), regions);
}

fn pack_batch<'a>(
    mut destination: wgpu::WriteOnly<'_, [u8]>,
    sources: impl ExactSizeIterator<Item = &'a [u8]>,
    regions: &[CopyRegion],
) {
    let count = sources.len() as u32;
    for (index, data) in sources.enumerate() {
        for region in regions {
            let at = region.offset(count, index as u32) as usize;
            let bytes = region.row_pitch as usize * region.size.height as usize;
            pack_region(destination.slice(at..at + bytes), data, region);
        }
    }
}

fn pack_region(mut destination: wgpu::WriteOnly<'_, [u8]>, source: &[u8], region: &CopyRegion) {
    // A mip whose rows already meet the GPU pitch is one continuous copy.
    // Keep copy_upload's bounded stores for the mapped destination.
    if region.row_bytes == region.row_pitch {
        let length = region.row_bytes as usize * region.size.height as usize;
        copy_upload(
            destination.slice(..length),
            &source[region.source..region.source + length],
        );
        return;
    }
    for row in 0..region.size.height as usize {
        let src = region.source + row * region.row_bytes as usize;
        let dst = row * region.row_pitch as usize;
        copy_upload(
            destination.slice(dst..dst + region.row_bytes as usize),
            &source[src..src + region.row_bytes as usize],
        );
        destination
            .slice(dst + region.row_bytes as usize..dst + region.row_pitch as usize)
            .fill(0);
    }
}

/// All eligible images from this extraction share a single ordered submission.
struct Uploads<'a> {
    device: &'a RenderDevice,
    queue: &'a RenderQueue,
    default_sampler: &'a Sampler,
    encoder: Option<wgpu::CommandEncoder>,
}

impl Uploads<'_> {
    fn copy<'a>(
        &mut self,
        texture: &Texture,
        regions: &[CopyRegion],
        stride: u64,
        sources: impl ExactSizeIterator<Item = &'a [u8]>,
    ) {
        let count = sources.len() as u32;
        let size = stride * u64::from(count);
        let staging = self.device.create_buffer(&BufferDescriptor {
            label: Some("zeroverse_image_upload"),
            size,
            usage: BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: cfg!(target_arch = "wasm32"),
        });
        #[cfg(not(target_arch = "wasm32"))]
        {
            // mapped_at_creation would zero the entire BAR mapping with libc
            // memset before our copy, recreating the same stall. Queue staging
            // needs no implicit zero-fill; pack writes every row and padding.
            let mut mapped = self
                .queue
                .write_buffer_with(&staging, 0, std::num::NonZeroU64::new(size).unwrap())
                .expect("nonempty aligned image upload");
            pack_batch(mapped.slice(..), sources, regions);
        }
        #[cfg(target_arch = "wasm32")]
        {
            let mut mapped = staging
                .slice(..)
                .get_mapped_range_mut()
                .expect("mapped initial upload");
            pack_batch(mapped.slice(..), sources, regions);
            drop(mapped);
            staging.unmap();
        }
        let encoder = self.encoder.get_or_insert_with(|| {
            self.device
                .create_command_encoder(&CommandEncoderDescriptor {
                    label: Some("zeroverse_image_uploads"),
                })
        });
        for region in regions {
            encoder.copy_buffer_to_texture(
                TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: TexelCopyBufferLayout {
                        offset: region.offset(count, 0),
                        bytes_per_row: Some(region.row_pitch),
                        rows_per_image: Some(region.size.height),
                    },
                },
                TexelCopyTextureInfo {
                    texture,
                    mip_level: region.mip,
                    origin: Origin3d {
                        x: 0,
                        y: 0,
                        z: region.layer,
                    },
                    aspect: TextureAspect::All,
                },
                Extent3d {
                    depth_or_array_layers: count,
                    ..region.size
                },
            );
        }
    }

    fn image(&self, texture: Texture, image: &Image, layer: Option<u32>) -> GpuImage {
        let mut desc = image.texture_descriptor.clone();
        let view = if let Some(layer) = layer {
            // Keep the actual layer count. If this image is later replaced
            // Bevy must allocate independently instead of rewriting layer 0.
            desc.size.depth_or_array_layers = texture.depth_or_array_layers();
            Some(TextureViewDescriptor {
                dimension: Some(TextureViewDimension::D2),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..default()
            })
        } else {
            image.texture_view_descriptor.clone()
        };
        let sampler = match &image.sampler {
            ImageSampler::Default => self.default_sampler.clone(),
            ImageSampler::Descriptor(desc) => self.device.create_sampler(&desc.as_wgpu()),
        };
        GpuImage {
            texture_view: texture.create_view(&view.clone().unwrap_or_default()),
            texture,
            sampler,
            texture_descriptor: desc,
            texture_view_descriptor: view,
            had_data: image.data.is_some(),
        }
    }
}

fn upload_images(
    mut extracted: ResMut<ExtractedAssets<GpuImage>>,
    mut assets: ResMut<RenderAssets<GpuImage>>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    sampler: Res<DefaultImageSampler>,
    #[cfg(not(target_arch = "wasm32"))] candidates: Option<Res<layers::Candidates>>,
    budget: Res<RenderAssetBytesPerFrameLimiter>,
) {
    // Explicit caller budgets remain Bevy's responsibility, including deferred
    // uploads. The default capture pipeline has no per-frame byte limit.
    if budget.max_bytes.is_some() {
        return;
    }
    let mut uploads = Uploads {
        device: &device,
        queue: &queue,
        default_sampler: &sampler,
        encoder: None,
    };
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(candidates) = candidates {
        candidates.upload(&mut extracted, &mut assets, &mut uploads);
    }
    let extracted = &mut *extracted;
    let removed = &extracted.removed;
    extracted.extracted.retain(|(id, image)| {
        if assets.get(*id).is_some() || removed.contains(id) {
            return true;
        }
        #[cfg(target_arch = "wasm32")]
        if image
            .data
            .as_ref()
            .is_none_or(|data| data.len() < 32 * 1024)
        {
            return true;
        }
        let Some((regions, size)) = plan(image) else {
            return true;
        };
        if size > device.limits().max_buffer_size {
            return true;
        }
        let mut desc = image.texture_descriptor.clone();
        desc.usage |= TextureUsages::COPY_DST;
        let texture = device.create_texture(&desc);
        uploads.copy(
            &texture,
            &regions,
            size,
            std::iter::once(image.data.as_deref().unwrap()),
        );
        assets.insert(*id, uploads.image(texture, image, None));
        false
    });
    if let Some(encoder) = uploads.encoder {
        // Submit before Bevy encodes any material draws. WGPU retains staging
        // allocations through completion; no map wait, device poll or unsafe HAL.
        uploads.queue.submit([encoder.finish()]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn upload_copy_preserves_unaligned_ranges_and_tails() {
        for size in [0, 1, 255, 256, 257, 4095, 4096, 65537] {
            let source: Vec<_> = (0..size).map(|i| (i * 17) as u8).collect();
            let mut target = vec![91; size + 6];
            copy_upload((&mut target[3..3 + size]).into(), &source);
            assert_eq!(&target[3..3 + size], &source);
            assert_eq!(&target[..3], &[91; 3]);
            assert_eq!(&target[3 + size..], &[91; 3]);
        }
    }
    #[test]
    fn aligned_mips_and_padded_mips_share_a_staging_buffer() {
        let mut image = Image::default();
        image.texture_descriptor.format = TextureFormat::Rgba8Unorm;
        image.texture_descriptor.size = Extent3d {
            width: 64,
            height: 5,
            depth_or_array_layers: 2,
        };
        image.texture_descriptor.mip_level_count = 3;
        let bytes = (64 * 5 + 32 * 2 + 16) * 4 * 2;
        image.data = Some((0..bytes).map(|i| (i * 31 + i / 256) as u8).collect());
        for order in [
            wgpu::util::TextureDataOrder::LayerMajor,
            wgpu::util::TextureDataOrder::MipMajor,
        ] {
            image.data_order = order;
            let (regions, size) = plan(&image).unwrap();
            let source = image.data.as_ref().unwrap();
            let mut expected = vec![0; size as usize];
            for region in &regions {
                for row in 0..region.size.height as usize {
                    let src = region.source + row * region.row_bytes as usize;
                    let dst = region.destination as usize + row * region.row_pitch as usize;
                    let width = region.row_bytes as usize;
                    expected[dst..dst + width].copy_from_slice(&source[src..src + width]);
                }
            }
            let mut actual = vec![191; expected.len() + 6];
            pack(
                (&mut actual[3..3 + expected.len()]).into(),
                source,
                &regions,
            );
            assert_eq!(&actual[3..3 + expected.len()], &expected);
            assert_eq!(&actual[..3], &[191; 3]);
            assert_eq!(&actual[3 + expected.len()..], &[191; 3]);
        }
    }
    #[test]
    fn layered_mips_keep_exact_source_order_and_padded_rows() {
        for order in [
            wgpu::util::TextureDataOrder::LayerMajor,
            wgpu::util::TextureDataOrder::MipMajor,
        ] {
            let mut image = Image::default();
            image.texture_descriptor.format = TextureFormat::Rgba8Unorm;
            image.texture_descriptor.size = Extent3d {
                width: 5,
                height: 3,
                depth_or_array_layers: 2,
            };
            image.texture_descriptor.mip_level_count = 3;
            image.data_order = order;
            let source: Vec<_> = (0..(5 * 3 + 2 + 1) * 4 * 2).map(|i| i as u8).collect();
            image.data = Some(source.clone());
            let (regions, size) = plan(&image).unwrap();
            assert_eq!(regions.len(), 6);
            assert_eq!(
                regions.iter().map(|r| (r.layer, r.mip)).collect::<Vec<_>>(),
                match order {
                    wgpu::util::TextureDataOrder::LayerMajor =>
                        vec![(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)],
                    wgpu::util::TextureDataOrder::MipMajor =>
                        vec![(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)],
                }
            );
            let mut packed = vec![191; size as usize];
            pack(packed.as_mut_slice().into(), &source, &regions);
            let mut recovered = Vec::new();
            for r in regions {
                assert_eq!(r.destination % 256, 0);
                for row in 0..r.size.height as usize {
                    let start = r.destination as usize + row * r.row_pitch as usize;
                    recovered.extend_from_slice(&packed[start..start + r.row_bytes as usize]);
                    assert!(
                        packed[start + r.row_bytes as usize..start + r.row_pitch as usize]
                            .iter()
                            .all(|byte| *byte == 0)
                    );
                }
            }
            assert_eq!(recovered, source);
            image.data.as_mut().unwrap().pop();
            assert!(plan(&image).is_none());
        }
    }
}
