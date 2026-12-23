//! Color-space-aware image construction and mip transfer primitives.
use super::*;

#[derive(Clone, Copy)]
pub(super) enum MapType {
    Color,
    Normal,
    Data,
}

/// Additional tightly packed RGBA8 bytes below the base level.
pub(super) fn mip_bytes(mut size: usize) -> usize {
    let mut bytes = 0;
    while size > 1 {
        size /= 2;
        bytes += size * size * 4;
    }
    bytes
}

/// Limit sampling to the mip levels protected by each atlas swatch's gutter.
pub(super) fn swatch_image(bytes: Vec<u8>, side: usize, mips: u32, map: MapType) -> Image {
    let mut image = mip_image(bytes, side as u32, map);
    let len = (0..mips).map(|m| (side >> m).pow(2) * 4).sum();
    image.data.as_mut().unwrap().truncate(len);
    image.texture_descriptor.mip_level_count = mips;
    if let ImageSampler::Descriptor(s) = &mut image.sampler {
        s.lod_max_clamp = (mips - 1) as f32;
        s.anisotropy_clamp = 1;
        s.address_mode_u = ImageAddressMode::ClampToEdge;
        s.address_mode_v = ImageAddressMode::ClampToEdge;
    }
    image
}

pub(super) fn mip_image(bytes: Vec<u8>, size: u32, kind: MapType) -> Image {
    let mut transfer = matches!(kind, MapType::Color).then(mip_transfer::ColorTransfer::new);
    mip_image_with_transfer(bytes, size, kind, |value| {
        transfer.as_mut().unwrap().encode(value)
    })
}

/// Most printed graphics contain broad uniform areas. Avoid four lookups
/// and a full color transfer per channel there.
pub(super) fn printed_mip_image(bytes: Vec<u8>, size: u32) -> Image {
    let mut transfer = mip_transfer::ColorTransfer::new();
    let linear = srgb8_table();
    // Requantization is not always the identity, even for a solid pigment.
    static SOLID: std::sync::OnceLock<[u8; 256]> = std::sync::OnceLock::new();
    let solid =
        SOLID.get_or_init(|| linear.map(|v| (linear_to_srgb((v + v + v + v) * 0.25) * 255.) as u8));
    filter_blocks(bytes, size, MapType::Color, |top, bottom| {
        if top == bottom && top[..4] == top[4..] {
            return [
                solid[top[0] as usize],
                solid[top[1] as usize],
                solid[top[2] as usize],
                255,
            ];
        }
        color_block(top, bottom, linear, |v| transfer.encode(v))
    })
}

pub(super) fn mip_image_with_transfer(
    bytes: Vec<u8>,
    size: u32,
    kind: MapType,
    mut color_transfer: impl FnMut(f32) -> u8,
) -> Image {
    if matches!(kind, MapType::Color) {
        let linear = srgb8_table();
        return filter_blocks(bytes, size, kind, |top, bottom| {
            color_block(top, bottom, linear, &mut color_transfer)
        });
    }
    let normal = matches!(kind, MapType::Normal);
    // Precompute the original per-component decode, including the f32 division.
    static NORMAL: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    static DATA: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    let channels = if normal {
        NORMAL.get_or_init(|| std::array::from_fn(|i| i as f32 / 255. * 2. - 1.))
    } else {
        DATA.get_or_init(|| std::array::from_fn(|i| i as f32 / 255.))
    };
    let unpack = |p: &[u8]| {
        Vec3::new(
            channels[p[0] as usize],
            channels[p[1] as usize],
            channels[p[2] as usize],
        )
    };
    filter_blocks(bytes, size, kind, |top, bottom| {
        let sum = unpack(top) + unpack(&top[4..]) + unpack(bottom) + unpack(&bottom[4..]);
        let v = if normal {
            sum.normalize_or_zero() * 0.5 + Vec3::splat(0.5)
        } else {
            sum * 0.25
        };
        [
            (v.x * 255.) as u8,
            (v.y * 255.) as u8,
            (v.z * 255.) as u8,
            255,
        ]
    })
}

// Keep the original top-left, top-right, bottom-left, bottom-right sum order.
#[inline]
fn color_block(
    top: &[u8; 8],
    bottom: &[u8; 8],
    linear: &[f32; 256],
    mut encode: impl FnMut(f32) -> u8,
) -> [u8; 4] {
    let mut channel = |ch: usize| {
        let sum = linear[top[ch] as usize]
            + linear[top[ch + 4] as usize]
            + linear[bottom[ch] as usize]
            + linear[bottom[ch + 4] as usize];
        encode(sum * 0.25)
    };
    [channel(0), channel(1), channel(2), 255]
}

// Read two complete source rows at a time. The halves never alias, and each
// 8-byte pair has both RGBA texels. Odd sizes drop the unpaired row/column.
pub(super) fn filter_blocks(
    mut bytes: Vec<u8>,
    size: u32,
    kind: MapType,
    mut block: impl FnMut(&[u8; 8], &[u8; 8]) -> [u8; 4],
) -> Image {
    let mut n = size as usize;
    debug_assert_eq!(bytes.len(), n * n * 4);
    let extra = mip_bytes(n);
    // A complete chain needs about one third more storage than the base.
    // An amortized Vec growth would frequently double the allocation instead.
    bytes.reserve_exact(extra);
    bytes.resize(bytes.len() + extra, 0);
    let mut start = 0;
    while n > 1 {
        let stride = 4 * n;
        let end = start + n * stride;
        let (ready, rest) = bytes.split_at_mut(end);
        let rows = ready[start..].chunks_exact(2 * stride);
        for (pair, out) in rows.zip(rest.chunks_exact_mut(n / 2 * 4)) {
            let (top, bottom) = pair.split_at(stride);
            let pairs = top.as_chunks::<8>().0.iter().zip(bottom.as_chunks::<8>().0);
            for ((a, b), dst) in pairs.zip(out.as_chunks_mut::<4>().0) {
                *dst = block(a, b);
            }
        }
        start = end;
        n /= 2;
    }
    mip_chain_image(bytes, size, kind)
}

pub(super) fn mip_chain_image(bytes: Vec<u8>, size: u32, kind: MapType) -> Image {
    // The complete chain is already owned; avoid allocating and zeroing a base
    // image only to replace its data immediately.
    let mut image = Image::new_uninit(
        Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        if matches!(kind, MapType::Color) {
            TextureFormat::Rgba8UnormSrgb
        } else {
            TextureFormat::Rgba8Unorm
        },
        RenderAssetUsages::default(),
    );
    image.data = Some(bytes);
    image.texture_descriptor.mip_level_count = size.ilog2() + 1;
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 4,
        ..default()
    });
    image
}

pub(super) fn srgb8_table() -> &'static [f32; 256] {
    static TABLE: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|i| srgb_to_linear((Vec3::splat(i as f32) / 255.0).x)))
}

pub(super) fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}
pub(super) fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}
