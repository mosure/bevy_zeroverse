//! Metric normal, roughness and color maps for manufactured sheet stock.
use super::*;
use crate::scene::procedural_indoor::preparation::AssetStore;

/// Color is authored in sRGB. Relief is in metres, so the gradient must
/// account for the actual length of both axes before filtering the normal map.
pub(super) fn sheet_material<const SIDE: usize>(
    images: &mut impl AssetStore<Image>,
    period: Vec2,
    clearcoat: f32,
    coat_roughness: f32,
    sample: impl Fn(Vec2) -> (Vec3, f32, f32),
) -> StandardMaterial {
    let (color, normals, orm) = metric_maps::<SIDE>(period, sample);
    let maps = [
        mip_image(color, SIDE as u32, MapType::Color),
        mip_image(normals, SIDE as u32, MapType::Normal),
        mip_image(orm, SIDE as u32, MapType::Data),
    ];
    material_from_maps(images, period, clearcoat, coat_roughness, maps)
}

pub(super) fn material_from_maps(
    images: &mut impl AssetStore<Image>,
    period: Vec2,
    clearcoat: f32,
    coat_roughness: f32,
    [color, normals, orm]: [Image; 3],
) -> StandardMaterial {
    let mut mat = StandardMaterial {
        base_color_texture: Some(images.add(color)),
        normal_map_texture: Some(images.add(normals)),
        metallic_roughness_texture: Some(images.add(orm)),
        perceptual_roughness: 1.,
        metallic: 0.,
        clearcoat,
        clearcoat_perceptual_roughness: coat_roughness,
        uv_transform: bevy::math::Affine2::from_scale(period.recip()),
        ..default()
    };
    response::conformal_coat(&mut mat);
    mat
}

/// Sample a seamless physical height field once. Its consumer selects the
/// mip filter appropriate to the finish's optical response.
pub(super) fn metric_maps<const SIDE: usize>(
    period: Vec2,
    sample: impl Fn(Vec2) -> (Vec3, f32, f32),
) -> TextureMaps {
    let mut color = Vec::with_capacity(SIDE * SIDE * 4);
    let mut orm = Vec::with_capacity(SIDE * SIDE * 4);
    let mut heights = Vec::with_capacity(SIDE * SIDE);
    let encode = |v: f32| (v.clamp(0., 1.) * 255.).round() as u8;
    for y in 0..SIDE {
        for x in 0..SIDE {
            let (pigment, h, r) = sample((Vec2::new(x as f32, y as f32) + 0.5) / SIDE as f32);
            color.extend(pigment.to_array().map(encode));
            color.push(255);
            heights.push(h);
            orm.extend([255, encode(r), 0, 255]);
        }
    }
    let normals = metric_normals::<SIDE>(&heights, period);
    (color, normals, orm)
}

/// Central metric differences wrap on both axes of a seamless height field.
pub(super) fn metric_normals<const SIDE: usize>(heights: &[f32], period: Vec2) -> Vec<u8> {
    let scale = Vec2::splat(SIDE as f32 * 0.5) / period;
    let mut normals = Vec::with_capacity(SIDE * SIDE * 4);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let dx = heights[y * SIDE + (x + 1) % SIDE] - heights[y * SIDE + (x + SIDE - 1) % SIDE];
            let dy = heights[(y + 1) % SIDE * SIDE + x] - heights[(y + SIDE - 1) % SIDE * SIDE + x];
            normals.extend(filter::encode(
                Vec3::new(-dx * scale.x, -dy * scale.y, 1.).normalize(),
            ));
        }
    }
    normals
}
