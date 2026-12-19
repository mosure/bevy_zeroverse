//! Reduce sampled metal coverage onto the existing diffuse transport grid.
//! Bevy multiplies the scalar by the blue channel of the linear ORM map.
//! A painted part may have a scalar of 1 even if only its rim is steel.
use super::*;
use crate::scene::procedural_indoor::preparation::AssetStore;

pub(super) fn fold(
    material: &StandardMaterial,
    images: &impl AssetStore<Image>,
    base: &mut Option<TransportMap>,
    emission: &mut EmissionMap,
) -> f32 {
    let scale = material.metallic;
    if scale == 0. {
        return 0.;
    }
    let Some(orm) = material
        .metallic_roughness_texture
        .as_ref()
        .and_then(|h| images.get(h))
    else {
        return scale;
    };
    // Never read back a GPU image or guess an unrecognised layout.
    let descriptor = &orm.texture_descriptor;
    let width = orm.width() as usize;
    let height = orm.height() as usize;
    if descriptor.format != TextureFormat::Rgba8Unorm
        || descriptor.dimension != TextureDimension::D2
        || descriptor.size.depth_or_array_layers != 1
        || width == 0
        || height == 0
    {
        return scale;
    }
    let Some(plane) = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(4))
        .and_then(|len| orm.data.as_ref()?.get(..len))
    else {
        return scale;
    };

    // Use the same point reduction and UV convention as the color chart.
    // A uniform mask needs no chart, and can keep a shared emission map.
    const N: usize = TransportMap::SIDE;
    let blue: [u8; N * N] = std::array::from_fn(|i| {
        let x = (i % N) * width / N;
        let y = (i / N) * height / N;
        plane[(y * width + x) * 4 + 2]
    });
    let metal = |value: u8| scale * (value as f32 / 255.);
    if blue.iter().all(|v| *v == blue[0]) {
        return metal(blue[0]);
    }
    let address = TextureAddress::for_image(orm);
    let chart = base.get_or_insert_with(|| TransportMap {
        size: N as u32,
        address,
        pixels: vec![Vec3::ONE; N * N].into(),
    });
    // Unlike maps cannot be packed into the single diffuse chart.
    if chart.address != address {
        return scale;
    }
    if matches!(emission, EmissionMap::SharedWithBase) {
        *emission = EmissionMap::Separate(chart.clone());
    }
    for (texel, mask) in Arc::make_mut(&mut chart.pixels).iter_mut().zip(blue) {
        *texel *= 1. - metal(mask);
    }
    // The varying factor is now in the texels for both CPU and GPU paths.
    0.
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask(bytes: [u8; 4]) -> Image {
        let mut pixels = Vec::new();
        for m in bytes {
            pixels.extend([122, 55, m, 255]);
        }
        Image::new(
            Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            pixels,
            TextureFormat::Rgba8Unorm,
            default(),
        )
    }

    #[test]
    fn spatial_coverage_masks_diffuse_return_but_never_shared_emission() {
        let mut maps = Assets::default();
        let coat = maps.add(mask([0, 255, 128, 64]));
        let print = maps.add(Image::new_fill(
            Extent3d {
                width: 4,
                height: 2,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            &[255, 0, 0, 255],
            TextureFormat::Rgba8UnormSrgb,
            default(),
        ));
        for shared in [false, true] {
            for scale in [0., 0.53, 1.] {
                let m = StandardMaterial {
                    base_color: Color::linear_rgb(0.80, 0.64, 0.27),
                    base_color_texture: shared.then(|| print.clone()),
                    emissive_texture: shared.then(|| print.clone()),
                    emissive: LinearRgba::rgb(1.3, 2.1, 0.8),
                    metallic: scale,
                    metallic_roughness_texture: Some(coat.clone()),
                    ..default()
                };
                let mat = DiffuseMaterial::from_standard(&m, &maps, &default());
                let a = if shared {
                    Vec3::X * 0.80
                } else {
                    Vec3::new(0.80, 0.64, 0.27)
                };
                let e = if shared {
                    Vec3::X * 1.3
                } else {
                    Vec3::new(1.3, 2.1, 0.8)
                };
                for (u, v, c) in [
                    (-0.1, 0., 0.),
                    (1., 0., 255.),
                    (0.12, 0.6, 128.),
                    (0.88, 0.94, 64.),
                ] {
                    let (base, glow) = mat.response(Vec2::new(u, v));
                    assert!(base.abs_diff_eq(a * (1. - scale * c / 255.), 1e-6));
                    assert_eq!(glow, e);
                }
                assert_eq!(
                    matches!(mat.emission_map, EmissionMap::Separate(_)),
                    shared && scale > 0.
                );
                assert_eq!(mat.base_map.is_some(), shared || scale > 0.);
            }
        }
    }

    #[test]
    fn scalar_orm_costs_no_chart_and_unavailable_masks_keep_the_scalar() {
        for (blue, resident) in [(255, true), (128, true), (0, true), (0, false)] {
            let mut maps = Assets::default();
            let mut chart = mask([blue; 4]);
            if !resident {
                chart.data = None;
            }
            let m = StandardMaterial {
                metallic: 0.65,
                base_color: Color::linear_rgb(0.8, 0.4, 0.1),
                metallic_roughness_texture: Some(maps.add(chart)),
                ..default()
            };
            let mat = DiffuseMaterial::from_standard(&m, &maps, &default());
            assert!(mat.base_map.is_none());
            let k = if resident { blue as f32 / 255. } else { 1.0 };
            assert!(mat
                .albedo
                .abs_diff_eq(Vec3::new(0.8, 0.4, 0.1) * (1. - 0.65 * k), 1e-6));
        }
    }
}
