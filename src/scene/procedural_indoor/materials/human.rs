//! Shared, seeded human microstructure; actor tint and UVs vary independently.
use super::*;
use crate::scene::procedural_indoor::preparation::AssetStore;
pub(super) mod coiled;
pub(super) mod complexion;
mod contour;
pub(super) mod eyes;
pub(super) mod mouth;
mod scalp;
pub(super) mod stubble;

/// Optical charts are owned by the room and keyed by wearer, including when
/// two instances have the same actor seed but different saved appearances.
pub(crate) struct PortraitMaps {
    pub(crate) stubble: std::collections::BTreeMap<usize, stubble::GroomMaps>,
    pub(crate) complexions: std::collections::BTreeMap<usize, complexion::SkinMaps>,
    pub(crate) mouths: std::collections::BTreeMap<usize, mouth::MouthMaps>,
    pub(crate) skin_film: Option<Handle<Image>>,
    pub(crate) eyes: std::collections::BTreeMap<usize, Handle<Image>>,
    pub(crate) scalps: std::collections::BTreeMap<usize, Handle<Image>>,
}

impl PortraitMaps {
    pub(super) fn install(
        scene: &IndoorManifest,
        images: &mut impl AssetStore<Image>,
        groom_lines: Option<&super::super::humans::grooming::GroomLines>,
    ) -> Box<Self> {
        // Prepared scenes supply both contours. For standalone builds,
        // fit at most once even if someone wears both a taper and a beard.
        let fitted;
        let groom_lines = match groom_lines {
            Some(lines) => lines,
            None => {
                fitted = super::super::humans::body::palette_grooms(&scene.humans);
                &fitted
            }
        };
        let complexions = complexion::install(scene, images);
        Box::new(Self {
            stubble: stubble::install(scene, images, &complexions, groom_lines),
            complexions,
            mouths: mouth::install(scene, images),
            skin_film: complexion::shared_film(scene, images),
            eyes: eyes::install(scene, images),
            scalps: scalp::install(scene, images, &groom_lines.clippers),
        })
    }
}

/// One neutral loop-knit atlas shared by the room's jersey/knit garments.
pub(super) fn knit(
    seed: u64,
    images: &mut impl AssetStore<Image>,
    materials: &mut impl AssetStore<StandardMaterial>,
    gpu: bool,
    requests: &mut gpu::Requests,
) -> Handle<StandardMaterial> {
    let recipe = knit_recipe(seed);
    let maps = gpu::Maps::prepare(&recipe, 0, gpu).insert(images, requests);
    let mut material = StandardMaterial {
        base_color: Color::WHITE,
        base_color_texture: Some(maps[0].clone()),
        normal_map_texture: Some(maps[1].clone()),
        metallic_roughness_texture: Some(maps[2].clone()),
        perceptual_roughness: 1.,
        occlusion_texture: Some(maps[2].clone()),
        uv_transform: bevy::math::Affine2::from_scale(recipe.period_uv().recip() * 2.),
        ..default()
    };
    recipe.apply_pbr(&mut material);
    materials.add(material)
}

pub(super) fn knit_recipe(seed: u64) -> program::MaterialRecipe {
    let mut recipe =
        program::sample(seed.wrapping_add(0x4b4e4954))[Surface::Fabric as usize].clone();
    recipe.layers = None;
    let textile = recipe.textile.as_mut().unwrap();
    textile.knit = true;
    textile.yarn_tint = [[1.; 3]; 2];
    textile.lustre *= 0.35;
    recipe.period_m = 0.0015 * textile.yarns[1] as f32;
    recipe.relief_m = 0.00010 + textile.crimp * 0.0002;
    recipe.roughness = 0.83;
    recipe
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SkinDetail {
    Legacy,
    Portrait,
}

/// The room needs at most one set of long-fibre maps. Tapers and close
/// curls use their own charts and must not pay to prepare this template.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HairDetail {
    Absent,
    Original,
    Combed,
}

/// Shared, neutral microstructure. Human pigmentation and wardrobe colours are
/// applied separately, never multiplied by a furniture upholstery palette.
pub(super) fn maps(
    seed: u64,
    mut cloth: StandardMaterial,
    hair: HairDetail,
    skin: SkinDetail,
    images: &mut impl AssetStore<Image>,
    materials: &mut impl AssetStore<StandardMaterial>,
) -> [Handle<StandardMaterial>; 3] {
    use rand::Rng;
    let mut rng = crate::scene::procedural_indoor::layout::stream(seed, 0x48554d414e4d4150);
    // Preserve the skin/hair RNG stream; wardrobe no longer uses sinusoidal maps.
    let _ = rng.random_range(18..41);
    let _ = rng.random_range(14..37);
    let _ = rng.random_range(0.0..1.0_f32);
    let strand = rng.random_range(32..81) as u32;
    // Tables live only for this atlas build, with a shared allocation ceiling.
    // Reuse lattice hashes; interpolation and the one-pixel halo stay exact.
    let mut budget = 32 * 1024;
    let pore = (skin == SkinDetail::Legacy)
        .then(|| field::PreparedPeriodic::new([47, 53], seed.wrapping_add(919), &mut budget));
    let combed = hair == HairDetail::Combed;
    let fibres = (hair != HairDetail::Absent).then(|| {
        // Keep the fields periodic. Bundles span several millimetres
        // across the comb, with a much longer run along each lock.
        let cells = if combed {
            [[5, 3], [strand, 3], [strand * 2 + 1, 7], [8, 2]]
        } else {
            [[7, 5], [strand, 5], [strand * 2 + 1, 11], [5, 9]]
        };
        let salts = [729, 813, 1183, 1927];
        std::array::from_fn(|i| {
            field::PreparedPeriodic::new(cells[i], seed.wrapping_add(salts[i]), &mut budget)
        })
    });
    cloth.base_color = Color::WHITE;
    // Anny's atlas is normalized. A two-metre UV reference is modulated per actor.
    cloth.uv_transform *= bevy::math::Affine2::from_scale(Vec2::splat(2.));
    let cloth = materials.add(cloth);
    [0, 1, 2].map(|kind| {
        if kind == 0 || (kind == 2 && fibres.is_none()) {
            return cloth.clone();
        }
        let groom = fibres.as_ref().filter(|_| kind == 2);
        // Finite differences previously re-evaluated this same field five or
        // six times per texel. A one-pixel halo retains the exact x/256 and
        // y/256 inputs, including -1 and 256; wrapping indices instead would
        // subtly change rounding inside the warped hair field at atlas seams.
        let mut halo = Vec::with_capacity(258 * 258);
        for y in -1..=256 {
            for x in -1..=256 {
                let u = x as f32 / 256.;
                let v = y as f32 / 256.;
                halo.push(if let Some([warp, fibre, fine, _]) = groom {
                    let bend = warp.sample(u, v) - 0.5;
                    let strands = if combed { u + bend * 0.027 } else { u };
                    0.65 * fibre.sample(u + bend * 0.035, v) + 0.35 * fine.sample(strands, v)
                } else if let Some(pore) = &pore {
                    pore.sample(u, v)
                } else {
                    // The complexion chart spans an entire face at unit UV.
                    // Use a texel-scale height field here. The coarser 47 x 53
                    // cells looked like pits when lit by the skin film.
                    hash((x & 255) as u32, (y & 255) as u32, seed.wrapping_add(919))
                });
            }
        }
        let mut albedo = Vec::with_capacity(256 * 256 * 4);
        let mut normal = Vec::with_capacity(256 * 256 * 4);
        let mut packed = Vec::with_capacity(256 * 256 * 4);
        for y in 0..256 {
            for x in 0..256 {
                let u = x as f32 / 256.0;
                let v = y as f32 / 256.0;
                let center = (y + 1) * 258 + x + 1;
                let f = halo[center];
                let dx = halo[center + 1] - halo[center - 1];
                let dy = halo[center + 258] - halo[center - 258];
                let (shade, nx, ny, roughness) = match kind {
                    1 if skin == SkinDetail::Portrait => (
                        0.985 + 0.012 * (f - 0.5),
                        dx * 0.033,
                        dy * 0.033,
                        0.92 + f * 0.06,
                    ),
                    1 => (
                        0.985 + 0.012 * (f - 0.5),
                        dx * 0.14,
                        dy * 0.14,
                        0.90 + f * 0.10,
                    ),
                    _ => {
                        let tone = groom.unwrap()[3].sample(u, v);
                        if combed {
                            // Colour, micro-relief and sheen share the same
                            // strands. Retain a second scale after filtering
                            // has averaged fine hairs at room distances.
                            let group = 1. - tone;
                            let fine = 1. - f;
                            (
                                1. - 0.24 * group * group - 0.182 * fine * fine,
                                dx * 0.206,
                                dy * 0.052,
                                0.70 + 0.18 * group + 0.11 * fine,
                            )
                        } else {
                            (
                                0.94 + 0.18 * (f - 0.5) + 0.12 * (tone - 0.5),
                                dx * 0.11,
                                dy * 0.025,
                                0.76 + f * 0.20,
                            )
                        }
                    }
                };
                let n = Vec3::new(nx, ny, 1.0).normalize();
                let c = (shade * 255.0) as u8;
                albedo.extend([c, c, c, 255]);
                normal.extend([
                    (n.x * 127.0 + 128.0) as u8,
                    (n.y * 127.0 + 128.0) as u8,
                    (n.z * 127.0 + 128.0) as u8,
                    255,
                ]);
                packed.extend([255, (roughness * 255.0) as u8, 0, 255]);
            }
        }
        materials.add(StandardMaterial {
            base_color_texture: Some(images.add(mip_image(albedo, 256, MapType::Color))),
            normal_map_texture: Some(images.add(mip_image(normal, 256, MapType::Normal))),
            metallic_roughness_texture: Some(images.add(mip_image(packed, 256, MapType::Data))),
            // Body UV islands cover several metres; the fibre/pores remain fine.
            uv_transform: bevy::math::Affine2::from_scale(Vec2::splat(if kind == 2 {
                if combed {
                    19.0
                } else {
                    25.0
                }
            } else {
                24.0
            })),
            perceptual_roughness: if kind == 2 { 0.60 } else { 0.85 },
            // The indoor shading integration initializes this tangent frame
            // with and without a normal prepass. V follows the groom fibres.
            anisotropy_strength: if kind == 2 { 0.55 } else { 0.0 },
            anisotropy_rotation: std::f32::consts::FRAC_PI_2,
            ..default()
        })
    })
}

#[cfg(test)]
mod replay_tests;
