//! Bounded scene palettes. Upholstery shares three independent structure programs
//! per substrate, instead of tinting one texture for every object in the room.
use super::*;
use crate::scene::procedural_indoor::{layout::stream, preparation::AssetStore};
use rand::Rng;
use std::collections::BTreeMap;
pub(super) mod content;
mod dyes;
pub mod mapping;

pub const COUNT: usize = 12;
/// Documents are independent of coordinated furniture finishes. Only slots
/// consumed by scene geometry are synthesized in the generation hot path.
pub const CONTENT_COUNT: usize = 120;
pub fn is_content(surface: Surface) -> bool {
    matches!(
        surface,
        Surface::Screen
            | Surface::PhoneScreen
            | Surface::Television
            | Surface::Whiteboard
            | Surface::Art
    )
}
pub fn count(surface: Surface) -> usize {
    if is_content(surface) {
        CONTENT_COUNT
    } else if surface == Surface::PrintedPaper {
        // Pads, facing-page spreads and unfolded binding prints have separate charts.
        paper::score::END
    } else {
        COUNT
    }
}
pub const SURFACES: [Surface; 19] = [
    Surface::Ceramic,
    Surface::Metal,
    Surface::Chrome,
    Surface::Plastic,
    Surface::Fabric,
    Surface::FabricAlt,
    Surface::Art,
    Surface::Wood,
    Surface::WoodEdge,
    Surface::Screen,
    Surface::PhoneScreen,
    Surface::PrintedPaper,
    Surface::Leather,
    Surface::Whiteboard,
    Surface::Television,
    Surface::Leaf,
    Surface::LeafLight,
    Surface::LeafVariegated,
    Surface::Succulent,
];
pub fn structure_count(surface: Surface) -> usize {
    match surface {
        Surface::Ceramic
        | Surface::Fabric
        | Surface::FabricAlt
        | Surface::Leather
        | Surface::Metal
        | Surface::Chrome
        | Surface::Plastic => 3,
        Surface::Wood
        | Surface::WoodEdge
        | Surface::Leaf
        | Surface::LeafLight
        | Surface::LeafVariegated
        | Surface::Succulent => 2,
        _ => 1,
    }
}
pub fn supports(surface: Surface) -> bool {
    SURFACES.contains(&surface)
}
pub fn slot(seed: u64) -> usize {
    let mut rng = stream(seed, 845);
    rng.random_range(0..COUNT)
}
/// Matching chassis/desk finishes do not imply matching displayed documents.
/// Content has its own bounded capacity and an independent object stream.
pub fn object_slot(surface: Surface, object_seed: u64, finish_seed: Option<u64>) -> usize {
    let finish = finish_seed.unwrap_or(object_seed);
    if is_content(surface) || surface == Surface::PrintedPaper {
        let slots = if surface == Surface::PrintedPaper {
            COUNT
        } else {
            CONTENT_COUNT
        };
        stream(object_seed, 0x434f4e54454e54 + surface as u64).random_range(0..slots)
    } else {
        // A collection can share timber and upholstery colors without forcing
        // the same atlas index (and index % structure_count) across substrates.
        // Related faces still share a family, so wood edges/faces and cloth
        // panels keep the same finish identity.
        let family = match surface {
            Surface::Wood | Surface::WoodEdge => Surface::Wood,
            Surface::Fabric | Surface::FabricAlt => Surface::Fabric,
            Surface::Leaf | Surface::LeafLight | Surface::LeafVariegated => Surface::Leaf,
            _ => surface,
        };
        stream(finish, 0x5355425354524154 ^ family as u64).random_range(0..COUNT)
    }
}
pub fn screen_seed(scene_seed: u64, slot: usize) -> u64 {
    content_seed(scene_seed, Surface::Screen, slot)
}
/// Stable content identity shared by baking, metrics and capacity estimates.
/// Equal slot numbers in an artwork, board and device do not share a latent
/// document. This does not increase the bounded number of cached textures.
pub fn content_seed(scene_seed: u64, surface: Surface, slot: usize) -> u64 {
    let mut rng = stream(scene_seed, 0x434f_4e54_454e_5400 ^ surface as u64);
    rng.set_word_pos(slot as u128 * 2);
    rng.random()
}
#[allow(clippy::too_many_arguments)]
pub(super) async fn build(
    scene: &IndoorManifest,
    base: &[Handle<StandardMaterial>],
    images: &mut impl AssetStore<Image>,
    materials: &mut impl AssetStore<StandardMaterial>,
    used: Option<&std::collections::BTreeSet<(Surface, usize)>>,
    gpu: bool,
    requests: &mut gpu::Requests,
    schedule: gpu::MapSchedule,
) -> Result<BTreeMap<(Surface, usize), Handle<StandardMaterial>>, String> {
    let seed = scene.material_seed();
    // Native jobs own their pixels and use the existing worker budget. Wasm
    // retains one cooperative atlas at a time. Unused slots are never queued.
    // The broad palette builder also serves rooms without a mesh selection.
    // Sheet music is optional even there; instantiate only the admitted player parts.
    let mut scores = 0u8;
    if used.is_none() {
        for o in scene
            .objects
            .iter()
            .filter(|o| o.kind == super::super::layout::ObjectKind::MusicStand)
        {
            if let Some(slot) = super::super::objects::public::music::Stand::sample(o).score_slot {
                scores |= 1 << (slot - paper::score::FIRST);
            }
        }
    }
    let wants = |surface, slot: usize| {
        used.map_or_else(
            || {
                surface != Surface::PrintedPaper
                    || slot < paper::score::FIRST
                    || scores & (1 << (slot - paper::score::FIRST)) != 0
            },
            |keys| keys.contains(&(surface, slot)),
        )
    };
    let formats = art::sheets::formats(scene);
    let mut content = content::queue(seed, scene.generator_version, &formats, wants);
    let dyes = (scene.generator_version >= 498 && scene.program.is_some())
        .then(|| dyes::Dyes::sample(seed));
    let structures = structures(scene, images, used, gpu, requests, schedule).await?;
    let mut result = BTreeMap::new();
    for surface in SURFACES {
        for index in 0..count(surface) {
            if !wants(surface, index) {
                continue;
            }
            let mut rng = stream(
                seed,
                if is_content(surface) {
                    0x434f4e54494e54 + surface as u64 * CONTENT_COUNT as u64 + index as u64
                } else {
                    1100 + surface as u64 * COUNT as u64 + index as u64
                },
            );
            let mut mat = materials.get(&base[surface as usize]).unwrap().clone();
            if let Some((recipe, maps)) =
                structures.get(&(surface, index % structure_count(surface)))
            {
                mat.base_color_texture = Some(maps[0].clone());
                mat.normal_map_texture = (surface != Surface::Chrome).then(|| maps[1].clone());
                mat.metallic_roughness_texture = Some(maps[2].clone());
                mat.occlusion_texture = Some(maps[2].clone());
                mat.uv_transform = bevy::math::Affine2::from_scale(recipe.period_uv().recip());
                if recipe.absolute_color(scene.floor_style) {
                    mat.base_color = Color::WHITE;
                }
                recipe.apply_pbr(&mut mat);
                if surface == Surface::Chrome {
                    mat.anisotropy_strength = ((recipe.roughness - 0.08) * 3.).clamp(0., 0.48);
                }
            }
            mapping::parameters(seed, surface, index).apply(&mut mat);
            if let Some(job) = content.remove(&(surface, index)) {
                job.apply(&mut mat, images).await;
            } else {
                // Upholstery and device plastics remain in the scene palette;
                // small personal accessories can have independently chosen hues.
                let colorful = matches!(surface, Surface::Ceramic | Surface::Art);
                mat.base_color = if surface == Surface::Ceramic && rng.random_bool(0.58) {
                    let white = rng.random_range(0.56..0.92);
                    let warmth = rng.random_range(-0.035..0.075);
                    Color::srgb(
                        white,
                        white * (1. - warmth),
                        (white * (1. - warmth * 1.6)).min(0.98),
                    )
                } else if colorful {
                    Color::hsl(
                        rng.random_range(0.0..360.0),
                        rng.random_range(0.12..0.72),
                        rng.random_range(0.20..0.78),
                    )
                } else if matches!(surface, Surface::Metal | Surface::Chrome) {
                    let silver = if surface == Surface::Chrome {
                        rng.random_range(0.78..0.94)
                    } else {
                        rng.random_range(0.08..0.55)
                    };
                    let warm = rng.random_range(0.0..0.10);
                    Color::srgb(silver, silver * (1. - warm), silver * (1. - warm * 1.8))
                } else if surface == Surface::Plastic {
                    plastic_color(&mut rng)
                } else {
                    let base = mat.base_color;
                    let c = base.to_srgba();
                    let scale = rng.random_range(0.72..1.16);
                    let original = Color::srgb(
                        (c.red * scale).min(0.95),
                        (c.green * scale).min(0.95),
                        (c.blue * scale).min(0.95),
                    );
                    dyes.as_ref().map_or(original, |lots| {
                        lots.shade(seed, surface, index, base, original)
                    })
                };
                // Multipliers preserve the shared roughness map's spatial detail.
                mat.perceptual_roughness *= rng.random_range(0.85..1.0);
                if surface == Surface::Ceramic && scene.program.is_none() {
                    mat.clearcoat = rng.random_range(0.0..0.65);
                    mat.clearcoat_perceptual_roughness = rng.random_range(0.07..0.24);
                }
            }
            response::conformal_coat(&mut mat);
            result.insert((surface, index), materials.add(mat));
            if schedule != gpu::MapSchedule::Inline {
                super::super::preparation::cooperate().await;
            }
        }
    }
    Ok(result)
}

type Structure = (program::MaterialRecipe, [Handle<Image>; 3]);

/// Molded office plastics include charcoal, warm white and colored housings.
/// Pigment varies independently of their shared dielectric microstructure.
fn plastic_color(rng: &mut impl Rng) -> Color {
    let choice = rng.random_range(0.0..1.0);
    if choice < 0.44 {
        let v = rng.random_range(0.035..0.24);
        Color::srgb(v, v * 1.01, v * 1.02)
    } else if choice < 0.90 {
        let v = rng.random_range(0.60..0.92);
        let warmth = rng.random_range(-0.015..0.045);
        Color::srgb(v, v * (1. - warmth), v * (1. - 1.6 * warmth))
    } else {
        Color::hsl(
            rng.random_range(0.0..360.0),
            rng.random_range(0.12..0.45),
            rng.random_range(0.24..0.64),
        )
    }
}

async fn structures(
    scene: &IndoorManifest,
    images: &mut impl AssetStore<Image>,
    used: Option<&std::collections::BTreeSet<(Surface, usize)>>,
    gpu: bool,
    requests: &mut gpu::Requests,
    schedule: gpu::MapSchedule,
) -> Result<BTreeMap<(Surface, usize), Structure>, String> {
    #[cfg(not(target_arch = "wasm32"))]
    let _ = schedule;
    let Some(p) = &scene.program else {
        return Ok(BTreeMap::new());
    };
    let jobs: Vec<_> = SURFACES
        .into_iter()
        .flat_map(|s| {
            (1..structure_count(s))
                .filter(move |g| {
                    used.is_none_or(|keys| {
                        keys.iter().any(|(surface, slot)| {
                            *surface == s && *slot < count(s) && slot % structure_count(s) == *g
                        })
                    })
                })
                .map(move |g| (s, g, p.materials[s as usize].variant(g)))
        })
        .collect();
    #[cfg(not(target_arch = "wasm32"))]
    let prepare = |(s, g, r): &(Surface, usize, program::MaterialRecipe)| {
        let maps = gpu::Maps::prepare(r, scene.floor_style, gpu);
        ((*s, *g), r.clone(), maps)
    };
    #[cfg(not(target_arch = "wasm32"))]
    let ready = super::super::preparation::workers::pool().scope(|scope| {
        for job in &jobs {
            let prepare = &prepare;
            scope.spawn(async move { prepare(job) });
        }
    });
    #[cfg(target_arch = "wasm32")]
    let ready = {
        let mut ready = Vec::with_capacity(jobs.len());
        for (surface, group, recipe) in jobs {
            let maps = gpu::Maps::scheduled(&recipe, scene.floor_style, gpu, schedule).await?;
            ready.push(((surface, group), recipe, maps));
            if schedule != gpu::MapSchedule::Inline {
                super::super::preparation::cooperate().await;
            }
        }
        ready
    };
    Ok(ready
        .into_iter()
        .map(|(key, r, maps)| (key, (r, maps.insert(images, requests))))
        .collect())
}

#[cfg(test)]
mod tests {
    #[test]
    fn manufactured_products_do_not_inherit_architectural_wall_treatments() {
        use crate::scene::procedural_indoor::objects::{audit, build_object, ObjectKind::*};
        for kind in [
            DrawerUnit,
            Bookcase,
            CoffeeMaker,
            DrinkDispenser,
            CeilingFan,
            Locker,
            ServiceCounter,
            ExtractionHood,
            Banquette,
            QueueBarrier,
            DisplayCase,
            TrayReturn,
            ExhibitPlinth,
            Lectern,
            TeachingBoard,
            ExhibitionPanel,
            EspressoMachine,
            CoffeeGrinder,
            FittingRoom,
            CheckoutCounter,
            Workbench,
            ReceptionDesk,
            WeightBench,
            StationaryBike,
            Treadmill,
            GroceryDisplay,
            ApparelDisplay,
            KitchenCupboard,
            KitchenCounter,
            Table,
        ] {
            for seed in 0..24 {
                let mut o = audit::fixture(kind, seed);
                // The catalog fixes finish_seed at zero. Vary both stock
                // and shape, including products without a matching suite.
                if seed >= 8 {
                    o.finish_seed = (seed < 16).then_some(seed);
                }
                let a = build_object(&o);
                audit::check(&o, &a).unwrap();
                assert!(
                    a.parts.keys().all(|(s, _)| !matches!(
                        s,
                        Surface::Paint | Surface::Accent | Surface::Ceiling
                    )),
                    "architectural material on {kind:?}/{seed}"
                );
            }
        }
    }

    use super::*;
    #[test]
    fn matching_furniture_finishes_do_not_clone_every_document() {
        for surface in [
            Surface::Screen,
            Surface::PhoneScreen,
            Surface::Television,
            Surface::Whiteboard,
            Surface::Art,
        ] {
            let slots: std::collections::BTreeSet<_> = (0..4096)
                .map(|seed| object_slot(surface, seed, Some(3)))
                .collect();
            assert_eq!(slots.len(), CONTENT_COUNT);
            for seed in 0..128 {
                assert_eq!(
                    object_slot(surface, seed, Some(3)),
                    object_slot(surface, seed, Some(3))
                );
                assert_eq!(
                    object_slot(Surface::Plastic, seed, Some(3)),
                    object_slot(Surface::Plastic, 0, Some(3))
                );
            }
        }
    }
    #[test]
    fn coordinated_finishes_do_not_lock_unrelated_substrate_structures() {
        let mut pairs = std::collections::BTreeSet::new();
        let mut matching_slots = 0;
        for seed in 0..1024 {
            let wood = object_slot(Surface::Wood, seed, None);
            let cloth = object_slot(Surface::Fabric, seed, None);
            assert_eq!(wood, object_slot(Surface::WoodEdge, seed + 1, Some(seed)));
            assert_eq!(cloth, object_slot(Surface::FabricAlt, seed + 1, Some(seed)));
            assert!(wood < COUNT && cloth < COUNT);
            matching_slots += usize::from(wood == cloth);
            pairs.insert((
                wood % structure_count(Surface::Wood),
                cloth % structure_count(Surface::Fabric),
            ));
        }
        assert_eq!(pairs.len(), 6);
        assert!(
            (40..140).contains(&matching_slots),
            "unrelated substrates remain coupled: {matching_slots}"
        );
    }
    #[test]
    fn molded_plastic_pigments_span_dark_light_and_colored_devices() {
        let (mut dark, mut light, mut chromatic) = (0, 0, 0);
        for seed in 0..512 {
            let c = plastic_color(&mut stream(seed, 92));
            assert_eq!(c, plastic_color(&mut stream(seed, 92)));
            let c = c.to_srgba();
            let v = [c.red, c.green, c.blue];
            assert!(v.iter().all(|v| (0.0..=1.0).contains(v)));
            dark += usize::from(v.iter().all(|v| *v < 0.25));
            light += usize::from(v.iter().all(|v| *v > 0.55));
            chromatic += usize::from(
                v.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                    - v.iter().copied().fold(f32::INFINITY, f32::min)
                    > 0.12,
            );
        }
        assert!(dark > 150 && light > 150 && chromatic > 15);
    }
    #[test]
    fn input_devices_and_printer_housings_do_not_use_glazed_ceramic() {
        use super::super::super::{
            layout::ObjectKind,
            objects::{audit, build_object},
        };
        for kind in [ObjectKind::Keyboard, ObjectKind::Printer] {
            for seed in 0..128 {
                let o = audit::fixture(kind, seed);
                let a = build_object(&o);
                assert!(
                    !a.parts.keys().any(|(s, _)| *s == Surface::Ceramic),
                    "{kind:?}/{seed}"
                );
                assert!(a.parts.keys().any(|(s, _)| *s == Surface::Plastic));
            }
        }
    }
}
