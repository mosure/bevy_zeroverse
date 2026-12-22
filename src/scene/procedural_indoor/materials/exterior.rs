//! Bounded exterior finishes reuse baked PBR maps; no per-building atlases.
use super::*;
use crate::scene::procedural_indoor::{layout::stream, preparation::AssetStore};
use rand::Rng;
pub(crate) mod cladding;
pub(crate) mod foliage;
pub(crate) mod glazing;
pub(crate) mod ground;
pub(crate) mod orchard;
pub(crate) mod recess;
pub(crate) mod roofing;
pub(crate) mod solar;

pub(crate) const FIRST: usize = 200;
pub(crate) const COUNT: usize = 6;
const SHADE_FIRST: usize = FIRST + COUNT;
const SHADE_DYES: usize = 4;
const PETAL_FIRST: usize = SHADE_FIRST + SHADE_DYES;
const PETAL_HUES: [f32; 5] = [42., 329., 13., 266., 54.];
const SURFACES: [Surface; 8] = [
    Surface::Concrete,
    Surface::Paint,
    Surface::Terracotta,
    Surface::WoodEdge,
    Surface::Metal,
    Surface::Glass,
    Surface::Soil,
    Surface::FabricAlt,
];

pub(super) fn independent_finish(surface: Surface, slot: usize) -> bool {
    (surface, slot) == solar::KEY
        || (surface, slot) == glazing::KEY
        || cladding::supports(surface, slot)
        || roofing::supports(surface, slot)
}

/// Filter the relief into roughness before packing. Only use this for
/// dielectrics with zero metallic factor and no ambient occlusion map.
/// StandardMaterial reads R for an RG texture. Solari reads G, even on
/// RG textures. Keep the same roughness in both channels at every mip.
fn dielectric_sheet<const SIDE: usize>(
    images: &mut impl AssetStore<Image>,
    period: Vec2,
    sample: impl Fn(Vec2) -> (Vec3, f32, f32),
) -> StandardMaterial {
    let raw = sheet::metric_maps::<SIDE>(period, sample);
    let [color, normals, mut roughness] = filter::images(raw, SIDE as u32);
    let data = roughness.data.as_mut().unwrap();
    for i in 0..data.len() / 4 {
        let r = data[i * 4 + 1];
        data[i * 2..i * 2 + 2].fill(r);
    }
    data.truncate(data.len() / 2);
    roughness.texture_descriptor.format = TextureFormat::Rg8Unorm;
    sheet::material_from_maps(images, period, 0., 1., [color, normals, roughness])
}

pub(crate) fn supports(surface: Surface, slot: usize) -> bool {
    (SURFACES.contains(&surface) && (FIRST..FIRST + COUNT).contains(&slot))
        || recess::supports(surface, slot)
        || foliage::supports(surface, slot)
        || orchard::supports(surface, slot)
        || independent_finish(surface, slot)
        || (surface == Surface::LeafLight
            && (PETAL_FIRST..PETAL_FIRST + PETAL_HUES.len()).contains(&slot))
        || (surface == Surface::FabricAlt
            && (SHADE_FIRST..SHADE_FIRST + SHADE_DYES).contains(&slot))
}

pub(crate) fn petal_slot(seed: u64) -> usize {
    PETAL_FIRST + stream(seed, u64::from_le_bytes(*b"PetalDye")).random_range(0..PETAL_HUES.len())
}

/// Reuse the outdoor canvas dyes and woven maps. Retain the bench's class.
pub(crate) fn patio_cushion(seed: u64, class: &str) -> String {
    let mut dye = stream(seed, u64::from_le_bytes(*b"DeckDyes"));
    if dye.random_bool(0.43) {
        return label(Surface::FabricAlt, class, seed);
    }
    format!(
        "{class}#finish{}",
        SHADE_FIRST + dye.random_range(0..SHADE_DYES)
    )
}

fn petal(material: &mut StandardMaterial, seed: u64, i: usize) {
    let mut dye = stream(seed, u64::from_le_bytes(*b"BloomLot") + i as u64);
    let (s, l) = if i == 4 {
        (0.27, 0.86)
    } else {
        (dye.random_range(0.48..0.82), dye.random_range(0.46..0.70))
    };
    material.base_color = Color::hsl(PETAL_HUES[i] + dye.random_range(-9.0..9.), s, l);
    // Reuse the veined normal/roughness maps and two-sided leaf shading.
    // Chlorophyll is already baked into the original albedo.
    material.base_color_texture = None;
}

/// Both solid and alternating canvas gores use the existing woven PBR maps.
pub(crate) fn shade_labels(seed: u64) -> [String; 2] {
    let mut r = stream(seed, u64::from_le_bytes(*b"PatioDye"));
    let natural = label(Surface::FabricAlt, "other_structure", seed);
    if r.random_bool(0.32) {
        return [natural.clone(), natural];
    }
    let dyed = format!(
        "other_structure#finish{}",
        SHADE_FIRST + r.random_range(0..SHADE_DYES)
    );
    [
        dyed.clone(),
        if r.random_bool(0.32) { natural } else { dyed },
    ]
}

pub(crate) fn label(surface: Surface, name: &str, seed: u64) -> String {
    if SURFACES.contains(&surface) {
        let slot = stream(seed, 6392).random_range(FIRST..FIRST + COUNT);
        format!("{name}#finish{slot}")
    } else {
        name.into()
    }
}

/// Exterior pigments are independent of the coordinated interior palette. The
/// base map supplies mineral/coating/timber microstructure, normals and ORM.
pub(crate) fn apply(material: &mut StandardMaterial, seed: u64, surface: Surface, slot: usize) {
    let mut r = stream(seed, 6393 + slot as u64 * 41 + surface as u64);
    let (hue, sat, light) = match surface {
        Surface::Terracotta => (
            r.random_range(9.0..42.0),
            r.random_range(0.20..0.52),
            r.random_range(0.32..0.65),
        ),
        Surface::Concrete => (
            r.random_range(22.0..52.0),
            r.random_range(0.015..0.12),
            r.random_range(0.42..0.93),
        ),
        Surface::Soil => (
            r.random_range(25.0..60.0),
            r.random_range(0.12..0.32),
            r.random_range(0.28..0.65),
        ),
        Surface::WoodEdge => (
            r.random_range(18.0..43.0),
            r.random_range(0.09..0.38),
            r.random_range(0.30..0.92),
        ),
        Surface::Metal => (
            r.random_range(20.0..240.0),
            r.random_range(0.01..0.15),
            r.random_range(0.20..0.78),
        ),
        Surface::FabricAlt if slot >= SHADE_FIRST => {
            let hue = [11., 211., 134., 44.][slot - SHADE_FIRST];
            (
                hue + r.random_range(-9.0..9.),
                r.random_range(0.30..0.57),
                r.random_range(0.35..0.56),
            )
        }
        Surface::FabricAlt => (
            r.random_range(18.0..58.0),
            r.random_range(0.015..0.13),
            r.random_range(0.40..0.83),
        ),
        Surface::Glass => (
            r.random_range(170.0..235.0),
            r.random_range(0.02..0.22),
            r.random_range(0.08..0.30),
        ),
        _ => (
            r.random_range(0.0..360.0),
            r.random_range(0.015..0.26),
            r.random_range(0.35..0.94),
        ),
    };
    material.base_color = Color::hsl(hue, sat, light);
    material.uv_transform *=
        bevy::math::Affine2::from_translation(Vec2::new(r.random(), r.random()));
    if surface == Surface::Glass {
        // These distant panes are opaque facade proxies with real mass behind
        // them, not portals into an unmodelled building. Fresnel/reflections
        // remain dielectric; never turn windows into emissive or metallic tiles.
        material.base_color_texture = None;
        material.normal_map_texture = None;
        material.metallic_roughness_texture = None;
        material.occlusion_texture = None;
        material.alpha_mode = AlphaMode::Opaque;
        material.specular_transmission = 0.;
        material.diffuse_transmission = 0.;
        material.metallic = 0.;
        material.reflectance = 0.5;
        material.perceptual_roughness = r.random_range(0.06..0.30);
        material.clearcoat = 0.;
    } else {
        material.perceptual_roughness *= r.random_range(0.88..1.);
    }
}

pub(super) fn build(
    scene: &IndoorManifest,
    base: &[Handle<StandardMaterial>],
    images: &mut impl AssetStore<Image>,
    materials: &mut impl AssetStore<StandardMaterial>,
    used: Option<&std::collections::BTreeSet<(Surface, usize)>>,
) -> std::collections::BTreeMap<(Surface, usize), Handle<StandardMaterial>> {
    let mut result = std::collections::BTreeMap::new();
    use super::super::architecture::outdoors;
    if scene.generator_version >= outdoors::ELEVATION_VERSION {
        cladding::install(scene.material_seed(), images, materials, used, &mut result);
        let (laminate, panes, roofs) = used.map_or_else(
            || outdoors::street_finishes(scene),
            |keys| {
                (
                    keys.contains(&solar::KEY),
                    keys.contains(&glazing::KEY),
                    keys.iter().any(|&(s, k)| roofing::supports(s, k)),
                )
            },
        );
        if roofs {
            roofing::install(scene.material_seed(), images, materials, used, &mut result);
        }
        if laminate {
            result.insert(
                solar::KEY,
                materials.add(solar::laminate(scene.material_seed(), images)),
            );
        }
        if panes {
            result.insert(
                glazing::KEY,
                materials.add(glazing::material(scene, images)),
            );
        }
    }
    if scene.generator_version >= recess::VERSION {
        recess::evening::install(scene, base, images, materials, used, &mut result);
        recess::install(
            scene.material_seed(),
            base,
            images,
            materials,
            used,
            &mut result,
        );
    }
    if scene.generator_version >= super::super::envelope::courtyard::OPEN_EDGE_VERSION {
        foliage::install(scene.material_seed(), images, materials, used, &mut result);
        orchard::install(scene.material_seed(), base, materials, used, &mut result);
        for i in 0..PETAL_HUES.len() {
            let key = (Surface::LeafLight, PETAL_FIRST + i);
            if used.is_some_and(|set| !set.contains(&key)) {
                continue;
            }
            let mut m = materials.get(&base[key.0 as usize]).unwrap().clone();
            petal(&mut m, scene.material_seed(), i);
            result.insert(key, materials.add(m));
        }
    }
    for surface in SURFACES {
        let count = if surface == Surface::FabricAlt
            && scene.generator_version >= super::super::envelope::courtyard::TERRACE_VERSION
        {
            COUNT + SHADE_DYES
        } else {
            COUNT
        };
        for slot in FIRST..FIRST + count {
            if used.is_some_and(|keys| !keys.contains(&(surface, slot))) {
                continue;
            }
            let mut material = materials.get(&base[surface as usize]).unwrap().clone();
            apply(&mut material, scene.material_seed(), surface, slot);
            result.insert((surface, slot), materials.add(material));
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parasol_canvas_uses_registered_solid_and_panel_dyes() {
        let mut dyes = std::collections::BTreeSet::new();
        let mut striped = 0;
        let mut natural = 0;
        for seed in 0..128 {
            let labels = shade_labels(seed);
            assert_eq!(labels, shade_labels(seed));
            striped += usize::from(labels[0] != labels[1]);
            for label in labels {
                let slot = finish_slot(Surface::FabricAlt, &label).unwrap();
                assert!(registered_finish(Surface::FabricAlt, slot));
                if slot < SHADE_FIRST {
                    natural += 1;
                } else {
                    dyes.insert(slot);
                    assert!(!supports(Surface::Glass, slot));
                }
            }
        }
        assert_eq!(dyes.len(), SHADE_DYES);
        assert!((8..64).contains(&striped) && natural > 24);
    }
    #[test]
    fn near_and_proxy_windows_resolve_under_both_glass_policies() {
        use crate::render::glass::AnnotationGlass;
        use crate::scene::procedural_indoor::IndoorQuality;
        let mut proxy = StandardMaterial::default();
        apply(&mut proxy, 31, Surface::Glass, FIRST);
        assert!(AnnotationGlass::Through.includes(Some(&proxy)));
        assert!(finish_slot(Surface::Glass, "window#exterior").is_none());
        for quality in [IndoorQuality::Auto, IndoorQuality::Portable] {
            let mut pane = StandardMaterial::default();
            glass::GlassRecipe::sample(31, Surface::Glass).apply(&mut pane, quality);
            assert!(AnnotationGlass::Surface.includes(Some(&pane)));
            assert!(!AnnotationGlass::Through.includes(Some(&pane)));
        }
    }
    #[test]
    fn exterior_tags_resolve_after_annotation_ownership_and_keep_maps() {
        for surface in SURFACES {
            for seed in 0..64 {
                let label = format!("{}#exterior", label(surface, "window", seed));
                let slot = finish_slot(surface, &label).unwrap();
                assert!(registered_finish(surface, slot));
                let mut images = Assets::<Image>::default();
                let maps = images.add(Image::default());
                let mut a = StandardMaterial {
                    normal_map_texture: Some(maps.clone()),
                    metallic_roughness_texture: Some(maps),
                    ..default()
                };
                let base = a.clone();
                apply(&mut a, seed, surface, slot);
                assert!(a.perceptual_roughness > 0. && a.perceptual_roughness <= 1.);
                if surface == Surface::Glass {
                    assert_eq!(a.specular_transmission, 0.);
                    assert_eq!(a.metallic, 0.);
                    assert_eq!(a.alpha_mode, AlphaMode::Opaque);
                } else {
                    assert_eq!(a.normal_map_texture, base.normal_map_texture);
                    assert_eq!(
                        a.metallic_roughness_texture,
                        base.metallic_roughness_texture
                    );
                }
            }
        }
    }
}
