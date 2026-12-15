//! Lightweight per-lamp emission bindings; no new image synthesis or lights.
use super::*;
use crate::scene::procedural_indoor::{
    layout::ObjectKind, objects, photometry, preparation::AssetStore,
};
use std::collections::BTreeMap;

pub(crate) fn source_id(label: &str) -> Option<usize> {
    label
        .split('#')
        .find_map(|tag| tag.strip_prefix("source")?.parse().ok())
}

/// Eight reserved channels per instance; unused channels are never allocated.
pub(crate) fn source_key(label: &str) -> Option<(usize, usize)> {
    let id = source_id(label)?;
    let channel = label
        .split('#')
        .find_map(|s| s.strip_prefix("bulb")?.parse::<usize>().ok())
        .unwrap_or(0);
    (channel < 8).then_some((id, channel))
}
pub(crate) fn transport_slot(label: &str) -> Option<usize> {
    let (id, channel) = source_key(label)?;
    usize::MAX.checked_sub(id.checked_mul(8)?.checked_add(channel)?)
}

#[cfg(test)]
pub(crate) fn area(object: &super::super::layout::IndoorObject) -> f32 {
    area_at(object, super::super::layout::GENERATOR_VERSION)
}

fn area_at(object: &super::super::layout::IndoorObject, version: u32) -> f32 {
    match object.kind {
        ObjectKind::FloorLamp => objects::standing_lamp::emitting_area(object),
        ObjectKind::DeskLamp => objects::accessories::lamps::emitting_area(object),
        ObjectKind::ExtractionHood => {
            objects::public::service::hood::FilterDeck::installed(object).emitting_area_m2()
        }
        ObjectKind::CeilingPendant => objects::equipment::pendant::parameters(object)
            .lens
            .emitting_area_m2(),
        ObjectKind::WallSconce => {
            let p = objects::equipment::sconce::parameters(object);
            if version >= objects::equipment::sconce::FITTED {
                p.emitting_area_m2()
            } else {
                std::f32::consts::PI * p.diffuser_radius.powi(2)
            }
        }
        _ => 1.,
    }
}

pub(super) fn build(
    scene: &IndoorManifest,
    template: &Handle<StandardMaterial>,
    materials: &mut impl AssetStore<StandardMaterial>,
) -> BTreeMap<(usize, usize), Handle<StandardMaterial>> {
    let template = materials.get(template).expect("light material").clone();
    let mut bindings = BTreeMap::new();
    for o in scene
        .objects
        .iter()
        .filter(|o| photometry::is_emitter_at(o.kind, scene.generator_version))
    {
        if o.kind == ObjectKind::StringLights {
            let p = objects::equipment::signals::string_program(o);
            let scale = objects::equipment::signals::strings::illumination_scale(scene);
            for channel in 0..p.colors_srgb.len() {
                let mut material = template.clone();
                material.emissive = p.emission(channel, scale).expect("sampled bulb channel");
                let tint = Vec3::from_array(p.colors_srgb[channel]).lerp(Vec3::ONE, 0.32);
                material.base_color = Color::srgb(tint.x, tint.y, tint.z);
                bindings.insert((o.id, channel), materials.add(material));
            }
            continue;
        }
        for channel in 0..photometry::emission_channels(o) {
            let mut material = template.clone();
            if let Some(emission) = photometry::decorative_emission_channel(o, channel) {
                material.emissive = emission;
                if o.kind == ObjectKind::ExitSign {
                    material.base_color = objects::equipment::signals::exit::appearance(o, channel)
                        .expect("valid exit emission channel")
                        .0;
                }
            } else if o.kind == ObjectKind::ExtractionHood {
                let deck = objects::public::service::hood::FilterDeck::installed(o);
                material.emissive =
                    photometry::lamp_emission(scene, deck.power(scene, o), deck.emitting_area_m2());
            } else {
                let power = photometry::lamp(scene, o);
                material.emissive =
                    photometry::lamp_emission(scene, power, area_at(o, scene.generator_version));
            }
            bindings.insert((o.id, channel), materials.add(material));
        }
    }
    bindings
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn legend_palette_is_independent_of_mount_and_correctly_bound() {
        use crate::scene::procedural_indoor::objects::{
            audit, build_object,
            equipment::signals::exit::{appearance, parameters},
        };
        let mut scene =
            IndoorManifest::generate_with_humans(0, Default::default(), 0.6, 0, 0.).unwrap();
        scene.objects.clear();
        for seed in 0..32 {
            let mut o = audit::fixture(ObjectKind::ExitSign, seed);
            let style = parameters(&o).legend;
            let color = appearance(&o, 0);
            for variant in 0..4 {
                o.variant = variant;
                assert_eq!(parameters(&o).legend, style);
                assert_eq!(appearance(&o, 0), color);
            }
            o.id = seed as usize;
            scene.objects.push(o);
        }
        let mut materials = Assets::<StandardMaterial>::default();
        let base = materials.add(StandardMaterial::default());
        let bindings = build(&scene, &base, &mut materials);
        for o in &scene.objects {
            for ((s, label), _) in build_object(o).parts {
                if s != Surface::Light {
                    continue;
                }
                let key = source_key(&label).unwrap();
                let material = materials.get(&bindings[&key]).unwrap();
                let (base, emission) = appearance(o, key.1).unwrap();
                assert_eq!(material.base_color, base);
                assert_eq!(material.emissive, emission);
                assert!(material.base_color_texture.is_none());
            }
        }
    }
    #[test]
    fn colored_strands_bind_distinct_bounded_channels_without_textures() {
        let mut scene =
            IndoorManifest::generate_with_humans(0, Default::default(), 0.6, 0, 0.).unwrap();
        scene.objects = (0..32)
            .map(|seed| {
                let mut o = objects::audit::fixture(ObjectKind::StringLights, seed);
                o.id = seed as usize;
                o
            })
            .collect();
        let mut materials = Assets::<StandardMaterial>::default();
        let base = materials.add(StandardMaterial::default());
        let bindings = build(&scene, &base, &mut materials);
        let mut slots = std::collections::BTreeSet::new();
        let mut colored = 0;
        for o in &scene.objects {
            let p = objects::equipment::signals::string_program(o);
            colored += usize::from(p.color_count() > 1);
            let assembly = objects::build_object(o);
            let mut channels = std::collections::BTreeSet::new();
            for ((surface, label), _) in assembly.parts {
                if surface != Surface::Light {
                    continue;
                }
                let (id, channel) = source_key(&label).unwrap();
                assert_eq!(id, o.id);
                assert!(channels.insert(channel));
                assert!(slots.insert(transport_slot(&label).unwrap()));
                let mat = materials.get(&bindings[&(id, channel)]).unwrap();
                assert!(mat.emissive_texture.is_none() && mat.base_color_texture.is_none());
                assert_eq!(
                    mat.emissive,
                    photometry::decorative_emission_channel(o, channel).unwrap()
                );
                let c = Color::srgb_from_array(p.colors_srgb[channel]).to_linear();
                let rgb = Vec3::new(mat.emissive.red, mat.emissive.green, mat.emissive.blue);
                let expected = Vec3::new(c.red, c.green, c.blue);
                assert!((rgb.normalize() - expected.normalize()).length() < 1e-6);
                assert!(rgb.is_finite() && rgb.max_element() <= 2500.);
            }
            assert_eq!(channels.len(), p.colors_srgb.len());
        }
        assert!(colored > 8 && scene.objects.len() - colored > 4);
        assert_eq!(bindings.len(), slots.len());
        assert_eq!(materials.len(), bindings.len() + 1);
        assert!(transport_slot("string_lights#source18446744073709551615#bulb7").is_none());
    }

    #[test]
    fn aperture_materials_match_each_lamp_and_need_no_new_images() {
        let mut scene =
            IndoorManifest::generate_with_humans(6, Default::default(), 0.65, 0, 0.).unwrap();
        scene.objects.clear();
        for kind in [
            ObjectKind::FloorLamp,
            ObjectKind::DeskLamp,
            ObjectKind::CeilingPendant,
            ObjectKind::WallSconce,
            ObjectKind::ExtractionHood,
        ] {
            for seed in 0..32 {
                let mut o = objects::audit::fixture(kind, seed);
                o.id = scene.objects.len();
                scene.objects.push(o);
            }
        }
        let mut materials = Assets::<StandardMaterial>::default();
        let base = materials.add(StandardMaterial::default());
        let variants = build(&scene, &base, &mut materials);
        assert_eq!(variants.len(), scene.objects.len());
        for o in &scene.objects {
            let power = photometry::lamp(&scene, o);
            let mat = materials.get(&variants[&(o.id, 0)]).unwrap();
            let c = photometry::source_color(&scene, power.color).to_linear();
            let scale = power.lumens / (std::f32::consts::PI * area(o).max(0.0001));
            assert_eq!(
                mat.emissive,
                LinearRgba::new(c.red * scale, c.green * scale, c.blue * scale, 1.)
            );
            assert!(mat.emissive_texture.is_none());
            for ((surface, label), _) in objects::build_object(o).parts {
                if surface == Surface::Light {
                    assert_eq!(source_id(&label), Some(o.id));
                    assert!(
                        variants.contains_key(&source_key(&format!("{label}#motion0")).unwrap())
                    );
                }
            }
        }
    }
}
