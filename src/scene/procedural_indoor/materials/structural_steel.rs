//! Overhead steel is seen almost entirely at grazing angles. Give a structural
//! bay one finish, without the polished appliance maps that turn thin chords
//! into moving pinpoints. Flat ribs retain the room's sheet metal unless they
//! share the same fabrication lot.
use super::*;
use crate::scene::procedural_indoor::{
    architecture::ceiling::framing::{CeilingFraming, FrameSection},
    layout::stream,
    preparation::AssetStore,
};
use rand::Rng;
use std::collections::BTreeMap;

const FIRST: usize = 2460;
pub(crate) const INTRODUCED: u32 = 495;
type Lots = [bool; variants::COUNT];

pub(crate) fn lots(frame: &CeilingFraming, version: u32) -> Lots {
    let mut used = [false; variants::COUNT];
    if version >= INTRODUCED {
        for member in &frame.members {
            if member.material == Surface::Metal && member.section == FrameSection::OpenWeb {
                if let Some(lot) = used.get_mut(member.finish as usize) {
                    *lot = true;
                }
            }
        }
    }
    used
}

pub(crate) fn slot(lots: &Lots, surface: Surface, finish: u8) -> usize {
    let index = finish as usize;
    if surface == Surface::Metal && lots.get(index) == Some(&true) {
        FIRST + index
    } else {
        index
    }
}

pub(super) fn supports(surface: Surface, slot: usize) -> bool {
    surface == Surface::Metal && (FIRST..FIRST + variants::COUNT).contains(&slot)
}

fn material(seed: u64, slot: usize) -> StandardMaterial {
    let mut rng = stream(seed, u64::from_le_bytes(*b"WebSteel") ^ slot as u64);
    let (base_color, metallic, roughness) = match rng.random_range(0..10) {
        0..=3 => {
            // Weathered zinc, with the base color representing reflectance.
            let v = rng.random_range(0.40..0.65);
            (Color::linear_rgb(0.94 * v, 0.98 * v, v), 1., 0.57..0.79)
        }
        4..=6 => {
            let v = rng.random_range(0.15..0.41);
            (Color::srgb(0.93 * v, 0.97 * v, v), 0., 0.55..0.76)
        }
        7..=8 => {
            let v = rng.random_range(0.59..0.88);
            (Color::srgb(v, v * 0.985, v * 0.96), 0., 0.60..0.83)
        }
        _ => {
            let hue = if rng.random_bool(0.5) { 9. } else { 209. };
            (
                Color::hsl(
                    hue + rng.random_range(-8.0..9.0),
                    rng.random_range(0.28..0.59),
                    rng.random_range(0.23..0.42),
                ),
                0.,
                0.53..0.71,
            )
        }
    };
    StandardMaterial {
        base_color,
        metallic,
        perceptual_roughness: rng.random_range(roughness),
        ..default()
    }
}

pub(super) fn install(
    scene: &IndoorManifest,
    materials: &mut impl AssetStore<StandardMaterial>,
    selection: Option<&MaterialSelection>,
    variants: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    let Some(frame) = scene
        .ceiling_installation
        .as_ref()
        .and_then(|c| c.framing.as_ref())
    else {
        return;
    };
    for (index, used) in lots(frame, scene.generator_version).into_iter().enumerate() {
        let key = (Surface::Metal, FIRST + index);
        if used && selection.is_none_or(|s| s.finishes.contains(&key)) {
            variants.insert(key, materials.add(material(scene.material_seed(), key.1)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn web_steel_keeps_a_mix_of_opaque_coatings_and_galvanized_finishes() {
        let mut bare = 0;
        let mut brightness = [0; 3];
        for seed in 0..256 {
            let slot = FIRST + seed as usize % variants::COUNT;
            assert!(registered_finish(Surface::Metal, slot));
            let m = material(seed, slot);
            assert_eq!(m.alpha_mode, AlphaMode::Opaque);
            assert!((0.53..0.84).contains(&m.perceptual_roughness));
            assert!(m.normal_map_texture.is_none() && m.metallic_roughness_texture.is_none());
            assert_eq!(m.base_color, material(seed, slot).base_color);
            if m.metallic != 0. {
                assert_eq!(m.metallic, 1.);
                bare += 1;
            } else {
                let v = m.base_color.to_srgba().green;
                brightness[usize::from(v > 0.33) + usize::from(v > 0.55)] += 1;
            }
        }
        assert!((64..144).contains(&bare));
        assert!(brightness.into_iter().all(|n| n >= 10));
    }
}
