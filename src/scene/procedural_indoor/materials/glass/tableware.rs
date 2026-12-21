//! Molded table glass and its water-backed inner wall share a small optical
//! palette. A serving adds a water/air interface only when it contains water.
use super::GlassRecipe;
use crate::scene::procedural_indoor::{
    clutter::beverages::PRESSED_GLASS,
    layout::{stream, IndoorManifest, ObjectKind},
    materials::{MaterialSelection, Surface},
    preparation::AssetStore,
    IndoorQuality,
};
use bevy::prelude::*;
use rand::Rng;
use std::collections::BTreeMap;

const FIRST: usize = 1160;
pub(crate) const IMMERSED: &str = "drink_container#finish1163";

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub(crate) enum Tint {
    Flint,
    Aqua,
    Amber,
}
impl Tint {
    pub(crate) fn sample(r: &mut impl Rng) -> Self {
        match r.random_range(0..20) {
            0..=2 => Self::Aqua,
            3..=4 => Self::Amber,
            _ => Self::Flint,
        }
    }
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Flint => "drink_container#finish1160",
            Self::Aqua => "drink_container#finish1161",
            Self::Amber => "drink_container#finish1162",
        }
    }
}
pub(crate) fn supports(surface: Surface, slot: usize) -> bool {
    surface == Surface::ContainerGlass && (FIRST..=FIRST + 3).contains(&slot)
}

// StandardMaterial traces a short slab. The ray budget does not resolve
// every interface inside a hollow vessel. Model a short effective path
// through the curved sides, sharing one recipe per active tint. Values
// below are linear transmittance at a 4 mm reference thickness.
fn pressed(seed: u64, finish: usize) -> GlassRecipe {
    let mut r = stream(seed, u64::from_le_bytes(*b"WallTint") ^ finish as u64);
    let (a, b) = match finish {
        1 => ([0.49, 0.88, 0.83], [0.83, 0.97, 0.92]),
        2 => ([0.88, 0.54, 0.29], [0.99, 0.86, 0.66]),
        _ => match r.random_range(0..8) {
            0 => ([0.94, 0.97, 0.97], [0.99; 3]),
            1..=3 => ([0.78, 0.90, 0.945], [0.94, 0.97, 0.99]),
            4..=6 => ([0.78, 0.925, 0.88], [0.945, 0.99, 0.955]),
            _ => ([0.80, 0.82, 0.83], [0.935, 0.93, 0.915]),
        },
    };
    let color = Vec3::from_array(a).lerp(Vec3::from_array(b), r.random());
    GlassRecipe {
        ior: 1.52,
        roughness: r.random_range(0.017..0.068),
        thickness_m: r.random_range(0.0023..0.0056),
        attenuation: color.to_array(),
        attenuation_distance_m: 0.004,
    }
}

fn material(seed: u64, finish: usize, quality: IndoorQuality, version: u32) -> StandardMaterial {
    let mut m = StandardMaterial::default();
    let recipe = if finish != 3 && version >= PRESSED_GLASS {
        pressed(seed, finish)
    } else {
        original(seed, finish)
    };
    recipe.apply(&mut m, quality);
    if !quality.specular_transmission() {
        m.base_color = m.base_color.with_alpha([0.13, 0.29, 0.33, 0.035][finish]);
    }
    m
}

fn original(seed: u64, finish: usize) -> GlassRecipe {
    let mut r = stream(seed, u64::from_le_bytes(*b"TableIOR") ^ finish as u64);
    let glass_ior = 1.52;
    let attenuation = match finish {
        1 => [0.49, 0.87, 0.81],
        2 => [0.90, 0.60, 0.29],
        _ => [0.95, 0.99, 0.985],
    };
    GlassRecipe {
        // The inner face below the meniscus borders water rather than air.
        ior: if finish == 3 {
            glass_ior / 1.333
        } else {
            glass_ior
        },
        roughness: r.random_range(0.014..0.042),
        thickness_m: 0.002,
        attenuation,
        attenuation_distance_m: r.random_range(0.0028..0.0060),
    }
}

pub(crate) fn install(
    scene: &IndoorManifest,
    quality: IndoorQuality,
    materials: &mut impl AssetStore<StandardMaterial>,
    selection: Option<&MaterialSelection>,
    variants: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    let mut active = [false; 4];
    if let Some(s) = selection {
        for (i, used) in active.iter_mut().enumerate() {
            *used = s.finishes.contains(&(Surface::ContainerGlass, FIRST + i));
        }
    } else {
        use crate::scene::procedural_indoor::{clutter::beverages, materials::flask::Stock};
        for o in &scene.objects {
            if o.kind == ObjectKind::DrinkingGlass {
                active.fill(true);
                break;
            }
            if o.kind == ObjectKind::WaterBottle
                && scene.generator_version >= beverages::bottle::WALL_CONTACT
            {
                let p = beverages::parameters(o);
                if let Stock::Clear(tint) = Stock::sample(o, &p) {
                    active[tint as usize] = true;
                    active[3] |= !p.empty;
                }
            }
        }
    }
    for (finish, used) in active.into_iter().enumerate() {
        let key = (Surface::ContainerGlass, FIRST + finish);
        if used {
            variants.insert(
                key,
                materials.add(material(
                    scene.material_seed(),
                    finish,
                    quality,
                    scene.generator_version,
                )),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        render::glass::AnnotationGlass,
        scene::procedural_indoor::materials::{finish_slot, registered_finish},
    };
    #[test]
    fn tableware_finishes_follow_portable_and_transmissive_annotation_paths() {
        let labels = [
            Tint::Flint.label(),
            Tint::Aqua.label(),
            Tint::Amber.label(),
            IMMERSED,
        ];
        for (i, label) in labels.into_iter().enumerate() {
            let slot = finish_slot(Surface::ContainerGlass, label).unwrap();
            assert_eq!(slot, FIRST + i);
            assert!(registered_finish(Surface::ContainerGlass, slot));
            for q in [IndoorQuality::Auto, IndoorQuality::Portable] {
                let m = material(17, i, q, PRESSED_GLASS);
                assert_eq!(m.specular_transmission > 0., q.specular_transmission());
                assert!(
                    m.ior > 1. && m.normal_map_texture.is_none() && m.base_color_texture.is_none()
                );
                assert!(
                    !AnnotationGlass::Through.includes(Some(&m))
                        && AnnotationGlass::Surface.includes(Some(&m))
                );
                assert_eq!(m.ior < 1.2, i == 3);
            }
        }
    }

    #[test]
    fn different_lots_transmit_a_range_of_light_without_changing_the_water_interface() {
        let mut pale = 0;
        let mut deeper = 0;
        for seed in 0..128 {
            let clear = pressed(seed, 0);
            let aqua = pressed(seed, 1);
            let amber = pressed(seed, 2);
            let flint = clear.luminous_transmittance(1.);
            pale += usize::from(flint > 0.87);
            deeper += usize::from(flint < 0.84);
            assert!((0.65..0.92).contains(&flint));
            assert!(aqua.attenuation[1] > aqua.attenuation[0]);
            assert!(amber.attenuation[0] > amber.attenuation[2]);
            for (i, glass) in [clear, aqua, amber].into_iter().enumerate() {
                let m = material(seed, i, IndoorQuality::Auto, PRESSED_GLASS);
                assert_eq!(m.thickness, glass.thickness_m);
                assert_eq!(
                    m.attenuation_color,
                    Color::linear_rgb(
                        glass.attenuation[0],
                        glass.attenuation[1],
                        glass.attenuation[2]
                    )
                );
                assert_eq!(
                    material(seed, i, IndoorQuality::Auto, PRESSED_GLASS - 1).thickness,
                    0.002
                );
            }
            let wet = material(seed, 3, IndoorQuality::Auto, PRESSED_GLASS);
            let legacy = material(seed, 3, IndoorQuality::Auto, PRESSED_GLASS - 1);
            assert_eq!(wet.ior, legacy.ior);
            assert_eq!(wet.thickness, legacy.thickness);
            assert_eq!(wet.attenuation_color, legacy.attenuation_color);
        }
        assert!(pale > 8 && deeper > 8);
    }
}
