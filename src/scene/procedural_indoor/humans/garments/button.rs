//! A single finish for a matching set of garment fasteners. Detail is the
//! existing button draw. Older faces also use that part for the pupil.
use super::super::{stream, HumanOutfit};
use crate::scene::procedural_indoor::geometry::Geometry;
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ButtonMaterial {
    Shell,
    Horn,
    Dyed,
    Covered,
    Brass,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ButtonFinish {
    pub material: ButtonMaterial,
    pub tone: f32,
    pub thickness_m: f32,
    pub roughness: f32,
}

impl ButtonFinish {
    pub(super) fn sample(seed: u64, outfit: HumanOutfit) -> Option<Self> {
        if !outfit.buttoned() {
            return None;
        }
        use ButtonMaterial::*;
        let mut rng = stream(seed, u64::from_le_bytes(*b"SewnBtns"));
        let material = match (outfit, rng.random_range(0..100)) {
            (HumanOutfit::Shirt, 0..45)
            | (HumanOutfit::Polo, 0..27)
            | (HumanOutfit::Cardigan, 0..13) => Shell,
            (HumanOutfit::Shirt, 45..61)
            | (HumanOutfit::Polo, 27..39)
            | (HumanOutfit::Cardigan, 13..50)
            | (HumanOutfit::Blazer, 0..52) => Horn,
            (HumanOutfit::Blazer, 52..73) | (HumanOutfit::Cardigan, 50..56) => Brass,
            (HumanOutfit::Blazer, 73..88) | (HumanOutfit::Cardigan, 56..74) => Covered,
            _ => Dyed,
        };
        let roughness = match material {
            Shell => 0.22..0.49,
            Horn => 0.31..0.61,
            Dyed => 0.27..0.59,
            Covered => 0.72..0.92,
            Brass => 0.27..0.58,
        };
        let thick = match outfit {
            HumanOutfit::Blazer | HumanOutfit::Cardigan => 0.0024..0.0048,
            _ => 0.0015..0.0030,
        };
        Some(Self {
            material,
            tone: rng.random(),
            thickness_m: rng.random_range(thick),
            roughness: rng.random_range(roughness),
        })
    }

    pub(in super::super) fn valid(self) -> bool {
        (0.0..=1.).contains(&self.tone)
            && (0.001..=0.006).contains(&self.thickness_m)
            && (0.18..=1.).contains(&self.roughness)
    }

    pub(in super::super) fn color(self, top: [f32; 3]) -> [f32; 3] {
        use ButtonMaterial::*;
        let t = self.tone;
        let (light, dark) = match self.material {
            Shell => ([0.97, 0.96, 0.92], [0.69, 0.63, 0.49]),
            Horn => ([0.48, 0.32, 0.18], [0.064, 0.054, 0.052]),
            Brass => ([0.96, 0.82, 0.51], [0.57, 0.37, 0.17]),
            Dyed => return top.map(|v| (v * (0.49 + 0.74 * t) + 0.032).min(0.95)),
            Covered => return top.map(|v| v * (0.81 + 0.19 * t)),
        };
        std::array::from_fn(|i| dark[i] + t * (light[i] - dark[i]))
    }

    /// A turned lip and a recessed centre or a covered dome. A shared
    /// profile avoids full-size sphere tessellation for millimetre details.
    pub(super) fn append(self, g: &mut Geometry, base: Vec3, normal: Vec3, r: f32) {
        let t = self.thickness_m.min(r * 0.72);
        let (rim, inset, centre) = match self.material {
            ButtonMaterial::Covered => (0.62, 0.89, 1.),
            ButtonMaterial::Brass => (0.80, 0.85, 0.94),
            ButtonMaterial::Shell | ButtonMaterial::Dyed => (0.74, 1., 0.63),
            ButtonMaterial::Horn => (0.66, 0.94, 0.73),
        };
        let transform = Transform::from_translation(base)
            .with_rotation(Quat::from_rotation_arc(Vec3::Y, normal));
        g.lathe(
            &[
                (0., -0.00055),
                (0.86 * r, 0.),
                (r, 0.18 * t),
                (r, 0.69 * t),
                (0.92 * r, 0.88 * t),
                (rim * r, inset * t),
                ((rim - 0.15) * r, centre * t),
                (0., centre * t),
            ],
            12,
            transform,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::humans::{sample_person, HumanPoseKind, HumanSurface};
    #[test]
    fn buttons_replay_without_recoloring_legacy_pupils() {
        let mut finishes = std::collections::BTreeSet::new();
        let mut checked = 0;
        for seed in 0..160 {
            let mut h = sample_person(
                seed,
                0,
                Vec3::ZERO,
                0.,
                HumanPoseKind::StandingRelaxed,
                None,
                false,
            );
            let a = h.appearance.as_ref().unwrap();
            let saved = a.garment.buttons;
            assert_eq!(saved, ButtonFinish::sample(seed, h.outfit));
            assert_eq!(saved.is_some(), h.outfit.buttoned());
            let Some(finish) = saved else {
                continue;
            };
            assert!(finish.valid());
            let expected = finish.color(a.top);
            let color = h.material_color(HumanSurface::Detail).to_srgba();
            assert_eq!(expected, [color.red, color.green, color.blue]);
            let mut value = serde_json::to_value(&a.garment).unwrap();
            let decoded: crate::scene::procedural_indoor::humans::garments::GarmentProgram =
                serde_json::from_value(value.clone()).unwrap();
            assert_eq!(decoded.buttons, saved);
            value.as_object_mut().unwrap().remove("buttons");
            let old: crate::scene::procedural_indoor::humans::garments::GarmentProgram =
                serde_json::from_value(value).unwrap();
            assert!(old.buttons.is_none());
            h.appearance.as_mut().unwrap().face.optics = None;
            let fallback = h.material_color(HumanSurface::Detail);
            assert_eq!(fallback, Color::srgb(0.042, 0.037, 0.032));
            finishes.insert((finish.material as u8, (color.red * 20.).round() as u8));
            checked += 1;
        }
        assert!(checked > 36 && finishes.len() > 14);
    }

    #[test]
    fn turned_fasteners_are_closed_at_the_placket_and_bounded_in_size() {
        let n = Vec3::new(-0.28, 0.15, -0.95).normalize();
        let mut seen = [false; 5];
        let mut control = Geometry::default();
        control.ellipsoid(Vec3::new(0.006, 0.006, 0.0017), Transform::IDENTITY);
        for seed in 0..64 {
            for outfit in [
                HumanOutfit::Blazer,
                HumanOutfit::Shirt,
                HumanOutfit::Polo,
                HumanOutfit::Cardigan,
            ] {
                let f = ButtonFinish::sample(seed, outfit).unwrap();
                seen[f.material as usize] = true;
                let mut g = Geometry::default();
                f.append(&mut g, Vec3::ZERO, n, 0.006);
                assert!(g.indices.len() * 2 < control.indices.len());
                assert_eq!(g.positions.len(), g.normals.len());
                assert_eq!(g.positions.len(), g.uvs.len());
                for t in g.indices.as_chunks::<3>().0 {
                    let [a, b, c] = t.map(|i| Vec3::from_array(g.positions[i as usize]));
                    let norm = (b - a).cross(c - a);
                    assert!(norm.dot(Vec3::from_array(g.normals[t[0] as usize])) > 0.);
                    for v in [a, b, c] {
                        let depth = v.dot(n);
                        assert!((-0.000551..=f.thickness_m + 1e-6).contains(&depth));
                        assert!((v - n * depth).length() < 0.00601);
                    }
                }
            }
        }
        assert!(seen.into_iter().all(|x| x));
    }
}
