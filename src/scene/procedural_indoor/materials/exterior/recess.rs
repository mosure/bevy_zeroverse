//! Diffuse sky occlusion in the shallow rooms visible across a street or
//! court. They are beyond the probe grid. Direct sun and specular reflections
//! are still evaluated by Bevy. Only the lining receives this approximation.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

pub(crate) mod evening;

pub(crate) const VERSION: u32 = 498;
const FIRST: usize = 216;
const LINING: [Surface; 2] = [Surface::Paint, Surface::WoodEdge];
// Nonlinear steps concentrate precision at the dark end. Keep a small
// contribution even when roller shades admit only secondary bounce.
const OCCLUSION: [u8; 4] = [12, 26, 49, 88];

#[derive(Clone, Copy)]
pub(crate) struct Light(usize);

impl Light {
    pub(crate) fn sample(front: Vec2, depth: f32, opening: f32) -> Self {
        // Flux entering the glazed face is distributed across the back,
        // floor, ceiling and returns. Deeper reveals and drawn shades lower
        // the fraction of incident sky seen by the average surface.
        let area = front.x * front.y + 2. * depth * front.element_sum();
        let share = opening / area;
        Self([0.072, 0.145, 0.267].partition_point(|&bound| share > bound))
    }

    pub(crate) fn label(self, surface: Surface, name: &str) -> String {
        debug_assert!(LINING.contains(&surface));
        format!("{name}#finish{}", FIRST + self.0)
    }
}

pub(super) fn supports(surface: Surface, slot: usize) -> bool {
    ((FIRST..FIRST + OCCLUSION.len()).contains(&slot) && LINING.contains(&surface))
        || evening::supports(surface, slot)
}

fn uniform(value: u8) -> Image {
    Image::new(
        Extent3d::default(),
        TextureDimension::D2,
        vec![value],
        TextureFormat::R8Unorm,
        RenderAssetUsages::default(),
    )
}

pub(super) fn install(
    seed: u64,
    base: &[Handle<StandardMaterial>],
    images: &mut impl AssetStore<Image>,
    materials: &mut impl AssetStore<StandardMaterial>,
    used: Option<&BTreeSet<(Surface, usize)>>,
    result: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    for (i, strength) in OCCLUSION.into_iter().enumerate() {
        let mut map = None;
        for surface in LINING {
            let key = (surface, FIRST + i);
            if used.is_some_and(|s| !s.contains(&key)) {
                continue;
            }
            let mut stock = materials.get(&base[surface as usize]).unwrap().clone();
            apply(&mut stock, seed, surface, key.1);
            if surface == Surface::Paint {
                let mut r = stream(seed, u64::from_le_bytes(*b"RoomCoat") + i as u64);
                stock.base_color = Color::hsl(
                    if r.random_bool(0.64) {
                        r.random_range(28.0..58.)
                    } else {
                        r.random_range(170.0..238.)
                    },
                    r.random_range(0.02..0.12),
                    r.random_range(0.56..0.84),
                );
            }
            stock.occlusion_texture = Some(
                map.get_or_insert_with(|| images.add(uniform(strength)))
                    .clone(),
            );
            result.insert(key, materials.add(stock));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn courtyard_daylight_follows_the_unshaded_area_and_reuses_linear_ao() {
        let front = Vec2::new(8., 3.);
        let keys = [0., 6., 11., 19.].map(|area| Light::sample(front, 1.5, area));
        assert_eq!(keys.map(|v| v.0), [0, 1, 2, 3]);
        assert!(Light::sample(front, 3., 11.).0 < keys[2].0);
        let mut used = BTreeSet::new();
        for s in LINING {
            let tag = keys[2].label(s, "wall");
            let slot = finish_slot(s, &format!("{tag}#exterior")).unwrap();
            assert!(registered_finish(s, slot));
            used.insert((s, slot));
        }
        let mut images = Assets::default();
        let mut materials = Assets::default();
        let material = materials.add(StandardMaterial::default());
        let base = vec![material; LINING.into_iter().map(|s| s as usize).max().unwrap() + 1];
        let mut output = BTreeMap::new();
        install(
            98,
            &base,
            &mut images,
            &mut materials,
            Some(&used),
            &mut output,
        );
        assert_eq!(output.len(), 2);
        assert_eq!(images.len(), 1);
        for h in output.values() {
            let m = materials.get(h).unwrap();
            let ao = images.get(m.occlusion_texture.as_ref().unwrap()).unwrap();
            assert_eq!(ao.texture_descriptor.format, TextureFormat::R8Unorm);
            assert_eq!(ao.data.as_deref(), Some(&OCCLUSION[2..3]));
        }
    }
}
