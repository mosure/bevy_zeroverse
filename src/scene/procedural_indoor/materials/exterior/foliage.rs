//! A distant spray represents a cluster of leaves. Keep the blotches and
//! channels between shoots much larger than the veins used on individual
//! leaves, and let the mip chain integrate them at long range.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

const SLOT: usize = 215;
pub(crate) const LABEL: &str = "plant#finish215";

pub(super) fn supports(surface: Surface, slot: usize) -> bool {
    slot == SLOT && matches!(surface, Surface::Leaf | Surface::LeafLight)
}

struct Dapple {
    seed: u64,
    period: Vec2,
    tint: Vec3,
    growth: Vec3,
    lift: f32,
}

impl Dapple {
    fn sample(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"BoxHedge"));
        // Neighboring foliage shares the cool or olive cast of the old
        // leaves. New growth is lighter and leans toward yellow.
        let tint = Vec3::new(0.18, 0.29, 0.056).lerp(Vec3::new(0.065, 0.225, 0.14), r.random())
            * r.random_range(0.51..1.);
        Self {
            seed,
            period: Vec2::new(r.random_range(1.26..2.28), r.random_range(0.95..1.79)),
            tint,
            growth: tint * Vec3::new(1.78, 1.45, 1.04),
            lift: r.random_range(0.015..0.042),
        }
    }

    fn at(&self, uv: Vec2) -> (Vec3, f32, f32) {
        let noise = |q: Vec2, nx, ny, s| periodic_noise(q.x, q.y, nx, ny, self.seed ^ s);
        let rise = noise(uv, 4, 3, 23);
        let shoot = noise(uv + 0.13 * rise, 12, 9, 7);
        let patch = field::smooth(((0.44 * rise + 0.56 * shoot - 0.15) * 1.48).clamp(0., 1.));
        let tip = noise(uv + 0.031 * shoot, 31, 27, 137);
        let leaf = field::smooth((2.6 * (tip - 0.30)).clamp(0., 1.));
        let color = Vec3::new(0.27, 0.31, 0.37).lerp(Vec3::new(0.92, 0.95, 0.70), patch)
            * (0.60 + 0.40 * leaf);
        (
            color,
            self.lift * (0.68 * patch + 0.32 * leaf),
            0.89 - 0.28 * leaf,
        )
    }
}

pub(super) fn install(
    seed: u64,
    images: &mut impl AssetStore<Image>,
    materials: &mut impl AssetStore<StandardMaterial>,
    used: Option<&BTreeSet<(Surface, usize)>>,
    result: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    let mut shared = None;
    for surface in [Surface::Leaf, Surface::LeafLight] {
        let key = (surface, SLOT);
        if used.is_some_and(|s| !s.contains(&key)) {
            continue;
        }
        let (plant, source) = shared.get_or_insert_with(|| {
            let plant = Dapple::sample(seed);
            let mut source =
                sheet::sheet_material::<64>(images, plant.period, 0., 1., |p| plant.at(p));
            source.double_sided = true;
            source.cull_mode = None;
            source.reflectance = 0.32;
            (plant, source)
        });
        let mut mat = source.clone();
        let c = if surface == Surface::Leaf {
            plant.tint
        } else {
            plant.growth
        };
        mat.base_color = Color::linear_rgb(c.x, c.y, c.z);
        result.insert(key, materials.add(mat));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn courtyard_foliage_batches_layered_color_and_normals_into_one_used_sheet() {
        let mut images = Assets::<Image>::default();
        let mut materials = Assets::<StandardMaterial>::default();
        let mut handles = BTreeMap::new();
        let mut used = BTreeSet::new();
        install(1399, &mut images, &mut materials, Some(&used), &mut handles);
        assert!(images.is_empty() && handles.is_empty());
        for surface in [Surface::Leaf, Surface::LeafLight] {
            assert_eq!(
                finish_slot(surface, &format!("{LABEL}#exterior")),
                Some(SLOT)
            );
            assert!(registered_finish(surface, SLOT));
            used.insert((surface, SLOT));
        }
        assert!(!supports(Surface::WoodEdge, SLOT));
        install(1399, &mut images, &mut materials, Some(&used), &mut handles);
        assert_eq!((handles.len(), images.len()), (2, 3));
        let [old, new] = [Surface::Leaf, Surface::LeafLight]
            .map(|s| materials.get(&handles[&(s, SLOT)]).unwrap());
        assert_eq!(old.base_color_texture, new.base_color_texture);
        assert_eq!(old.normal_map_texture, new.normal_map_texture);
        assert_eq!(
            old.metallic_roughness_texture,
            new.metallic_roughness_texture
        );
        assert_ne!(old.base_color, new.base_color);
        assert_eq!(old.alpha_mode, AlphaMode::Opaque);
        assert!(old.double_sided && old.cull_mode.is_none());
        for handle in [
            old.base_color_texture.as_ref(),
            old.normal_map_texture.as_ref(),
            old.metallic_roughness_texture.as_ref(),
        ] {
            let map = images.get(handle.unwrap()).unwrap();
            assert_eq!(map.texture_descriptor.mip_level_count, 7);
            let bytes = &map.data.as_ref().unwrap()[..64 * 64 * 4];
            let mut channel = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| p[1])
                .collect::<Vec<_>>();
            channel.sort_unstable();
            assert!(channel[3800] - channel[300] > 10);
        }
        for seed in 0..48 {
            let dapple = Dapple::sample(seed);
            let p = Vec2::new(0.18, 0.84);
            let (a, h, rough) = dapple.at(p);
            let (b, j, other) = dapple.at(p + Vec2::ONE);
            assert!(a.abs_diff_eq(b, 1e-4) && (h - j).abs() < 1e-5 && (rough - other).abs() < 1e-4);
        }
    }
}
