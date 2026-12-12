use super::*;
use crate::scene::procedural_indoor::layout::ObjectKind;

pub(crate) const BALL_ORANGE: &str = "sports_equipment#finish1510";
pub(crate) const BALL_CREAM: &str = "sports_equipment#finish1511";
pub(crate) const BALL_ACCENT: &str = "sports_equipment#finish1512";
pub(crate) const BALL_SEAM: &str = "sports_equipment#finish1513";
const FIRST: usize = 1510;

pub(super) fn parent(s: Surface, slot: usize) -> Option<usize> {
    (s == Surface::Leather && (FIRST..FIRST + 4).contains(&slot)).then_some(0)
}

pub(super) fn install(
    scene: &IndoorManifest,
    materials: &mut impl AssetStore<StandardMaterial>,
    selection: Option<&MaterialSelection>,
    variants: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    let needed = selection.map_or_else(
        || {
            let mut kinds = [false; 2];
            for o in &scene.objects {
                match o.kind {
                    ObjectKind::Basketball => kinds[0] = true,
                    ObjectKind::Volleyball => kinds[1] = true,
                    _ => continue,
                }
                if kinds == [true; 2] {
                    break;
                }
            }
            [kinds[0], kinds[1], kinds[1], kinds[1]]
        },
        |s| std::array::from_fn(|i| s.finishes.contains(&(Surface::Leather, FIRST + i))),
    );
    for (i, needed) in needed.into_iter().enumerate() {
        let key = (Surface::Leather, FIRST + i);
        if !needed {
            continue;
        }
        let Some((grain, mapping)) = variants
            .get(&(Surface::Leather, 0))
            .and_then(|h| materials.get(h))
            .map(|m| (m.normal_map_texture.clone(), m.uv_transform))
        else {
            continue;
        };
        let mut r = stream(
            scene.material_seed(),
            u64::from_le_bytes(*b"BallDyes") ^ i as u64,
        );
        let (hue, saturation, lightness) = match i {
            0 => (
                r.random_range(16.0..31.),
                r.random_range(0.62..0.87),
                r.random_range(0.40..0.57),
            ),
            1 => (
                r.random_range(38.0..63.),
                r.random_range(0.05..0.22),
                r.random_range(0.83..0.94),
            ),
            3 => (
                r.random_range(22.0..53.),
                r.random_range(0.03..0.15),
                r.random_range(0.48..0.67),
            ),
            _ => (
                [211., 47., 355., 162.][r.random_range(0..4)],
                r.random_range(0.61..0.88),
                r.random_range(0.40..0.57),
            ),
        };
        variants.insert(
            key,
            materials.add(StandardMaterial {
                base_color: Color::hsl(hue, saturation, lightness),
                // An upholstery albedo can already be dark brown and its roughness
                // map includes polished hides. Only the grain belongs on a sports cover.
                normal_map_texture: grain,
                uv_transform: mapping,
                perceptual_roughness: r.random_range(0.72..0.88),
                reflectance: r.random_range(0.31..0.43),
                ..default()
            }),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::layout::IndoorLayout;

    #[test]
    fn sports_covers_share_grain_but_own_their_pigment_and_roughness() {
        let scene =
            IndoorManifest::generate_with_humans(72100, IndoorLayout::Gymnasium, 0.65, 0, 0.)
                .unwrap();
        let mut used = MaterialSelection {
            surfaces: [Surface::Leather].into_iter().collect(),
            finishes: Default::default(),
            direct_surfaces: Default::default(),
        };
        for slot in FIRST..FIRST + 4 {
            used.select_finish(Surface::Leather, slot);
        }
        assert_eq!(used.finishes.len(), 5);
        let mut store = Assets::<StandardMaterial>::default();
        let stock = store.add(StandardMaterial {
            base_color_texture: Some(Handle::default()),
            normal_map_texture: Some(Handle::default()),
            metallic_roughness_texture: Some(Handle::default()),
            clearcoat: 1.,
            ..default()
        });
        let mut materials = BTreeMap::from([((Surface::Leather, 0), stock)]);
        install(&scene, &mut store, Some(&used), &mut materials);
        for i in 0..4 {
            let mat = store
                .get(&materials[&(Surface::Leather, FIRST + i)])
                .unwrap();
            assert!(mat.base_color_texture.is_none() && mat.metallic_roughness_texture.is_none());
            assert!(mat.normal_map_texture.is_some() && mat.perceptual_roughness >= 0.72);
            assert_eq!((mat.metallic, mat.clearcoat), (0., 0.));
            let rgb = mat.base_color.to_srgba();
            if i == 1 {
                assert!(rgb.red.min(rgb.green).min(rgb.blue) > 0.77);
            }
            if i == 0 {
                assert!(rgb.red > 2. * rgb.blue);
            }
        }
    }
}
