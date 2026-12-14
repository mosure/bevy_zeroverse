//! Shared paperboard liner and packing film. Neither needs an object-specific texture.
use super::*;
use std::collections::BTreeMap;

pub(crate) const VERSION: u32 = 380;
pub(crate) const LINER: usize = 402;
pub(crate) const FILM: usize = 403;

pub(crate) fn supports(surface: Surface, slot: usize) -> bool {
    matches!(
        (surface, slot),
        (Surface::Paper, LINER) | (Surface::Plastic, FILM)
    )
}

pub(crate) fn install(
    scene: &IndoorManifest,
    base: &[Handle<StandardMaterial>],
    materials: &mut impl AssetStore<StandardMaterial>,
    selection: Option<&MaterialSelection>,
    variants: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    // A cart can carry a parcel built as part of its own mesh. Top-level
    // object kinds do not describe the full set of referenced finishes.
    if scene.generator_version < VERSION {
        return;
    }
    for (surface, slot) in [(Surface::Paper, LINER), (Surface::Plastic, FILM)] {
        if selection.is_some_and(|s| !s.finishes.contains(&(surface, slot))) {
            continue;
        }
        let mut r = stream(
            scene.material_seed(),
            u64::from_le_bytes(*b"PackLot ") ^ slot as u64,
        );
        let gain = r.random_range(0.90..1.09);
        let mat = if slot == LINER {
            let mut m = materials
                .get(&base[surface as usize])
                .expect("paper substrate")
                .clone();
            m.base_color = Color::srgb(0.62 * gain, 0.565 * gain, 0.456 * gain);
            m
        } else {
            StandardMaterial {
                base_color: Color::srgb(0.66 * gain, 0.47 * gain, 0.27 * gain),
                perceptual_roughness: r.random_range(0.29..0.44),
                reflectance: 0.45,
                ..default()
            }
        };
        variants.insert((surface, slot), materials.add(mat));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packing_finishes_share_paper_maps_and_only_install_requested_stock() {
        let mut scene =
            IndoorManifest::generate_with_humans(22, Default::default(), 0.5, 0, 0.).unwrap();
        scene.objects.clear();
        let mut assets = Assets::<StandardMaterial>::default();
        let base: Vec<_> = Surface::ALL
            .iter()
            .map(|_| {
                assets.add(StandardMaterial {
                    normal_map_texture: Some(Handle::default()),
                    ..default()
                })
            })
            .collect();
        let mut selected = MaterialSelection {
            surfaces: [Surface::Paper, Surface::Plastic].into(),
            finishes: Default::default(),
            direct_surfaces: Default::default(),
        };
        let mut variants = BTreeMap::new();
        install(&scene, &base, &mut assets, Some(&selected), &mut variants);
        assert!(variants.is_empty());
        selected.select_finish(Surface::Paper, LINER);
        install(&scene, &base, &mut assets, Some(&selected), &mut variants);
        assert_eq!(variants.len(), 1);
        assert!(!selected.omits_parent_maps(&scene, Surface::Paper));
        let paper = assets.get(&variants[&(Surface::Paper, LINER)]).unwrap();
        assert_eq!(
            paper.normal_map_texture,
            assets
                .get(&base[Surface::Paper as usize])
                .unwrap()
                .normal_map_texture
        );
        selected.select_finish(Surface::Plastic, FILM);
        variants.clear();
        install(&scene, &base, &mut assets, Some(&selected), &mut variants);
        assert!(selected.omits_parent_maps(&scene, Surface::Plastic));
        let tape = assets.get(&variants[&(Surface::Plastic, FILM)]).unwrap();
        assert!((0.29..=0.44).contains(&tape.perceptual_roughness));
        assert_eq!(tape.metallic, 0.);
        assert_eq!(tape.alpha_mode, AlphaMode::Opaque);
        assert!(tape.base_color_texture.is_none());
        let finish = (tape.base_color, tape.perceptual_roughness);
        variants.clear();
        install(&scene, &base, &mut assets, None, &mut variants);
        assert_eq!(variants.len(), 2);
        let tape = assets.get(&variants[&(Surface::Plastic, FILM)]).unwrap();
        assert_eq!((tape.base_color, tape.perceptual_roughness), finish);
        assert!(tape.base_color_texture.is_none());
        assert!(tape.normal_map_texture.is_none());
        scene.generator_version = VERSION - 1;
        variants.clear();
        install(&scene, &base, &mut assets, None, &mut variants);
        assert!(variants.is_empty());
    }
}
