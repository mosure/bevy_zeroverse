use super::*;
use crate::scene::procedural_indoor::layout::IndoorLayout;

#[test]
fn opaque_marks_share_the_selected_backing_and_cost_no_images() {
    let scene =
        IndoorManifest::generate_with_humans(1, IndoorLayout::YogaStudio, 0.65, 0, 0.).unwrap();
    let mut count = 0;
    for s in [
        Stock::NaturalCork,
        Stock::ToastedCork,
        Stock::Diamond,
        Stock::Ribbed,
        Stock::Pebbled,
    ] {
        let (surface, label) = s.key();
        let mut selection = MaterialSelection {
            surfaces: [surface].into(),
            finishes: Default::default(),
            direct_surfaces: Default::default(),
        };
        let mut images = Assets::<Image>::default();
        let mut materials = Assets::<StandardMaterial>::default();
        let mut vars = BTreeMap::new();
        install(&scene, &mut materials, Some(&selection), &mut vars);
        assert!(vars.is_empty());
        for ink in Ink::ALL {
            let k = ink.slot(s);
            assert!(registered_finish(surface, k));
            let base = parent(surface, k).unwrap();
            assert!(label.contains(&format!("#finish{base}#")));
            selection.select_finish(surface, k);
            assert!(selection.finishes.contains(&(surface, base)));
        }
        assert!(selection.omits_parent_maps(&scene, surface));
        super::super::install(
            &scene,
            &mut images,
            &mut materials,
            Some(&selection),
            &mut vars,
        );
        cork::install(
            &scene,
            &mut images,
            &mut materials,
            Some(&selection),
            &mut vars,
        );
        assert_eq!((vars.len(), images.len()), (1, 3));
        let plain = vars.values().next().unwrap().clone();
        install(&scene, &mut materials, Some(&selection), &mut vars);
        assert_eq!((vars.len(), materials.len(), images.len()), (4, 4, 3));
        let cut = materials.get(&plain).unwrap();
        for ink in Ink::ALL {
            let m = materials.get(&vars[&(surface, ink.slot(s))]).unwrap();
            assert!(matches!(m.alpha_mode, AlphaMode::Opaque));
            assert_eq!(m.uv_transform, cut.uv_transform);
            assert_eq!(m.normal_map_texture, cut.normal_map_texture);
            assert_eq!(m.metallic_roughness_texture, cut.metallic_roughness_texture);
            assert!(m.base_color_texture.is_none() && cut.base_color_texture.is_some());
            count += 1;
        }
    }
    assert_eq!(count, 15);
}
