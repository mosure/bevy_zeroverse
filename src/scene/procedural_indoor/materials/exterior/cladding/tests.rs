use super::*;

#[test]
fn brick_and_block_repeat_exactly_across_bonds_without_losing_the_pointing() {
    for surface in STOCK {
        let mut seen = [0; COUNT];
        let mut plain = 0;
        let mut offsets = BTreeSet::new();
        for seed in 0..384 {
            let name = facade(surface, seed);
            assert_eq!(name, facade(surface, seed));
            let key = finish_slot(surface, &name).unwrap();
            assert!(registered_finish(surface, key));
            if supports(surface, key) {
                seen[key - FIRST] += 1;
            } else {
                plain += 1;
            }
            let bond = Bond::sample(seed, surface);
            offsets.insert(bond.offset.to_bits());
            let uv = Vec2::new(0.171875, 0.875);
            let unit = bond.sample_texel::<128>(uv);
            assert_eq!(unit, bond.sample_texel::<128>(uv + Vec2::X));
            assert_eq!(unit, bond.sample_texel::<128>(uv + Vec2::Y));
            let center = Vec2::new(0.5 / 8., 0.5 / 16.);
            let mortar = bond.sample_texel::<128>(Vec2::new(center.x, 0.));
            let block = bond.sample_texel::<128>(center);
            assert!(mortar.1 < block.1 && mortar.2 > block.2);
        }
        assert!(seen.iter().all(|&count| count > 18) && plain > 24);
        assert!(offsets.len() >= 2);
    }
}

#[test]
fn all_tints_share_their_installed_maps_without_rebaking_interior_stock() {
    use crate::scene::procedural_indoor::layout::IndoorLayout;
    let scene =
        IndoorManifest::generate_with_humans(7652317, IndoorLayout::OpenOffice, 0.65, 0, 0.)
            .unwrap();
    for surface in STOCK {
        let mut selection = MaterialSelection {
            surfaces: [surface].into(),
            finishes: Default::default(),
            direct_surfaces: Default::default(),
        };
        let mut images = Assets::<Image>::default();
        let mut materials = Assets::<StandardMaterial>::default();
        let mut finishes = BTreeMap::new();
        let seed = scene.material_seed();
        install(
            seed,
            &mut images,
            &mut materials,
            Some(&selection.finishes),
            &mut finishes,
        );
        assert!(images.is_empty());
        for i in 0..COUNT {
            selection.select_finish(surface, FIRST + i);
        }
        assert!(selection.omits_parent_maps(&scene, surface));
        install(
            seed,
            &mut images,
            &mut materials,
            Some(&selection.finishes),
            &mut finishes,
        );
        assert_eq!(finishes.len(), COUNT);
        assert_eq!(images.len(), 3);
        let master = materials.get(&finishes[&(surface, FIRST)]).unwrap();
        for m in finishes
            .values()
            .skip(1)
            .map(|key| materials.get(key).unwrap())
        {
            assert_eq!(master.base_color_texture, m.base_color_texture);
            assert_eq!(master.normal_map_texture, m.normal_map_texture);
            assert_eq!(
                master.metallic_roughness_texture,
                m.metallic_roughness_texture
            );
            assert_ne!(master.base_color, m.base_color);
            assert_ne!(master.uv_transform.translation, m.uv_transform.translation);
        }
        let levels = if surface == Surface::Terracotta { 8 } else { 7 };
        for (_, image) in images.iter() {
            assert_eq!(image.texture_descriptor.mip_level_count, levels);
        }
        selection.direct_surfaces.insert(surface);
        assert!(!selection.omits_parent_maps(&scene, surface));
    }
}

/// Measure only the new, demand-selected image sheets. Avoid building the
/// scene cubemap or procedural surface parents in this CPU budget check.
#[test]
#[ignore = "profile street finishes on the paired assembly seeds"]
fn installed_facade_sheets_fit_the_site_budget() {
    use crate::scene::procedural_indoor::{
        architecture::outdoors, layout::IndoorLayout, objects::Assembly,
    };
    for seed in 7_651_001..7_651_193 {
        let mut room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        room.generator_version = outdoors::ELEVATION_VERSION;
        let mut site = Assembly::default();
        outdoors::build(&mut site, &room);
        let keys = site
            .parts
            .keys()
            .filter_map(|(surface, label)| {
                let slot = finish_slot(*surface, label)?;
                super::super::independent_finish(*surface, slot).then_some((*surface, slot))
            })
            .collect::<BTreeSet<_>>();
        let mut images = Assets::<Image>::default();
        let mut materials = Assets::<StandardMaterial>::default();
        let t = std::time::Instant::now();
        let built = super::super::build(&room, &[], &mut images, &mut materials, Some(&keys));
        let us = t.elapsed().as_micros();
        assert_eq!(built.len(), keys.len());
        let bytes: usize = images
            .iter()
            .map(|(_, m)| m.data.as_ref().unwrap().len())
            .sum();
        // At most two masonry and two roofing profiles, each with
        // three maps. The solar sheet and the two glazing maps are shared.
        assert!(images.len() <= 4 * 3 + 3 && bytes <= (1 << 20));
        println!("STOCK {seed} {} {} {bytes} {us}", keys.len(), images.len());
    }
}
