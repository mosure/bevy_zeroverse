use super::*;
use crate::scene::procedural_indoor::{
    layout::IndoorLayout,
    objects::{audit, build_object},
};
use sha2::{Digest, Sha256};

#[test]
fn a_label_seen_through_the_neck_blocks_the_drink_behind_it() {
    // In 5021512 an elevated view through a bottle's clear upper wall
    // read the depth of a can up to 10 cm behind the opaque label.
    let o = (0..64)
        .map(|seed| audit::fixture(ObjectKind::WaterBottle, seed))
        .find(|o| beverages::parameters(o).style < 2)
        .unwrap();
    let old = Print::for_object(&o);
    let film = old.at_version(BACKED_LABELS);
    let retail = (Surface::Plastic, old.slot);
    let bottle = (Surface::Plastic, film.slot);
    let mut scene =
        IndoorManifest::generate_with_humans(13, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    scene.objects.clear();
    let mut stock = None;
    for version in [BACKED_LABELS - 1, BACKED_LABELS] {
        scene.generator_version = version;
        let backed = version >= BACKED_LABELS;
        let key = if backed { bottle } else { retail };
        let assembly = super::super::super::objects::build_object_at_version(&o, None, version);
        let id = Print::for_object(&o).at_version(version).label();
        assert!(assembly.parts.contains_key(&(Surface::Plastic, id)));
        // The standalone material viewer can supply a part list without a
        // corresponding room object. The keyed finish must work there too.
        for slots in [Some(vec![key]), Some(vec![key, retail]), None] {
            let selection = slots.map(|keys| MaterialSelection {
                finishes: keys.into_iter().collect(),
                surfaces: Default::default(),
                direct_surfaces: Default::default(),
            });
            if selection.is_none() {
                scene.objects.push(o.clone());
            }
            let mut images = Assets::default();
            let mut mats = Assets::default();
            let mut variants = BTreeMap::new();
            install(
                &scene,
                &mut images,
                &mut mats,
                selection.as_ref(),
                &mut variants,
            );
            scene.objects.clear();
            let label = mats.get(&variants[&key]).unwrap();
            assert_eq!(label.cull_mode.is_none(), backed);
            assert_eq!(label.double_sided, backed);
            let map = images
                .get(label.base_color_texture.as_ref().unwrap())
                .unwrap();
            let digest = Sha256::digest(map.data.as_ref().unwrap());
            assert_eq!(digest, *stock.get_or_insert(digest));
            assert_eq!(images.len(), 1);
            if let Some(handle) = variants.get(&retail) {
                let m = mats.get(handle).unwrap();
                assert!(!m.double_sided && m.cull_mode.is_some());
                assert_eq!(m.base_color_texture, label.base_color_texture);
            }
        }
    }
}

#[test]
fn installed_packaging_matches_consumed_parts_and_replays_filtered_ink_per_lot() {
    let mut scene =
        IndoorManifest::generate_with_humans(13, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    scene.objects.clear();
    let mut sel = MaterialSelection {
        surfaces: Default::default(),
        finishes: Default::default(),
        direct_surfaces: Default::default(),
    };
    let bake = |s: &IndoorManifest, sel: Option<&MaterialSelection>| {
        let mut images = Assets::default();
        let mut mats = Assets::default();
        let mut variants = BTreeMap::new();
        install(s, &mut images, &mut mats, sel, &mut variants);
        assert_eq!(mats.len(), variants.len());
        let mut maps = BTreeMap::new();
        for (&key, h) in &variants {
            let mat = mats.get(h).unwrap();
            assert_eq!(mat.metallic > 0.9, key == (Surface::Metal, ALLOY));
            if let Some(texture) = mat.base_color_texture.as_ref() {
                let im = images.get(texture).unwrap();
                assert_eq!(im.texture_descriptor.format, TextureFormat::Rgba8UnormSrgb);
                assert_eq!(im.texture_descriptor.mip_level_count, 9);
                let ImageSampler::Descriptor(sampler) = &im.sampler else {
                    panic!("missing repeat sampler")
                };
                assert_eq!(sampler.address_mode_u, ImageAddressMode::Repeat);
                assert_eq!(sampler.address_mode_v, ImageAddressMode::ClampToEdge);
                assert_eq!(sampler.mipmap_filter, ImageFilterMode::Linear);
                assert!(mat.clearcoat > 0. && mat.metallic == 0.);
                let bytes = im.data.as_ref().unwrap();
                assert!(bytes.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
                maps.insert(key, <[u8; 32]>::from(Sha256::digest(bytes)));
            }
        }
        assert_eq!(maps.len(), images.len());
        (variants.into_keys().collect::<BTreeSet<_>>(), maps)
    };
    assert_eq!(bake(&scene, None).0.len(), 0);
    for seed in 0..128 {
        for kind in [ObjectKind::SodaCan, ObjectKind::WaterBottle] {
            let mut o = audit::fixture(kind, seed);
            o.finish_seed = Some(seed);
            for (s, l) in build_object(&o).parts.into_keys() {
                if let Some(i) = finish_slot(s, &l).filter(|i| supports(s, *i)) {
                    assert!(registered_finish(s, i));
                    sel.finishes.insert((s, i));
                }
            }
            scene.objects.push(o);
        }
    }
    let full = bake(&scene, None);
    assert_eq!(full.0, sel.finishes);
    assert_eq!(full, bake(&scene, Some(&sel)));
    let unique: BTreeSet<_> = full.1.values().copied().collect();
    assert_eq!(unique.len(), 2 * LOTS);
    let mut retail_finishes = BTreeSet::new();
    scene.objects.clear();
    for seed in 0..20 {
        let mut fixture = audit::fixture(ObjectKind::GroceryDisplay, seed);
        fixture.size.y = 1.48;
        if seed % 2 == 1 {
            fixture.variant |=
                crate::scene::procedural_indoor::objects::public::retail::REFRIGERATED;
        }
        for (surface, label) in build_object(&fixture).parts.into_keys() {
            if let Some(i) = finish_slot(surface, &label).filter(|i| supports(surface, *i)) {
                retail_finishes.insert((surface, i));
            }
        }
        scene.objects.push(fixture);
    }
    assert!(retail_finishes.iter().any(|(s, _)| *s == Surface::Paper));
    assert!(retail_finishes.contains(&(Surface::Paper, tickets::FINISH)));
    sel.finishes = retail_finishes;
    let retail = bake(&scene, None);
    assert_eq!(retail.0, sel.finishes);
    assert_eq!(retail, bake(&scene, Some(&sel)));
    for s in [Surface::Plastic, Surface::Paper] {
        assert!(retail
            .0
            .iter()
            .any(|&(surface, i)| surface == s && chilled_print(surface, i)));
    }
    // Archived two-sided merchandise still uses exactly the original
    // package artwork when replayed from immediately before shelf tickets.
    scene.generator_version = tickets::VERSION - 1;
    sel.finishes.remove(&(Surface::Paper, tickets::FINISH));
    let plain = bake(&scene, None);
    assert_eq!(plain, bake(&scene, Some(&sel)));
    assert_eq!(plain.0, sel.finishes);
    for (k, v) in &plain.1 {
        assert_eq!(retail.1.get(k), Some(v));
    }
    // An old manifest still installs exactly the original artwork for these
    // same objects, through either material preparation path.
    scene.generator_version = 359;
    sel.finishes = scene
        .objects
        .iter()
        .flat_map(|o| {
            crate::scene::procedural_indoor::objects::public::retail::print_finishes(
                o,
                scene.generator_version,
            )
        })
        .collect();
    assert!(sel.finishes.iter().all(|&(s, i)| !chilled_print(s, i)));
    let archived = bake(&scene, None);
    assert_eq!(archived.0, sel.finishes);
    assert_eq!(archived, bake(&scene, Some(&sel)));
    let key = *full.1.keys().next().unwrap();
    sel.finishes = BTreeSet::from([key]);
    let single = bake(&scene, Some(&sel));
    assert_eq!(single.0, sel.finishes);
    assert_eq!(single.1, BTreeMap::from([(key, full.1[&key])]));

    // The non-selective Studio path and filtered capture path must agree
    // on a single atlas and exactly the juice finishes used in these tanks.
    use crate::scene::procedural_indoor::objects::public::dispenser;
    scene.objects.clear();
    sel.finishes.clear();
    scene.generator_version = dispenser::VERSION;
    for seed in 0..64 {
        let o = audit::fixture(ObjectKind::DrinkDispenser, seed);
        for (surface, label) in build_object(&o).parts.into_keys() {
            if let Some(slot) = finish_slot(surface, &label).filter(|i| supports(surface, *i)) {
                sel.finishes.insert((surface, slot));
            }
        }
        scene.objects.push(o);
    }
    let signs = bake(&scene, None);
    assert_eq!(signs.0, sel.finishes);
    assert_eq!(signs.1.len(), 1);
    assert!(signs.1.contains_key(&(Surface::Plastic, drinks::FINISH)));
    assert_eq!(
        sel.finishes
            .iter()
            .filter(|(s, _)| *s == Surface::Drink)
            .count(),
        5
    );
    assert_eq!(signs, bake(&scene, Some(&sel)));
    let mut print = stream(930, u64::from_le_bytes(*b"MenuCard"));
    let first = drinks::pixels(&mut print);
    assert_ne!(first, drinks::pixels(&mut print));
    scene.generator_version -= 1;
    assert!(bake(&scene, None).0.is_empty());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "paired CPU preparation of furnished grocery rooms including material and GI requests"]
fn measure_furnished_grocery_preparation() {
    use crate::scene::procedural_indoor::objects::public::refrigerated_case;
    furnished_grocery_pair(359, |o| refrigerated_case(o).is_some());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "paired CPU preparation of matched stores before and after price cards"]
fn measure_furnished_price_cards() {
    furnished_grocery_pair(tickets::VERSION - 1, |o| tickets::used(o, tickets::VERSION));
}

#[cfg(not(target_arch = "wasm32"))]
fn furnished_grocery_pair(version: u32, include: impl Fn(&IndoorObject) -> bool) {
    use crate::scene::procedural_indoor::preparation::{PreparedIndoor, StagedAssets};
    use std::time::Instant;
    crate::headless::setup_globals(None);
    let rooms: Vec<_> = (56100..56164)
        .filter_map(|seed| {
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::GroceryStore, 0.65, 0, 0.)
                    .unwrap();
            scene.objects.iter().any(&include).then_some(scene)
        })
        .take(8)
        .collect();
    assert_eq!(rooms.len(), 8);
    let mut samples = [Vec::new(), Vec::new()];
    let mut counts = [0, 0];
    for trial in 0..5 {
        for i in [trial % 2, 1 - trial % 2] {
            let start = Instant::now();
            counts[i] = 0;
            for template in &rooms {
                let mut room = template.clone();
                room.generator_version = version + i as u32;
                let owners = (
                    Assets::<Image>::default(),
                    Assets::<StandardMaterial>::default(),
                    Assets::<Mesh>::default(),
                );
                let staged = bevy::tasks::block_on(PreparedIndoor::build_with_materials(
                    room,
                    default(),
                    default(),
                    vec![],
                    StagedAssets::new(&owners.0),
                    StagedAssets::new(&owners.1),
                    StagedAssets::new(&owners.2),
                    true,
                ))
                .unwrap();
                if version == tickets::VERSION - 1 {
                    assert_eq!(
                        staged
                            .material_set
                            .variants
                            .contains_key(&(Surface::Paper, tickets::FINISH)),
                        i == 1
                    );
                }
                counts[i] += staged
                    .material_set
                    .variants
                    .keys()
                    .filter(|&&(s, k)| {
                        (FIRST..FIRST + LOTS).contains(&k) && supports(s, k)
                            || chilled_print(s, k)
                            || k == tickets::FINISH
                    })
                    .count();
                std::hint::black_box(staged);
            }
            if trial > 0 {
                samples[i].push(start.elapsed().as_secs_f64() * 1000.);
            }
        }
    }
    for i in 0..2 {
        samples[i].sort_by(f64::total_cmp);
        eprintln!(
            "furnished_prep version={} rooms={} package_maps={} wall_ms={:?}",
            version + i as u32,
            rooms.len(),
            counts[i],
            samples[i]
        );
    }
}

#[test]
fn stocked_shelves_install_the_same_two_sided_bands_and_cartons_in_both_paths() {
    use crate::scene::procedural_indoor::objects::{
        build_object_at_version, services::cart::stock::CartJob,
    };
    let mut s = IndoorManifest::generate(13, IndoorLayout::Mixed, 0.65, 0).unwrap();
    for kind in [
        ObjectKind::Refrigerator,
        ObjectKind::Pantry,
        ObjectKind::MobileCart,
    ] {
        s.objects.clear();
        for seed in 0..36 {
            let mut o = audit::fixture(kind, seed);
            if kind == ObjectKind::MobileCart {
                CartJob::Beverage.write(&mut o);
            }
            s.objects.push(o);
        }
        for version in [STOCK_PRINT_VERSION - 1, STOCK_PRINT_VERSION] {
            s.generator_version = version;
            let mut sel = MaterialSelection {
                finishes: BTreeSet::new(),
                surfaces: Default::default(),
                direct_surfaces: Default::default(),
            };
            for o in &s.objects {
                let mesh = build_object_at_version(o, None, version);
                let mesh_keys = mesh
                    .parts
                    .keys()
                    .filter_map(|(surface, label)| {
                        let slot = finish_slot(*surface, label)?;
                        supports(*surface, slot).then_some((*surface, slot))
                    })
                    .collect::<BTreeSet<_>>();
                if version == STOCK_PRINT_VERSION {
                    let mut planned = BTreeSet::new();
                    crate::scene::procedural_indoor::objects::kitchen::contents::visit_prints(
                        o,
                        version,
                        |key| {
                            planned.insert(key);
                        },
                    );
                    assert_eq!(mesh_keys, planned, "{kind:?} {}", o.seed);
                }
                sel.finishes.extend(mesh_keys);
            }
            if version < STOCK_PRINT_VERSION {
                assert!(sel.finishes.is_empty());
            } else if kind != ObjectKind::MobileCart {
                assert!(sel.finishes.iter().any(|&(s, i)| chilled_print(s, i)));
                assert!(sel
                    .finishes
                    .iter()
                    .any(|&(_, i)| (FILM..FILM + LOTS).contains(&i)));
            }
            for selection in [None, Some(&sel)] {
                let mut images = Assets::default();
                let mut mats = Assets::default();
                let mut variants = BTreeMap::new();
                install(&s, &mut images, &mut mats, selection, &mut variants);
                assert_eq!(
                    variants.keys().copied().collect::<BTreeSet<_>>(),
                    sel.finishes
                );
                assert!(images.len() <= LOTS * 4);
                for ((_, slot), handle) in variants {
                    let mat = mats.get(&handle).unwrap();
                    let through = (FILM..FILM + LOTS).contains(&slot);
                    assert_eq!(mat.double_sided, through);
                    assert_eq!(mat.cull_mode.is_none(), through);
                    let image = images
                        .get(mat.base_color_texture.as_ref().unwrap())
                        .unwrap();
                    assert_eq!(image.texture_descriptor.mip_level_count, 9);
                }
            }
        }
    }
}
