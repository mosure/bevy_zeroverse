use super::*;
use crate::scene::procedural_indoor::{
    envelope::ray_triangle,
    objects::{self, audit, storage::bookcase},
    validation::validate_layout,
};
use std::collections::BTreeSet;

mod service;

fn fixture() -> IndoorManifest {
    let mut s =
        IndoorManifest::generate_with_humans(14, IndoorLayout::Conference, 0.65, 0, 0.).unwrap();
    s.objects.clear();
    s.room_size = Vec3::new(12., 4., 12.);
    s.envelope = None;
    s.program = None;
    s.ceiling_installation = None;
    s.rug_supports.clear();
    s
}

#[test]
fn rack_top_uses_the_rendered_deck_instead_of_the_posts() {
    let mut room = fixture();
    let mut support = (0..128)
        .map(|seed| audit::fixture(ObjectKind::Bookcase, seed))
        .find(|o| bookcase::parameters(o).rack.is_some())
        .unwrap();
    support.id = 0;
    support.yaw = 0.79;
    support.position = Vec3::ZERO;
    let program = bookcase::parameters(&support);
    let (lo, hi) = program.top_bounds(support.size);
    let a = objects::build_object(&support);
    let x = (program.bays[0].left + program.bays[0].right) * 0.5;
    for (z, present) in [
        (lo.y - 0.006, false),
        (lo.y + 0.006, true),
        (hi.y - 0.006, true),
        (hi.y + 0.006, false),
    ] {
        let p = Vec3::new(x, support.size.y + 0.02, z);
        let touches = a.parts.values().any(|g| {
            g.indices.as_chunks::<3>().0.iter().any(|tri| {
                ray_triangle(
                    p,
                    Vec3::NEG_Y,
                    tri.map(|i| Vec3::from_array(g.positions[i as usize])),
                )
                .is_some_and(|t| (t - 0.02).abs() < 1e-5)
            })
        });
        assert_eq!(present, touches);
    }
    let mut o = audit::fixture(ObjectKind::Vase, 145);
    o.id = 1;
    o.solid = false;
    o.support = Some(0);
    o.size = Vec3::new(0.105, 0.15, 0.105);
    o.yaw = support.yaw;
    room.objects.push(support.clone());
    for (z, fits) in [(lo.y + 0.041, false), (hi.y - 0.04, false), (0., true)] {
        o.position = support
            .transform()
            .transform_point(Vec3::new(x, support.size.y, z));
        room.generator_version = shelf_set::VERSION - 1;
        assert!(room.prop_clear(&o, &support, 0.));
        room.generator_version = shelf_set::VERSION;
        assert_eq!(room.prop_clear(&o, &support, 0.), fits);
    }
}

#[test]
fn high_display_shelves_are_not_desks_and_ignore_camera_and_object_order() {
    let mut room = fixture();
    let mut shelf = audit::fixture(ObjectKind::WallShelf, 1);
    shelf.size = Vec3::new(1.33, 0.25, 0.36);
    shelf.yaw = 0.71;
    let mut other = audit::fixture(ObjectKind::Chair, 6);
    other.position = Vec3::new(3., 0., -3.);
    other.id = 0;
    let mut placements = [0; 3];
    let mut uses = BTreeSet::new();
    let mut dressed = 0;
    let mut mid = 0;
    let structure = PlacementStructure::from(Vec::new());
    for seed in 0..192 {
        shelf.seed = seed;
        shelf.id = 0;
        shelf.position = Vec3::Y * 0.64;
        assert!(!room.display_shelf(&shelf));
        shelf.position.y = 1.01;
        mid += usize::from(room.display_shelf(&shelf));
        shelf.position.y = 1.61;
        assert!(room.display_shelf(&shelf));
        room.objects = vec![shelf.clone()];
        room.scatter_clutter();
        assert_eq!(room.objects.len(), 1);
        room.furnish_shelf_stock(&structure);
        let mut expected = room.objects[1..].to_vec();
        dressed += usize::from(!expected.is_empty());
        for prop in &mut expected {
            assert!(matches!(
                prop.kind,
                ObjectKind::Vase | ObjectKind::Bowl | ObjectKind::Books | ObjectKind::StorageBox
            ));
            assert_eq!(room.support_plane(prop), Some(SupportPlane::Top));
            assert!(room.ornament_clear(prop, &shelf));
            let p = shelf
                .transform()
                .compute_affine()
                .inverse()
                .transform_point3(prop.position);
            placements[if p.x < -0.2 {
                0
            } else if p.x > 0.2 {
                2
            } else {
                1
            }] += 1;
            uses.insert((prop.kind as usize, prop.variant >> 9));
            prop.id += 1;
            prop.support = Some(1);
        }
        shelf.id = 1;
        room.objects = vec![other.clone(), shelf.clone()];
        room.furnish_shelf_stock(&structure);
        assert_eq!(&room.objects[2..], &expected);
    }
    assert!((48..144).contains(&mid));
    assert!((60..182).contains(&dressed), "{dressed}");
    assert!(placements.iter().all(|n| *n >= 20), "{placements:?}");
    assert!(uses.len() >= 6, "{uses:?}");
}

#[test]
fn local_supplies_follow_nearby_furniture_and_respect_reach() {
    use ObjectKind::*;
    let mut room = fixture();
    let mut ledge = audit::fixture(WallShelf, 0);
    ledge.id = 0;
    ledge.position = Vec3::Y;
    for (marker, products) in [
        (Printer, &[DocumentTray, DeskOrganizer, Notebook][..]),
        (Monitor, &[Speaker][..]),
        (Kettle, &[Dishware][..]),
    ] {
        let mut activity = audit::fixture(marker, 1);
        activity.id = 1;
        activity.position = Vec3::Z;
        room.objects = vec![ledge.clone(), activity.clone()];
        let mut seen = BTreeSet::new();
        let mut slots = [0; 3];
        let mut high = 0;
        for seed in 0..256 {
            ledge.seed = seed;
            let sample = |s: &IndoorManifest| nearby::supply(s, &ledge, 1.30, 0.38, 3);
            let result = sample(&room);
            room.objects[1].neighbor = true;
            assert_eq!(sample(&room), None);
            room.objects[1].neighbor = false;
            room.objects[1].position.z = 3.;
            assert_eq!(sample(&room), None);
            room.objects[1].position.z = 1.;
            // A second, more distant example contributes no extra weight.
            room.objects.push(activity.clone());
            room.objects[2].position.z = 1.8;
            room.objects[2].id = 2;
            assert_eq!(sample(&room), result);
            room.objects.pop();
            high += usize::from(nearby::supply(&room, &ledge, 2.15, 0.38, 3).is_some());
            if let Some((slot, product)) = result {
                slots[slot] += 1;
                assert!(products.contains(&product));
                seen.insert(product as usize);
            }
        }
        assert_eq!(seen.len(), products.len());
        assert!(slots.iter().all(|&x| x > 5));
        assert!(slots.iter().sum::<usize>() < 155);
        assert_eq!(high > 0, marker == Monitor);
    }
}

#[test]
fn ledge_supplies_fit_their_mesh_and_leave_other_contents_clear() {
    use ObjectKind::*;
    let mut room = fixture();
    let mut ledge = audit::fixture(Bookcase, 0);
    ledge.id = 0;
    ledge.size = Vec3::new(1.45, 1.27, 0.46);
    ledge.position = Vec3::ZERO;
    let mut seen = BTreeSet::new();
    let structure = PlacementStructure::from(Vec::new());
    for seed in 0..384 {
        ledge.seed = seed;
        room.objects = vec![ledge.clone()];
        for (index, kind) in [Printer, Display, CoffeeMaker].into_iter().enumerate() {
            let mut marker = audit::fixture(kind, index as u64);
            marker.id = index + 1;
            marker.position = Vec3::new(index as f32 - 1., 0., 1.25);
            room.objects.push(marker);
        }
        room.furnish_shelf_stock(&structure);
        let mut supplies = 0;
        for o in &room.objects[4..] {
            if !matches!(
                o.kind,
                Speaker | DocumentTray | DeskOrganizer | Notebook | Dishware
            ) {
                continue;
            }
            assert!(room.ornament_clear(o, &ledge));
            assert_eq!(o.support, Some(0));
            assert!((o.position.y - ledge.size.y).abs() < 1e-6);
            if o.kind == Dishware {
                assert_eq!(o.variant, dishware::SPARE_PLATES);
            }
            let mesh = objects::build_manifest_object(&room, o);
            audit::check(o, &mesh).unwrap();
            seen.insert(o.kind as usize);
            supplies += 1;
        }
        assert!(supplies <= 1);
    }
    assert_eq!(seen.len(), 5, "{seen:?}");
}

#[test]
fn quiet_sideboards_share_a_clear_surface_draw_across_both_stocking_passes() {
    let mut room = fixture();
    let mut support = audit::fixture(ObjectKind::Cabinet, 0);
    support.size = Vec3::new(1.80, 0.82, 0.52);
    let free = PlacementStructure::from(Vec::new());
    let mut quiet = 0;
    let mut occupied = 0;
    let mut old = room.clone();
    old.generator_version = 499;
    for seed in 0..256 {
        support.seed = seed;
        room.objects = vec![support.clone()];
        let p = items::parameters(&room, &support);
        let original = items::parameters(&old, &support);
        assert!(original.occupancy > 0.);
        assert_eq!(original.alignment, p.alignment);
        assert_eq!(original.task_weights, p.task_weights);
        room.scatter_clutter();
        room.furnish_shelf_stock(&free);
        if p.occupancy == 0. {
            quiet += 1;
            assert_eq!(room.objects.len(), 1);
        } else if room.objects.len() > 1 {
            occupied += 1;
        }
    }
    assert!((22..118).contains(&quiet), "{quiet}");
    assert!(occupied > 65, "{occupied}");
}

#[test]
fn empty_clearance_and_full_surfaces_do_not_force_stock() {
    let mut room = fixture();
    let mut support = audit::fixture(ObjectKind::Bookcase, 200);
    support.position = Vec3::ZERO;
    support.id = 0;
    let free = PlacementStructure::from(Vec::new());
    let blocked = PlacementStructure::from(vec![(Vec3::splat(-2.), Vec3::splat(3.))]);
    let mut opportunities = 0;
    for seed in 0..64 {
        support.seed = seed;
        room.objects = vec![support.clone()];
        room.density = 0.;
        room.furnish_shelf_stock(&free);
        assert_eq!(room.objects.len(), 1);
        room.density = 0.85;
        room.furnish_shelf_stock(&blocked);
        assert_eq!(room.objects.len(), 1);
        room.furnish_shelf_stock(&free);
        opportunities += usize::from(room.objects.len() > 1);
        room.objects.truncate(1);
        let mut prior = audit::fixture(ObjectKind::StorageBox, seed);
        prior.id = 1;
        prior.support = Some(0);
        prior.position = Vec3::Y * support.size.y;
        prior.size = Vec3::new(support.size.x - 0.09, 0.17, 0.19);
        prior.yaw = support.yaw;
        room.objects.push(prior);
        room.furnish_shelf_stock(&free);
        assert_eq!(room.objects.len(), 2);
    }
    assert!(opportunities > 16);
}

#[test]
fn taller_ledges_can_display_small_works_and_both_matched_and_mixed_containers() {
    let mut room = fixture();
    let mut shelf = audit::fixture(ObjectKind::WallShelf, 1);
    shelf.size = Vec3::new(1.52, 0.19, 0.38);
    shelf.yaw = 1.76;
    shelf.position = Vec3::Y * 1.72;
    shelf.id = 0;
    let structure = PlacementStructure::from(Vec::new());
    let mut shown = 0;
    let mut matched = 0;
    let mut mixed = 0;
    for seed in 0..512 {
        room.seed = seed;
        shelf.seed = seed;
        room.objects = vec![shelf.clone()];
        room.furnish_small_works(&[]);
        shown += usize::from(room.objects.len() > 1);
        room.furnish_shelf_stock(&structure);
        for item in &room.objects[1..] {
            assert!(room.ornament_clear(item, &shelf));
            assert_eq!(item.support, Some(0));
        }
        for pair in room.objects[1..].windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            if a.kind != ObjectKind::StorageBox || b.kind != a.kind {
                continue;
            }
            assert_ne!(a.seed, b.seed);
            if b.finish_seed.is_some() {
                assert_eq!(b.size, a.size);
                assert_eq!(b.finish_seed, Some(a.finish_seed.unwrap_or(a.seed)));
                matched += 1;
            } else {
                mixed += 1;
            }
        }
    }
    assert!(shown > 0 && shown < 256, "{shown}");
    assert!(matched > 0 && mixed > 0, "{matched} {mixed}");
}

#[test]
fn fixed_ledge_contents_precede_occupants_and_their_belongings() {
    // In this reception room an occupant's loose bounds touched the
    // second vase. Drawing stock last rerolled its position and yaw.
    let sample = |people| {
        let room =
            IndoorManifest::generate_with_humans(11, IndoorLayout::Mixed, 0.65, 0, people).unwrap();
        validate_layout(&room).unwrap();
        let vases = room
            .objects
            .iter()
            .filter(|o| {
                !o.neighbor
                    && o.kind == ObjectKind::Vase
                    && o.support
                        .is_some_and(|id| room.objects[id].kind == ObjectKind::Bookcase)
            })
            .cloned()
            .collect::<Vec<_>>();
        assert!(vases.len() >= 2);
        assert!(vases.iter().all(|vase| {
            room.prop_clear(vase, &room.objects[vase.support.unwrap()], 0.01)
                && crate::scene::procedural_indoor::humans::supported_prop_clear(&room, vase)
        }));
        (vases, room.humans.iter().filter(|h| !h.neighbor).count())
    };
    let (empty, occupants) = sample(0.);
    assert_eq!(occupants, 0);
    let (full, occupants) = sample(1.);
    assert!(occupants > 0);
    assert_eq!(empty, full);
}

#[test]
fn seeded_furnished_ledge_replays_with_or_without_a_rig() {
    let sample = |seed, n| {
        IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, n, 0.45).unwrap()
    };
    let mut checked = Vec::new();
    for seed in 5_020_301..=5_020_337 {
        let room = sample(seed, 0);
        let Some(support) = room.objects.iter().find_map(|o| {
            shelf_set::installed(o, room.generator_version)
                .then(|| room.objects[o.support.unwrap()].kind)
        }) else {
            continue;
        };
        if checked.contains(&support) {
            continue;
        }
        checked.push(support);
        let with_cameras = sample(seed, 4);
        validate_layout(&room).unwrap();
        validate_layout(&with_cameras).unwrap();
        assert_eq!(room.objects, with_cameras.objects);
        if checked.len() == 2 {
            return;
        }
    }
    panic!("no distinct furnished support pair in sweep: {checked:?}");
}

#[test]
fn shelf_occupants_clear_projecting_window_boards() {
    use crate::scene::procedural_indoor::architecture::facade::{overlaps_sill, sill_limit};
    let mut checks = 0;
    for seed in [5_020_345, 5_020_447, 5_020_312] {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.45).unwrap();
        validate_layout(&scene).unwrap();
        for o in scene.objects.iter().filter(|o| !o.neighbor) {
            if o.kind == ObjectKind::WallShelf {
                let deck = o.position.y + o.size.y;
                assert!(sill_limit(&scene, o, deck, deck + 0.18, 0.).is_none());
            }
            if let Some(id) = o.support {
                checks += usize::from(scene.objects[id].kind == ObjectKind::WallShelf);
                assert!(
                    !overlaps_sill(&scene, o, 0.),
                    "seed {seed}, object {}",
                    o.id
                );
            }
        }
    }
    assert!(checks > 0);
}
