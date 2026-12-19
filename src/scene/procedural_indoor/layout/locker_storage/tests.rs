#[cfg(not(target_arch = "wasm32"))]
mod optical;

use super::*;
use crate::scene::procedural_indoor::{
    envelope::ray_triangle,
    items::distribution::ClutterSettings,
    motion::{IndoorMotionConfig, IndoorMotionReport},
    objects::{audit, build_manifest_object, Assembly},
    validation::validate_layout,
};

fn loaded(scene: &IndoorManifest) -> impl Iterator<Item = &IndoorObject> {
    scene.objects.iter().filter(|o| {
        o.support
            .is_some_and(|id| scene.objects[id].kind == ObjectKind::Locker)
    })
}

fn changing(seed: u64, cameras: usize) -> IndoorManifest {
    IndoorManifest::generate_with_humans(seed, IndoorLayout::LockerRoom, 0.65, cameras, 0.45)
        .unwrap()
}

#[test]
fn changing_storage_respects_clutter_and_replays_independently_of_camera_count() {
    let mut used = 0;
    for seed in 910..926 {
        for (density, clutter) in [
            (0., ClutterSettings::default()),
            (
                1.,
                ClutterSettings {
                    probability: 0.,
                    ..default()
                },
            ),
            (
                1.,
                ClutterSettings {
                    minimum: 0.,
                    maximum: 0.,
                    ..default()
                },
            ),
        ] {
            let scene = IndoorManifest::generate_with_clutter(
                seed,
                IndoorLayout::LockerRoom,
                density,
                0,
                0.5,
                clutter,
            )
            .unwrap();
            assert!(loaded(&scene).next().is_none());
        }
        let bare_rig = changing(seed, 0);
        if loaded(&bare_rig).next().is_some() {
            let with_rig = changing(seed, 4);
            assert_eq!(bare_rig.objects, with_rig.objects);
            assert_eq!(with_rig.cameras.len(), 4);
            used += 1;
        }
    }
    assert!(used >= 4);
}

#[test]
fn unclaimed_locker_shelves_work_outside_changing_rooms() {
    for layout in [IndoorLayout::Classroom, IndoorLayout::Workshop] {
        let mut kinds = [0; 4];
        for seed in 900..988 {
            let s = IndoorManifest::generate_with_humans(seed, layout, 0.85, 0, 0.35).unwrap();
            validate_layout(&s).unwrap();
            for item in loaded(&s) {
                let owner = &s.objects[item.support.unwrap()];
                assert_eq!(owner.variant & education::CHANGING, 0);
                assert_eq!(s.support_plane(item), Some(SupportPlane::LowerShelf));
                assert!(s.prop_clear(item, owner, SHELF_PLACEMENT_MARGIN_M));
                let cell = build_manifest_object(&s, owner);
                let inverse = owner.transform().compute_affine().inverse();
                bearing(&cell, inverse.transform_point3(item.position));
                kinds[match item.kind {
                    ObjectKind::WaterBottle => 0,
                    ObjectKind::Bag => 1,
                    ObjectKind::StorageBox => 2,
                    ObjectKind::Notebook => {
                        assert!(!literature::parameters(item).opened);
                        3
                    }
                    _ => unreachable!(),
                }] += 1;
            }
        }
        assert!(kinds.iter().all(|&n| n > 0), "{layout:?} {kinds:?}");
    }
}

#[test]
fn extra_storage_follows_the_clutter_setting_without_piling_up_at_the_limit() {
    let mut counts = [0_u32; MAX_ITEMS + 1];
    for seed in 0..256 {
        let mut previous = 0;
        for step in 1..=16 {
            let n = load_limit(step as f32 / 16., &mut stream(seed, 1));
            assert!((previous..=MAX_ITEMS).contains(&n));
            counts[n] += 1;
            previous = n;
        }
    }
    assert!(counts.iter().filter(|&&n| n != 0).count() >= 16);
    assert!(counts[MAX_ITEMS] > 0 && counts[MAX_ITEMS] < 64);
}

#[test]
fn changing_contact_rejects_peers_overhang_rails_and_detached_loads() {
    let mut s = (910..934)
        .map(|seed| changing(seed, 0))
        .find(|s| loaded(s).next().is_some())
        .unwrap();
    let item = loaded(&s).next().unwrap().clone();
    let parent = &s.objects[item.support.unwrap()];
    let mut peer = item.clone();
    peer.id = s.objects.len();
    assert!(!s.prop_clear(&peer, parent, 0.));
    let outside = parent.transform().rotation * Vec3::Z * parent.size.z;
    let mut invalid = item.clone();
    invalid.size.y = parent.size.y;
    assert_eq!(s.support_plane(&invalid), None);
    invalid = item.clone();
    invalid.position += outside;
    assert_eq!(s.support_plane(&invalid), None);
    invalid.position = item.position + Vec3::Y * 0.01;
    s.objects[item.id] = invalid;
    assert!(validate_layout(&s).is_err());
    s.generator_version = STORAGE_VERSION - 1;
    assert_eq!(s.support_plane(&item), None);
}

fn bearing(body: &Assembly, p: Vec3) {
    let d = body
        .parts
        .values()
        .flat_map(|geometry| {
            geometry
                .indices
                .as_chunks::<3>()
                .0
                .iter()
                .filter_map(move |tri| {
                    ray_triangle(
                        p + Vec3::Y * 0.008,
                        Vec3::NEG_Y,
                        tri.map(|i| Vec3::from_array(geometry.positions[i as usize])),
                    )
                })
        })
        .fold(f32::INFINITY, f32::min);
    assert!(
        (d - 0.008).abs() < 0.0001,
        "bearing gap {} m at {p}",
        d - 0.008
    );
}

#[test]
fn changing_storage_uses_real_decks_and_stays_behind_moving_leaves() {
    let mut kinds = [0; 4];
    let mut fronts = [0; 4];
    let (mut empty, mut peak, mut paired, mut shallow, mut tours) = (0, 0, 0, 0, 0);
    let mut vented = 0;
    for seed in 900..980 {
        let mut s = changing(seed, 0);
        validate_layout(&s).unwrap();
        s.indoor_motion = Some(IndoorMotionReport::new(IndoorMotionConfig {
            cabinet_fraction: 1.,
            prop_fraction: 1.,
            max_mechanisms: 128,
            ..default()
        }));
        let count = loaded(&s).count();
        assert!(count <= MAX_ITEMS);
        peak = peak.max(count);
        empty += usize::from(count == 0);
        for case in s.objects.iter().filter(|o| o.kind == ObjectKind::Locker) {
            let mut contents = loaded(&s).filter(|p| p.support == Some(case.id)).peekable();
            if contents.peek().is_none() {
                continue;
            }
            let p = education::parameters(case);
            let body = build_manifest_object(&s, case);
            let mut occupied = std::collections::BTreeSet::new();
            let mut furthest = f32::NEG_INFINITY;
            for item in contents {
                assert!(!item.solid && !item.neighbor && item.id > case.id);
                assert_eq!(s.support_plane(item), Some(SupportPlane::LowerShelf));
                assert!(s.prop_clear(item, case, SHELF_PLACEMENT_MARGIN_M));
                let mesh = build_manifest_object(&s, item);
                assert!(mesh.joints.is_empty());
                audit::check(item, &mesh).unwrap();
                assert!(
                    mesh.bounds().0.y.abs() < 0.001,
                    "{seed} {:?} {:?}",
                    item.kind,
                    mesh.bounds()
                );
                let local =
                    case.transform().compute_affine().inverse() * item.transform().compute_affine();
                let center = local.transform_point3(Vec3::ZERO);
                let deck = p
                    .free_decks(case)
                    .find(|d| {
                        (d.lo.y - center.y).abs() < 1e-5 && center.x > d.lo.x && center.x < d.hi.x
                    })
                    .unwrap();
                if p.front < 2 && !p.bays[deck.bay].open[deck.tier] {
                    assert!(p.fittings.as_ref().unwrap().vents.is_some());
                    vented += 1;
                }
                if deck.upper || deck.lo.y > 1.55 {
                    assert_eq!(item.kind, ObjectKind::KitchenTowel);
                }
                fronts[usize::from(p.front)] += 1;
                shallow += usize::from(deck.upper);
                paired += usize::from(!occupied.insert((deck.bay, deck.tier, deck.upper)));
                kinds[match item.kind {
                    ObjectKind::Bag => 0,
                    ObjectKind::KitchenTowel => 1,
                    ObjectKind::WaterBottle => 2,
                    ObjectKind::StorageBox => 3,
                    _ => unreachable!(),
                }] += 1;
                // Trace to rendered triangles, independently of the support predicate.
                for sample in [
                    Vec3::ZERO,
                    Vec3::new(-0.49, 0., -0.49),
                    Vec3::new(-0.49, 0., 0.49),
                    Vec3::new(0.49, 0., -0.49),
                    Vec3::new(0.49, 0., 0.49),
                ] {
                    bearing(&body, local.transform_point3(sample * item.size));
                }
                for v in mesh.parts.values().flat_map(|g| &g.positions) {
                    let v = local.transform_point3(Vec3::from_array(*v));
                    assert!(
                        v.cmpge(deck.lo - Vec3::splat(0.0001)).all() && v.cmple(deck.hi).all(),
                        "{seed} {:?} {v} {} {}",
                        item.kind,
                        deck.lo,
                        deck.hi
                    );
                    furthest = furthest.max(v.z);
                }
            }
            for j in &body.joints {
                let [bay, tier] = j.hinged_panel.as_ref().unwrap().source.locker().unwrap();
                if !occupied.iter().any(|&(b, t, _)| (b, t) == (bay, tier)) {
                    continue;
                }
                tours += 1;
                for frame in 0..=12 {
                    let at = j.transform(frame as f32 / 12.);
                    for v in j.parts.iter().flat_map(|key| &body.parts[key].positions) {
                        assert!(at.transform_point(Vec3::from_array(*v)).z > furthest + 0.004);
                    }
                }
            }
        }
    }
    eprintln!("80 changing rooms: {empty} clear, max {peak}, kinds {kinds:?}, fronts {fronts:?}, {paired} companions, {shallow} upper, {tours} occupied door sweeps");
    assert!(empty > 4 && peak >= 6 && kinds.iter().all(|n| *n >= 6));
    assert!(fronts.iter().all(|n| *n > 0) && paired > 0 && shallow > 0 && tours > 0 && vented > 0);
}
