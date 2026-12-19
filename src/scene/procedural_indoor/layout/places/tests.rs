use super::*;
use crate::scene::procedural_indoor::{
    envelope::ray_triangle,
    items::distribution::ClutterSettings,
    objects::{self, audit},
    validation::validate_layout,
};

#[test]
fn late_bags_keep_the_thermostat_reachable_at_floor_and_seat_height() {
    let scene =
        IndoorManifest::generate_with_humans(520, IndoorLayout::Mixed, 0.65, 0, 0.25).unwrap();
    validate_layout(&scene).unwrap();
    let control = scene
        .objects
        .iter()
        .find(|o| o.kind == ObjectKind::Thermostat && !o.neighbor)
        .unwrap();
    let stand = objects::wall::thermostat::standing_point(control);
    let floor = scene.floor_height(stand.xz());
    let mut bag = scene.candidate(
        ObjectKind::Bag,
        stand,
        Vec3::new(0.25, 0.35, 0.13),
        1.18,
        &mut stream(scene.seed, 520),
    );
    for h in [0., 0.47] {
        bag.position = stand.with_y(floor + h);
        // It clears the case but occupies the operator's standing space.
        assert!(bag.bounds().1.y < control.bounds().0.y);
        assert!(!scene.place_unobstructed(&bag, EDGE));
        assert!(!equipment::services::clears_moved_furniture(
            &scene,
            control,
            &bag,
            bag.bounds(),
        ));
        bag.position += control.transform().rotation * Vec3::Z * 0.80;
        assert!(equipment::services::clears_moved_furniture(
            &scene,
            control,
            &bag,
            bag.bounds(),
        ));
    }
}

#[test]
fn seat_belongings_require_open_vacant_seats_and_an_installed_contact() {
    let mut s = IndoorManifest::generate_with_humans(5_020_452, IndoorLayout::Mixed, 0.65, 0, 0.45)
        .unwrap();
    validate_layout(&s).unwrap();
    let i = s.objects.iter().position(bags::on_seat).unwrap();
    let id = s.objects[i].support.unwrap();
    assert_eq!(s.support_plane(&s.objects[i]), Some(SupportPlane::Seat));
    let bag = s.objects[i].clone();
    let chair = s.objects[id].clone();
    assert!(s.prop_clear(&bag, &chair, 0.005));
    // Rotating a rectangle around its centre changes the usable seat area.
    for displacement in [Vec3::Y * 0.005, Vec3::NEG_Y * 0.005, Vec3::X * 0.5] {
        s.objects[i].position = bag.position + displacement;
        assert!(s.support_plane(&s.objects[i]).is_none());
        assert!(validate_layout(&s).is_err());
    }
    s.objects[i] = bag.clone();
    s.objects[i].support = None;
    assert!(validate_layout(&s).is_err());
    s.objects[i] = bag.clone();
    s.objects[i].variant |= bags::BESIDE_SEAT;
    assert!(s.support_plane(&s.objects[i]).is_none());
    s.objects[i] = bag.clone();
    s.humans[0].chair = Some(id);
    assert!(!s.prop_clear(&bag, &chair, 0.));
    for variant in [6, 7, 8, 10] {
        let mut o = chair.clone();
        o.variant = variant;
        assert!(SeatBearing::for_chair(&o, s.generator_version).is_none());
    }
    let folded = (0..100)
        .map(|seed| {
            let mut o = chair.clone();
            o.seed = seed;
            o.variant = 11;
            o
        })
        .find(objects::chairs::is_folded)
        .unwrap();
    assert!(SeatBearing::for_chair(&folded, s.generator_version).is_none());
}

#[test]
fn seating_lots_have_bare_and_used_rooms_with_real_mesh_contact() {
    let mut population = [0; 3];
    let mut kinds = std::collections::BTreeSet::new();
    let mut families = std::collections::BTreeSet::new();
    for layout in [
        IndoorLayout::Classroom,
        IndoorLayout::LectureHall,
        IndoorLayout::Cafe,
        IndoorLayout::Conference,
        IndoorLayout::RehearsalRoom,
    ] {
        for seed in 610..646 {
            let s = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.25).unwrap();
            validate_layout(&s).unwrap();
            let mut empty = true;
            for b in s
                .objects
                .iter()
                .filter(|o| o.kind == ObjectKind::Bag && !o.neighbor)
            {
                empty = false;
                if b.support.is_none() {
                    assert!(s.placement_clear(b, 0.));
                    population[1] += 1;
                }
                if !bags::on_seat(b) {
                    continue;
                }
                let chair = &s.objects[b.support.unwrap()];
                assert_eq!(chair.kind, ObjectKind::Chair);
                assert!(s.humans.iter().all(|p| p.chair != b.support));
                assert!(s.prop_clear(b, chair, 0.005));
                let load = objects::build_manifest_object(&s, b);
                audit::check(b, &load).unwrap();
                let body = objects::build_manifest_object(&s, chair);
                // Trace under the load against actual chair triangles. A centre
                // ray alone would miss an arm, a rolled edge or an overhang.
                let seat_from_bag =
                    chair.transform().compute_affine().inverse() * b.transform().compute_affine();
                let mut highest = f32::NEG_INFINITY;
                for x in [-0.35, 0., 0.35] {
                    for z in [-0.35, 0., 0.35] {
                        let base = seat_from_bag.transform_point3(Vec3::new(
                            b.size.x * x,
                            load.bounds().0.y,
                            b.size.z * z,
                        ));
                        let d = body
                            .parts
                            .values()
                            .flat_map(|g| {
                                g.indices.as_chunks::<3>().0.iter().filter_map(move |t| {
                                    ray_triangle(
                                        base + Vec3::Y * 0.8,
                                        Vec3::NEG_Y,
                                        t.map(|i| Vec3::from_array(g.positions[i as usize])),
                                    )
                                })
                            })
                            .min_by(f32::total_cmp)
                            .unwrap();
                        assert!((d - 0.8).abs() < 0.006, "{layout:?} {seed}/{} {d} m", b.id);
                        highest = highest.max(0.8 - d);
                    }
                }
                assert!(
                    highest >= -0.001,
                    "unsupported load {layout:?} {seed}/{}",
                    b.id
                );
                kinds.insert(format!("{:?}", bags::parameters(b).style));
                families.insert(chair.variant);
                population[2] += 1;
            }
            population[0] += usize::from(empty);
        }
    }
    assert!(population.into_iter().all(|n| n >= 10), "{population:?}");
    assert!(
        families.len() >= 3 && kinds.len() >= 3,
        "{families:?} {kinds:?}"
    );
}

#[test]
fn empty_clutter_and_earlier_manifests_never_get_a_seat_load() {
    let mut s = IndoorManifest::generate_with_clutter(
        5_020_452,
        IndoorLayout::Mixed,
        0.65,
        0,
        0.45,
        ClutterSettings {
            probability: 0.,
            ..default()
        },
    )
    .unwrap();
    assert!(s.objects.iter().all(|o| !bags::on_seat(o)));
    let n = s.objects.len();
    s.clutter = ClutterSettings {
        probability: 1.,
        minimum: 1.,
        ..default()
    };
    s.generator_version = VERSION - 1;
    s.furnish_seat_belongings(&PlacementStructure::new());
    assert_eq!(s.objects.len(), n);
    s.generator_version = VERSION;
    s.density = 0.;
    s.furnish_seat_belongings(&PlacementStructure::new());
    assert_eq!(s.objects.len(), n);
}

#[test]
fn late_floor_bags_keep_the_extinguisher_approach_clear() {
    // Keep the original room in the regression, but don't require a
    // particular break room to still have the wall space for a cabinet.
    for seed in [5_249_266, 5_249_278, 5_249_317, 5_249_345] {
        let s =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.31, 0, 0.6).unwrap();
        validate_layout(&s).unwrap();
        let fixture = s
            .objects
            .iter()
            .find(|o| o.kind == ObjectKind::FireExtinguisher);
        let bag = s
            .objects
            .iter()
            .find(|o| o.kind == ObjectKind::Bag && !o.neighbor && o.support.is_none());
        let Some((fixture, bag)) = fixture.zip(bag) else {
            continue;
        };
        assert!(equipment::services::mounted_clear(&s, fixture));
        assert!(equipment::services::clears_moved_furniture(
            &s,
            fixture,
            bag,
            bag.bounds()
        ));
        // Challenge the reservation with the same bag below the case.
        let mut blocked = bag.clone();
        let point = fixture
            .transform()
            .transform_point(Vec3::Z * (0.5 * fixture.size.z + 0.33));
        blocked.position = point.with_y(s.floor_height(point.xz()));
        assert!(blocked.bounds().1.y < fixture.bounds().0.y);
        assert!(!equipment::services::clears_moved_furniture(
            &s,
            fixture,
            &blocked,
            blocked.bounds()
        ));
        assert!(!s.place_unobstructed(&blocked, EDGE));
        return;
    }
    panic!("expected an installed extinguisher and a floor bag");
}
