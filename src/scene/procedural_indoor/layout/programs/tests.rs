use super::*;
use crate::scene::procedural_indoor::validation::{validate_geometry, validate_layout};

#[test]
fn crowded_library_aisles_retain_a_reading_desk_and_seat() {
    for seed in [79_622, 88_950, 251_360, 351_290, 391_386, 425_610] {
        for (density, people) in [(0., 0.), (0.65, 0.55), (0.95, 0.85), (1., 1.)] {
            let generate = || {
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, density, 0, people)
                    .unwrap()
            };
            let mut scene = generate();
            assert_eq!(scene.layout, IndoorLayout::Library);
            validate_layout(&scene).unwrap();
            validate_geometry(&scene).unwrap();
            assert!(scene
                .objects
                .iter()
                .any(|o| !o.neighbor && o.kind == ObjectKind::LibraryStack));
            assert!(scene.objects.iter().any(|o| {
                !o.neighbor
                    && o.kind == ObjectKind::Chair
                    && o.interaction_target
                        .is_some_and(|i| scene.objects[i].kind == ObjectKind::Desk)
            }));
            assert!(scene.assembly_diagnostics.proposed_workstations < 2_000);
            scene.complete_underfilled_activity_groups();
            assert_eq!(scene, generate());
        }
    }
}

#[test]
fn a_tight_island_keeps_its_aisle_when_the_cart_parks_on_a_return_wall() {
    let mut s =
        IndoorManifest::generate_with_humans(320987, IndoorLayout::Mixed, 0.65, 0, 0.45).unwrap();
    assert_eq!(s.layout, IndoorLayout::Kitchenette);
    let island = s
        .objects
        .iter()
        .find(|o| crate::scene::procedural_indoor::objects::kitchen::is_island(o))
        .unwrap();
    let cart = s
        .objects
        .iter()
        .find(|o| o.kind == ObjectKind::MobileCart)
        .unwrap();
    assert_eq!(cart.position.y, island.position.y);
    assert!(s.placement_clear(island, 0.90));
    validate_layout(&s).unwrap();
    validate_geometry(&s).unwrap();
    let furnished = s.clone();
    s.complete_underfilled_activity_groups();
    assert_eq!(s, furnished);
}

#[test]
fn rejected_mixed_rig_seed_has_a_furnished_primary_room() {
    for density in [0., 0.65, 1.] {
        let scene = IndoorManifest::initial_mixed_fixture(65_459_150, density, 0, 0.).unwrap();
        validate_layout(&scene).unwrap();
        validate_geometry(&scene).unwrap();
        // The primary zone may be a seated desk, standing desk, or lounge
        // depending on density. Verify a usable local activity relationship.
        let (surface, seat) = scene
            .objects
            .iter()
            .filter(|o| !o.neighbor && scene.in_primary_room(o.position, 0.))
            .find_map(|surface| {
                let seat = scene.objects.iter().find(|o| {
                    !o.neighbor
                        && scene.in_primary_room(o.position, 0.)
                        && ((surface.kind == ObjectKind::Desk
                            && o.kind == ObjectKind::Chair
                            && o.interaction_target == Some(surface.id))
                            || (surface.kind == ObjectKind::CoffeeTable
                                && o.kind == ObjectKind::Sofa
                                && surface.position.distance(o.position)
                                    < (surface.size.xz().length() + o.size.xz().length()) * 0.5
                                        + 0.8))
                });
                let standing = surface.kind == ObjectKind::Desk
                    && scene.assembly_diagnostics.accepted.iter().any(|a| {
                        a.surface == surface.id
                            && a.role == assemblies::AssemblyRole::StandingWorkstation
                    });
                (seat.is_some() || standing).then_some((surface, seat))
            })
            .expect("other partitions must not satisfy an empty primary work area");
        for o in std::iter::once(surface).chain(seat) {
            assert!(scene.placement_clear(o, 0.));
            assert!((scene.floor_height(o.position.xz()) - o.position.y).abs() < 1e-5);
        }
        if let Some(seat) = seat {
            assert!(!seating::furniture_overlap(surface, seat, 0.014));
            assert!((surface.position.y - seat.position.y).abs() < 1e-5);
        } else {
            assert!((0.94..=1.19).contains(&surface.size.y));
        }
        assert!(scene.assembly_diagnostics.proposed_workstations < 2000);
        let mut recovered = scene.clone();
        recovered.complete_empty_primary_work_area();
        assert_eq!(
            recovered, scene,
            "a complete primary group must be untouched"
        );
        let replay = IndoorManifest::initial_mixed_fixture(65_459_150, density, 0, 0.).unwrap();
        assert_eq!(scene, replay);
    }
}

#[test]
fn impossible_primary_work_area_repair_leaves_no_partial_group() {
    use crate::scene::procedural_indoor::envelope::FloorPatch;
    let mut scene = IndoorManifest::initial_mixed_fixture(65_459_150, 0.65, 0, 0.).unwrap();
    scene.objects.clear();
    scene.rug_supports.clear();
    scene.assembly_diagnostics = default();
    let (lo, hi) = scene.primary_room_bounds();
    // Every desk/chair footprint spans multiple risers. No supported pair can
    // fit, even though the primary zone's bounding rectangle is large enough.
    scene.envelope.as_mut().unwrap().floor_patches = (0..64)
        .filter(|i| i % 2 == 0)
        .map(|i| FloorPatch {
            min: Vec2::new(lo.x + (hi.x - lo.x) * i as f32 / 64., lo.y),
            max: Vec2::new(lo.x + (hi.x - lo.x) * (i + 1) as f32 / 64., hi.y),
            height: 0.12,
        })
        .collect();
    let before = scene.clone();
    for _ in 0..2 {
        scene.complete_empty_primary_work_area();
        assert_eq!(
            scene, before,
            "exhaustion must not leave furniture or receipts"
        );
    }
}

#[test]
fn constrained_activity_seed_20053_has_a_usable_primary_surface() {
    for density in [0., 0.35, 0.65, 1.] {
        for human_density in [0., 0.25, 1.] {
            let scene =
                IndoorManifest::office_regression_fixture(20_053, density, 3, human_density)
                    .unwrap();
            validate_layout(&scene)
                .unwrap_or_else(|e| panic!("density={density}, humans={human_density}: {e}"));
            validate_geometry(&scene).unwrap();
            let table = scene
                .objects
                .iter()
                .find(|o| {
                    !o.neighbor
                        && matches!(
                            o.kind,
                            ObjectKind::CoffeeTable | ObjectKind::Desk | ObjectKind::Table
                        )
                })
                .expect("a real activity surface must survive constrained placement");
            if density == 0.65 {
                // A new grammar can fit a workstation where the original
                // reported scene needed a sofa-side repair. Test the functional
                // relationship, not the old seed's exact furniture category.
                assert!(
                    scene.objects.iter().any(|o| {
                        !o.neighbor
                            && (o.position.y - table.position.y).abs() < 0.01
                            && (o.kind == ObjectKind::Chair
                                && o.interaction_target == Some(table.id)
                                || table.kind == ObjectKind::CoffeeTable
                                    && o.kind == ObjectKind::Sofa
                                    && o.position.distance(table.position) < 2.0)
                    }),
                    "the repaired surface must serve real seating"
                );
            }
            let mut recovered = scene.clone();
            recovered.complete_underfilled_activity_groups();
            assert_eq!(scene, recovered, "complete rooms must not be refurnished");
            assert_eq!(
                scene,
                IndoorManifest::office_regression_fixture(20_053, density, 3, human_density,)
                    .unwrap(),
                "repaired scenes must replay deterministically"
            );
        }
    }
}

#[test]
fn accepted_meetings_have_real_seats_and_replayable_receipts() {
    let mut meetings = 0;
    for seed in 0..64 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Conference, 0.65, 0, 0.)
                .unwrap();
        scene.validate_assemblies().unwrap();
        for group in &scene.assembly_diagnostics.accepted {
            if group.role == assemblies::AssemblyRole::Meeting {
                meetings += 1;
                assert!(
                    group.seats.len() >= (group.requested_capacity as f32 * 0.65).ceil() as usize
                );
                assert!(group.attempts <= 12);
            }
        }
        let replay =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Conference, 0.65, 0, 0.)
                .unwrap();
        assert_eq!(scene, replay);
    }
    assert!(
        meetings > 16,
        "conference activity should realize meeting assemblies: {meetings}"
    );
}

fn has_seating_for_surface(scene: &IndoorManifest, table: &IndoorObject) -> bool {
    !table.neighbor
        && matches!(
            table.kind,
            ObjectKind::Desk | ObjectKind::Table | ObjectKind::CoffeeTable
        )
        && scene.objects.iter().any(|seat| {
            if seat.neighbor || (table.position.y - seat.position.y).abs() > 0.01 {
                return false;
            }
            if seat.kind == ObjectKind::Chair {
                return seat.interaction_target == Some(table.id);
            }
            if seat.kind != ObjectKind::Sofa || table.kind != ObjectKind::CoffeeTable {
                return false;
            }
            let local = seat
                .transform()
                .compute_affine()
                .inverse()
                .transform_point3(table.position);
            local.z < -seat.size.z * 0.5
                && local.z > -seat.size.z * 0.5 - table.size.z - 1.
                && local.x.abs() < (seat.size.x + table.size.x) * 0.5
        })
}

#[test]
fn constrained_mixed_activity_room_retains_a_complete_furniture_group() {
    // The reported room used the original ten-profile office catalog.
    let scene = IndoorManifest::office_regression_fixture(43_218_880, 0.65, 3, 0.25).unwrap();
    validate_layout(&scene).unwrap();
    let table = scene
        .objects
        .iter()
        .find(|o| has_seating_for_surface(&scene, o))
        .expect("the primary activity must have a usable seat and surface");
    assert!(scene.placement_clear(table, 0.06));
    assert!(validate_geometry(&scene).unwrap().semantic_triangles[table.kind.class_name()] > 0);
    assert_eq!(
        scene,
        IndoorManifest::office_regression_fixture(43_218_880, 0.65, 3, 0.25).unwrap()
    );
}

#[test]
fn lounges_place_coffee_tables_with_reachable_seating() {
    let mut furnished = 0;
    for seed in 0..32 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Lounge, 0.65, 0, 0.).unwrap();
        if let Some(table) = scene
            .objects
            .iter()
            .find(|o| o.kind == ObjectKind::CoffeeTable && has_seating_for_surface(&scene, o))
        {
            assert!(scene.placement_clear(table, 0.0), "seed {seed}");
            if furnished == 0 {
                assert!(validate_geometry(&scene).unwrap().semantic_triangles["coffee_table"] > 0);
            }
            furnished += 1;
        }
    }
    assert!(furnished >= 3, "only {furnished} complete lounge groups");
}

#[test]
fn constrained_activity_room_supports_density_and_occupancy_variation() {
    for density in [0.0, 0.35, 0.65, 1.0] {
        for human_density in [0.0, 0.25, 1.0] {
            let scene =
                IndoorManifest::office_regression_fixture(43_218_880, density, 3, human_density)
                    .unwrap();
            validate_layout(&scene).unwrap_or_else(|e| {
                panic!("density={density}, human_density={human_density}: {e}")
            });
        }
    }
}

#[test]
fn complete_activity_rooms_are_unchanged_by_furnishing_recovery() {
    for seed in 0..16 {
        let mut scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        validate_layout(&scene).unwrap();
        // Final chair settling and rug supports can change usable space after
        // the original furnishing pass. Qualify idempotence on a fixed state,
        // without occupants whose reserved positions a new group could alter.
        scene.complete_lounge_groups();
        scene.complete_underfilled_activity_groups();
        validate_layout(&scene).unwrap();
        validate_geometry(&scene).unwrap();
        let before = scene.clone();
        scene.complete_lounge_groups();
        scene.complete_underfilled_activity_groups();
        assert!(
            scene == before,
            "seed {seed}: recovery added {:?}",
            &scene.objects[before.objects.len()..]
        );
    }
}

#[test]
fn constrained_lounge_seed_49309986_has_sufficient_primary_furniture() {
    let scene = IndoorManifest::office_regression_fixture(49_309_986, 0.65, 4, 0.25).unwrap();
    assert_eq!(scene.layout, IndoorLayout::Lounge);
    assert!(
        scene
            .objects
            .iter()
            .filter(|o| o.solid && !o.neighbor)
            .count()
            >= scene.minimum_main_objects(),
        "required={}, objects={:?}",
        scene.minimum_main_objects(),
        scene
            .objects
            .iter()
            .filter(|o| o.solid && !o.neighbor)
            .map(|o| (o.id, o.kind, o.position, o.size))
            .collect::<Vec<_>>()
    );
    validate_layout(&scene).unwrap();
    validate_geometry(&scene).unwrap();
    let mut recovered = scene.clone();
    recovered.complete_underfilled_activity_groups();
    assert_eq!(scene, recovered, "complete rooms must not be refurnished");
    assert_eq!(
        scene,
        IndoorManifest::office_regression_fixture(49_309_986, 0.65, 4, 0.25).unwrap()
    );
}

#[test]
fn constrained_lounge_seed_49309986_preserves_density_and_population_controls() {
    for density in [0., 0.35, 0.65, 1.] {
        for human_density in [0., 0.25, 1.] {
            let scene =
                IndoorManifest::office_regression_fixture(49_309_986, density, 3, human_density)
                    .unwrap();
            validate_layout(&scene)
                .unwrap_or_else(|e| panic!("density={density}, humans={human_density}: {e}"));
            validate_geometry(&scene).unwrap();
        }
    }
}

#[test]
fn constrained_library_seed_49981871_retains_sufficient_activity_furniture() {
    let scene = IndoorManifest::office_regression_fixture(49_981_871, 0.65, 0, 0.25).unwrap();
    assert_eq!(scene.layout, IndoorLayout::Library);
    validate_layout(&scene).unwrap();
    validate_geometry(&scene).unwrap();
    assert!(scene
        .objects
        .iter()
        .any(|o| !o.neighbor && matches!(o.kind, ObjectKind::Bookcase | ObjectKind::LibraryStack)));
    let mut recovered = scene.clone();
    recovered.complete_underfilled_activity_groups();
    assert_eq!(scene, recovered, "recovery must be idempotent");
    assert_eq!(
        scene,
        IndoorManifest::office_regression_fixture(49_981_871, 0.65, 0, 0.25).unwrap()
    );
}

#[test]
fn constrained_library_seed_49981871_preserves_density_population_and_camera_controls() {
    for density in [0., 0.35, 0.65, 1.] {
        for human_density in [0., 0.25, 1.] {
            let mut scene =
                IndoorManifest::office_regression_fixture(49_981_871, density, 3, human_density)
                    .unwrap();
            validate_layout(&scene)
                .unwrap_or_else(|e| panic!("density={density}, humans={human_density}: {e}"));
            validate_geometry(&scene).unwrap();
            let objects = scene.objects.clone();
            scene.resample_cameras(4, default(), 1.6).unwrap();
            assert_eq!(
                scene.objects, objects,
                "camera controls must not refurnish the room"
            );
            validate_layout(&scene).unwrap();
        }
    }
}

#[test]
fn kitchenette_65286812_and_raised_service_run_have_supported_waste_storage() {
    fn sink_floor_with_nearby_bin(scene: &IndoorManifest) -> f32 {
        let sink = scene
            .objects
            .iter()
            .find(|o| !o.neighbor && o.kind == ObjectKind::KitchenSink)
            .unwrap();
        assert!(
            scene.objects.iter().any(|o| !o.neighbor
                && o.kind == ObjectKind::TrashCan
                && (o.position.y - sink.position.y).abs() < 0.001
                && o.position.distance(sink.position) < 2.0),
            "the completed storage must serve the kitchen on its supported floor"
        );
        sink.position.y
    }

    for density in [0., 0.35, 0.65, 1.] {
        for human_density in [0., 0.25, 1.] {
            let scene = IndoorManifest::generate_with_humans(
                65_286_812,
                IndoorLayout::Mixed,
                density,
                0,
                human_density,
            )
            .unwrap();
            assert_eq!(scene.layout, IndoorLayout::Kitchenette);
            validate_layout(&scene).unwrap_or_else(|e| panic!("{density} {human_density}: {e}"));
            validate_geometry(&scene).unwrap();
            let mut replay = scene.clone();
            replay.complete_underfilled_activity_groups();
            assert_eq!(scene, replay, "accepted rooms must not be refurnished");
            if density == 0.65 {
                sink_floor_with_nearby_bin(&scene);
            }
        }
    }
    let raised =
        IndoorManifest::generate_with_humans(1983, IndoorLayout::Kitchenette, 0.65, 0, 0.).unwrap();
    validate_layout(&raised).unwrap();
    validate_geometry(&raised).unwrap();
    assert!(
        sink_floor_with_nearby_bin(&raised) > 0.1,
        "exercise a raised service run"
    );
    let a = IndoorManifest::generate(65_286_812, IndoorLayout::Mixed, 0.65, 0).unwrap();
    let b = IndoorManifest::generate(65_286_812, IndoorLayout::Mixed, 0.65, 0).unwrap();
    assert_eq!(a, b, "the repair must preserve deterministic replay");
}
