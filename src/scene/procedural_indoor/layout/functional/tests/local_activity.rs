use super::*;
use crate::scene::procedural_indoor::validation::validate_layout;

#[cfg(not(target_arch = "wasm32"))]
mod optical;

#[test]
fn side_aisles_join_the_door_to_real_seating_and_keep_the_lecture_crossing_flat() {
    use IndoorLayout::{Cafe, Cafeteria, Classroom, LectureHall, Restaurant};
    for layout in [Cafe, Cafeteria, Restaurant, Classroom, LectureHall] {
        let mut turns = 0;
        let mut ordinary = 0;
        let mut seats_on_turns = 0;
        for seed in 0..32 {
            let scene = IndoorManifest::generate(seed, layout, 0.65, 0).unwrap();
            validate_layout(&scene).unwrap_or_else(|e| panic!("{layout:?} {seed}: {e}"));
            let p = &scene.functional_programs()[0];
            let Some(route) = circulation::side_entry(&scene, p.zone, p.min, p.max, &p.parameters)
            else {
                ordinary += 1;
                continue;
            };
            turns += 1;
            seats_on_turns += p.accepted_capacity;
            assert_eq!(route.spine, p.reservations[0]);
            assert!(p.reservations.contains(&route.turn));
            let entry = if route.foot.is_some() {
                &route.turn
            } else {
                route.arrival.as_ref().unwrap_or(&route.turn)
            };
            assert!(entry.min.x < scene.door_x && scene.door_x < entry.max.x);
            assert_eq!(entry.max.y, p.max.y);
            let connects = |a: &Reservation, b: &Reservation| {
                (a.max.min(b.max) - a.min.max(b.min))
                    .cmpge(Vec2::splat(0.899))
                    .all()
            };
            let mut path = vec![entry, &route.turn];
            if let Some(foot) = &route.foot {
                path.extend([route.arrival.as_ref().unwrap(), foot]);
                for r in &path {
                    for t in [0.04, 0.25, 0.5, 0.75, 0.96] {
                        let at = r.min.lerp(r.max, t);
                        assert!(
                            scene.floor_height(at).abs() < 1e-5,
                            "{seed} raised entry at {at}"
                        );
                    }
                }
            }
            path.push(&route.spine);
            assert!(path.windows(2).all(|r| connects(r[0], r[1])));
            let columns = scene.columns();
            for r in path {
                assert!(p.reservations.contains(r));
                assert!(
                    !columns
                        .iter()
                        .any(|&(lo, hi)| hi.y > 0.001 && lo.y < 1.94 && r.overlaps(lo, hi)),
                    "{layout:?} {seed} obstructed route {r:?}"
                );
            }
        }
        assert!(
            turns > 0 && ordinary > 0 && seats_on_turns > 0,
            "{layout:?}: {turns} turns, {ordinary} straight, {seats_on_turns} stations"
        );
    }
}

#[test]
fn office_bays_offer_equipped_and_paper_desks_independent_of_camera_count() {
    let mut equipped = 0;
    let mut paper_or_empty = 0;
    for seed in 910086..910098 {
        let make = |cams| {
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Hallway, 0.65, cams, 0.25)
                .unwrap()
        };
        let scene = make(0);
        validate_layout(&scene).unwrap();
        for p in scene
            .functional_programs()
            .iter()
            .filter(|p| p.role == SpaceRole::Work)
        {
            for desk in p
                .members
                .iter()
                .map(|&id| &scene.objects[id])
                .filter(|o| o.kind == ObjectKind::Desk)
            {
                let mut has_screen = false;
                for screen in scene.objects.iter().filter(|o| {
                    o.support == Some(desk.id)
                        && matches!(o.kind, ObjectKind::Monitor | ObjectKind::Laptop)
                }) {
                    has_screen = true;
                    assert!(p.members.contains(&screen.id));
                    let chair = &scene.objects[screen.interaction_target.unwrap()];
                    assert_eq!(chair.interaction_target, Some(desk.id));
                    assert!(scene.prop_clear(screen, desk, 0.));
                }
                if has_screen {
                    equipped += 1;
                } else {
                    paper_or_empty += 1;
                }
            }
        }
        if seed == 910086 {
            let rig = make(4);
            validate_layout(&rig).unwrap();
            assert_eq!(scene.objects, rig.objects);
            assert_eq!(scene.humans, rig.humans);
        }
    }
    assert!(
        equipped > 0 && paper_or_empty > 0,
        "{equipped} / {paper_or_empty}"
    );
}

#[test]
fn arrival_aisles_serve_asymmetric_tiers_and_transverse_exhibits() {
    let mut shifts = [false; 2];
    let mut centered = false;
    let mut galleries = [false; 2];
    for seed in 0..24 {
        for layout in [IndoorLayout::LectureHall, IndoorLayout::Gallery] {
            let scene = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.).unwrap();
            validate_layout(&scene).unwrap_or_else(|e| panic!("{layout:?}/{seed}: {e}"));
            let p = &scene.functional_programs()[0];
            let aisle = &p.reservations[0];
            if layout == IndoorLayout::Gallery {
                let cross = aisle.min.x == p.min.x && aisle.max.x == p.max.x;
                galleries[usize::from(cross)] = true;
                if cross {
                    let entry = &p.reservations[1];
                    assert!(entry.min.x < scene.door_x && entry.max.x > scene.door_x);
                    assert_eq!(entry.min.y, aisle.max.y);
                    assert_eq!(entry.max.y, p.max.y);
                }
            } else {
                let axis = p.longitudinal_axis();
                if p.parameters.table_rows.lecture_tables {
                    let minimum = p
                        .parameters
                        .table_rows
                        .minimum_shared_bank_width(p.parameters.seat_pitch_metres);
                    let usable = p.max.x - p.min.x - p.parameters.aisle_metres;
                    if usable >= minimum * 2. {
                        assert!(aisle.min.x - p.min.x >= minimum - 1e-5);
                        assert!(p.max.x - aisle.max.x >= minimum - 1e-5);
                    }
                }
                let shift = axis - (p.max.x + p.min.x) * 0.5;
                centered |= shift.abs() < 1e-4;
                if shift.abs() > 0.35 {
                    shifts[usize::from(shift > 0.)] = true;
                }
                let steps = scene
                    .envelope
                    .as_ref()
                    .unwrap()
                    .step_installation
                    .as_ref()
                    .unwrap();
                assert!(steps
                    .walk_edges
                    .iter()
                    .any(|s| (s.span_m.x - aisle.min.x).abs() < 1e-4
                        && (s.span_m.y - aisle.max.x).abs() < 1e-4));
            }
        }
    }
    assert_eq!(shifts, [true; 2]);
    assert!(centered);
    assert_eq!(galleries, [true; 2]);
}

#[test]
fn suite_bay_aisles_clear_the_columns_of_the_shared_shell() {
    for seed in 0..96 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::PublicSuite, 0.65, 0, 0.)
                .unwrap();
        let shell = scene.envelope.as_ref().unwrap();
        for p in scene.functional_programs() {
            let aisle = &p.reservations[0];
            for column in &shell.pillars {
                let (lo, hi) = column.obstacle_bounds(shell, scene.room_size);
                assert!(
                    !aisle.overlaps(lo, hi),
                    "seed {seed}, {:?} aisle crosses column {:?}",
                    p.activity,
                    column.center
                );
            }
        }
    }
}

#[test]
fn cafe_laptops_belong_to_a_real_dining_place_and_respect_clear_tables() {
    use crate::scene::procedural_indoor::items::distribution::ClutterSettings;
    let mut work = 0;
    let mut dining = 0;
    for seed in 100..132 {
        for probability in [0., 1.] {
            let scene = IndoorManifest::generate_with_clutter(
                seed,
                IndoorLayout::Cafe,
                0.65,
                0,
                0.,
                ClutterSettings {
                    probability,
                    ..Default::default()
                },
            )
            .unwrap();
            validate_layout(&scene).unwrap();
            for table in scene
                .objects
                .iter()
                .filter(|o| !o.neighbor && o.kind == ObjectKind::Table)
            {
                let computer = scene
                    .objects
                    .iter()
                    .find(|o| o.kind == ObjectKind::Laptop && o.support == Some(table.id));
                if let Some(laptop) = computer {
                    assert!(probability > 0.);
                    let seat = &scene.objects[laptop.interaction_target.unwrap()];
                    assert_eq!(
                        (seat.kind, seat.interaction_target),
                        (ObjectKind::Chair, Some(table.id))
                    );
                    assert!(scene.chair_item_in_reach(laptop, seat));
                    let mut distant = seat.clone();
                    distant.position.x += 2.;
                    assert!(!scene.chair_item_in_reach(laptop, &distant));
                    let mut reversed = laptop.clone();
                    reversed.yaw += std::f32::consts::PI;
                    assert!(!scene.chair_item_in_reach(&reversed, seat));
                    assert!(scene.prop_clear(laptop, table, 0.));
                    assert!(scene
                        .functional_programs()
                        .iter()
                        .any(|p| p.members.contains(&table.id) && p.members.contains(&laptop.id)));
                    // The same operator cannot also have a meal setting.
                    assert!(!scene.objects.iter().any(|o| o.support == Some(table.id)
                        && o.kind == ObjectKind::Dishware
                        && o.interaction_target == Some(seat.id)));
                    work += 1;
                } else if probability > 0. {
                    dining += 1;
                }
            }
        }
    }
    assert!(work > 0 && dining > work);
}

#[test]
fn finish_lots_preserve_local_sets_and_separate_neighboring_seed_ranges() {
    let mut lots = std::collections::BTreeSet::new();
    let mut matching_objects = 0;
    for seed in [910086, 910087, 910088, 1899036, 1899037] {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Hallway, 0.65, 0, 0.).unwrap();
        for program in scene.functional_programs() {
            let lot = program.parameters.finish_lot.unwrap();
            assert!(lots.insert(lot), "{seed} zone {}", program.zone);
            assert_eq!(
                ProgramParameters::sample(seed, program.zone, 0.1).finish_lot,
                Some(lot)
            );
            matching_objects += program
                .members
                .iter()
                .filter(|&&i| scene.objects[i].finish_seed == Some(lot))
                .count();
        }
    }
    assert!(matching_objects > 5);
}
