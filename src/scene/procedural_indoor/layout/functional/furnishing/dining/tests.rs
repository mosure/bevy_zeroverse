use super::*;
use crate::scene::procedural_indoor::{objects, validation};
use std::collections::BTreeSet;

#[test]
fn tight_service_queues_retain_two_real_dining_stations() {
    for seed in [134_538, 277_120] {
        for density in [0., 0.65, 0.95, 1.] {
            let room =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, density, 0, 0.55)
                    .unwrap();
            let p = &room.functional_programs()[0];
            assert_eq!(p.activity, IndoorLayout::Cafe);
            assert!(p.accepted_capacity >= 2, "seed {seed} at {density}");
            if density == 0.65 {
                let seats: Vec<_> = p
                    .members
                    .iter()
                    .map(|&id| &room.objects[id])
                    .filter(|o| o.kind == ObjectKind::Chair)
                    .collect();
                assert_eq!(seats.len(), 2);
                let table = seats[0].interaction_target.unwrap();
                assert_eq!(seats[1].interaction_target, Some(table));
                assert_eq!(room.objects[table].kind, ObjectKind::Table);
            }
            validation::validate_layout(&room).unwrap();
            validation::validate_geometry(&room).unwrap();
        }
    }
}

#[test]
fn dining_station_recovery_preserves_side_level_and_locality() {
    let mut table = objects::audit::fixture(ObjectKind::Table, 0);
    table.position = Vec3::new(2., 0.8, -3.);
    table.yaw = 1.17;
    let station = Vec2::new(0.25, 1.10);
    let mut seat = objects::audit::fixture(ObjectKind::Chair, 0);
    for (offset, accepted) in [
        (Vec3::new(0.25, 0., 1.10), true),
        (Vec3::new(0.40, 0., 1.20), true),
        (Vec3::new(0.25, 0., -1.10), false),
        (Vec3::new(0.80, 0., 1.10), false),
        (Vec3::new(0.25, 0.05, 1.10), false),
    ] {
        seat.position = table.transform().transform_point(offset);
        assert_eq!(station_clear(&table, &seat, station), accepted);
    }
}

#[test]
fn dining_seats_cover_ends_counts_and_both_bench_sides_without_clipping() {
    let mut counts = BTreeSet::new();
    let mut tables_with_end_seats = 0;
    let mut tables_with_side_seats = 0;
    let mut benches = [0; 2];
    for layout in [IndoorLayout::Cafe, IndoorLayout::Cafeteria] {
        for seed in 0..32 {
            let density = [0., 0.35, 0.65, 1.][seed as usize % 4];
            let humans = if seed % 4 == 0 { 0.8 } else { 0. };
            let scene = IndoorManifest::generate_with_humans(seed, layout, density, 0, humans)
                .unwrap_or_else(|e| panic!("{layout:?}/{seed}: {e}"));
            scene.validate_public_programs().unwrap();
            validation::validate_layout(&scene).unwrap();
            // Bench fronts on opposing sides face in opposite directions. The
            // separate wall bench is perpendicular to the table collection.
            let collection_yaw = scene.functional_programs()[0]
                .parameters
                .group_rotation_radians;
            for bench in scene
                .objects
                .iter()
                .filter(|o| !o.neighbor && o.kind == ObjectKind::Banquette)
            {
                let direction = (bench.yaw - collection_yaw).cos();
                if direction.abs() > 0.8 {
                    benches[usize::from(direction < 0.)] += 1;
                }
            }
            for table in scene.objects.iter().filter(|o| {
                !o.neighbor
                    && o.kind == ObjectKind::Table
                    && o.variant != objects::tables::SHARED_ROW_VARIANT
            }) {
                let inv = table.transform().compute_affine().inverse();
                let mut seats = 0;
                let mut has_end = false;
                let mut has_side = false;
                for seat in scene.objects.iter().filter(|o| {
                    o.interaction_target == Some(table.id) && o.kind == ObjectKind::Chair
                }) {
                    assert!(
                        scene.placement_clear(seat, 0.008),
                        "{layout:?}/{seed}/{}",
                        seat.id
                    );
                    assert!((seat.position.y - table.position.y).abs() < 0.015);
                    let local = inv.transform_point3(seat.position);
                    seats += 1;
                    let normalized = local / table.size;
                    has_end |= normalized.x.abs() > normalized.z.abs();
                    has_side |= normalized.x.abs() <= normalized.z.abs();
                    let facing = inv
                        .transform_vector3(seat.transform().rotation * -Vec3::Z)
                        .xz();
                    assert!(
                        facing.dot(-local.xz().normalize()) > 0.25,
                        "{layout:?}/{seed}/{}: chair faces away from table",
                        seat.id
                    );
                    let mesh = objects::build_object(seat);
                    objects::audit::check(seat, &mesh).unwrap();
                }
                counts.insert(seats);
                tables_with_end_seats += usize::from(has_end);
                tables_with_side_seats += usize::from(has_side);
            }
            if seed < 3 {
                validation::validate_geometry(&scene).unwrap();
                assert_eq!(
                    scene,
                    IndoorManifest::generate_with_humans(seed, layout, density, 0, humans).unwrap()
                );
                let decoded: IndoorManifest =
                    serde_json::from_slice(&serde_json::to_vec(&scene).unwrap()).unwrap();
                assert_eq!(scene, decoded);
            }
        }
    }
    eprintln!("dining counts={counts:?}; end tables={tables_with_end_seats}; long-side tables={tables_with_side_seats}; bench sides={benches:?}");
    assert!(counts.contains(&2) && counts.iter().any(|&n| n >= 3));
    assert!(tables_with_end_seats >= 15 && tables_with_side_seats >= 15);
    assert!(
        benches.into_iter().all(|n| n >= 4),
        "bench placement must not prefer a fixed side"
    );
}

#[test]
fn dining_groups_follow_the_actual_service_frontage_and_cross_aisle() {
    let scene = IndoorManifest::generate_with_humans(9, IndoorLayout::Cafe, 0.65, 0, 0.).unwrap();
    let mut p = scene.functional_programs()[0].clone();
    p.min = Vec2::new(-7.0, -6.0);
    p.max = Vec2::new(9.0, 8.0);
    let route = |role, min, max| Reservation { role, min, max };
    // The order and positions differ from a centred standalone café.
    p.reservations = vec![
        route(
            ReservationRole::Queue,
            Vec2::new(-5., -4.),
            Vec2::new(-2., -1.),
        ),
        route(ReservationRole::Circulation, Vec2::new(-7., 6.4), p.max),
        route(
            ReservationRole::Circulation,
            Vec2::new(-0.4, -3.),
            Vec2::new(1.2, 8.),
        ),
    ];
    let mut counter = objects::audit::fixture(ObjectKind::ServiceCounter, 2);
    counter.position = Vec3::new(3., 0., -4.5);
    counter.size = Vec3::new(2.8, 1., 1.);
    counter.yaw = 0.;
    let bounds = bays::dining_bays(&p, std::slice::from_ref(&counter)).unwrap();
    assert_eq!(bounds[0], Rect::new(-7., -1., -0.4, 6.4));
    assert_eq!(bounds[1], Rect::new(1.2, -4., 9., 6.4));
    let mut across = [false; 3];
    let mut headings = [0; 2];
    let mut benches = [0; 2];
    let mut both_banks = 0;
    let mut table_counts = BTreeSet::new();
    for seed in 0..96 {
        let plan = bays::DiningPlan::sample(&p, std::slice::from_ref(&counter), seed, false);
        let mut matched_rows = [Vec::new(), Vec::new()];
        assert!(!plan.tables.is_empty() && plan.tables.len() <= 32);
        for site in &plan.tables {
            let side = usize::from(site.position.x > 0.);
            let bay = bounds[side];
            let uv = (site.position.xz() - bay.min) / bay.size();
            assert!(uv.cmpgt(Vec2::ZERO).all() && uv.cmplt(Vec2::ONE).all());
            across[(uv.x * 3.) as usize] = true;
            headings[usize::from(site.yaw.sin().abs() > 0.8)] += 1;
            matched_rows[side].push(site.position.z);
        }
        table_counts.insert(plan.tables.len());
        if matched_rows.iter().all(|v| !v.is_empty()) {
            both_banks += 1;
            assert!(matched_rows[0]
                .iter()
                .any(|z| matched_rows[1].iter().all(|w| (z - w).abs() > 0.001)));
        }
        let bench = plan.perimeter_bench.unwrap();
        let side = usize::from(bench.position.x > 0.);
        let footprint = Vec2::new(bench.size.z, bench.size.x) * 0.5;
        assert!(bounds[side].contains(bench.position.xz() - footprint));
        assert!(bounds[side].contains(bench.position.xz() + footprint));
        // Banquette local +Z faces away from its backrest, into the room.
        assert!(bench.yaw.sin() * bench.position.x < 0.);
        benches[side] += 1;
    }
    assert!(both_banks > 60 && table_counts.len() >= 4);
    assert!(across.into_iter().all(|v| v));
    assert!(headings.into_iter().all(|n| n > 50));
    assert!(benches.into_iter().all(|n| n > 20));
    // A cross aisle that consumes both banks must produce no forced stations.
    p.reservations[1].min.y = p.min.y;
    let empty = bays::DiningPlan::sample(&p, &[counter], 0, false);
    assert!(empty.tables.is_empty() && empty.perimeter_bench.is_none());
}

#[test]
fn dining_linen_venues_keep_stock_and_real_seat_and_dish_supports() {
    let mut covered_tables = 0;
    let mut supported_items = 0;
    for (profile, rooms) in [
        (IndoorLayout::Restaurant, 12),
        (IndoorLayout::Cafe, 12),
        (IndoorLayout::Cafeteria, 3),
    ] {
        for seed in 55100..55100 + rooms {
            let scene = IndoorManifest::generate_with_humans(seed, profile, 0.65, 3, 0.25).unwrap();
            let program = &scene.functional_programs()[0];
            let mut stock = None;
            for table in program.members.iter().map(|&i| &scene.objects[i]) {
                let Some(cloth) = tables::dining_linen(table) else {
                    continue;
                };
                assert_ne!(profile, IndoorLayout::Cafeteria);
                assert_eq!(*stock.get_or_insert(cloth.weave), cloth.weave);
                covered_tables += 1;
                for o in scene.objects.iter().filter(|o| o.support == Some(table.id)) {
                    // A laptop cord can run over the edge to an outlet below
                    // the linen. Its path, endpoints and radius define contact.
                    if o.kind == ObjectKind::Cable {
                        assert!(scene.prop_clear(o, table, 0.012), "{seed} cable {}", o.id);
                        continue;
                    }
                    assert!(
                        (o.position.y - table.position.y - table.size.y).abs() < 0.002,
                        "{seed} {:?}",
                        o.kind
                    );
                    supported_items += 1;
                }
            }
            validation::validate_layout(&scene).unwrap();
        }
    }
    assert!(covered_tables > 0 && supported_items > 0);
}

#[test]
fn hot_service_admits_accessible_counters_and_rejects_reversed_installations() {
    let mut installed = 0;
    let mut left = 0;
    let mut right = 0;
    for seed in 72300..72348 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Cafeteria, 0.65, 0, 0.)
                .unwrap();
        scene.validate_public_programs().unwrap();
        for station in scene
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::HotFoodWell)
        {
            let counter = &scene.objects[station.support.unwrap()];
            assert!(scene.functional_programs()[0].members.contains(&station.id));
            assert!(scene.hot_food_access(station, counter));
            assert!(scene
                .objects
                .iter()
                .any(|o| o.kind == ObjectKind::DrinkDispenser && o.support == station.support));
            let mut plate = objects::audit::fixture(ObjectKind::Dishware, 9);
            plate.id = scene.objects.len();
            plate.size = Vec3::new(0.05, 0.01, 0.05);
            plate.position = station.position
                + station.transform().rotation * Vec3::Z * (station.size.z * 0.5 + 0.058);
            plate.support = station.support;
            plate.yaw = station.yaw;
            assert!(
                !scene.prop_clear(&plate, counter, 0.004),
                "reserved handoff must stay clear"
            );
            let mut invalid = station.clone();
            invalid.yaw += PI;
            assert!(!scene.hot_food_access(&invalid, counter));
            invalid = station.clone();
            invalid.position = counter.position;
            assert!(!scene.hot_food_access(&invalid, counter));
            let angle = station.yaw - counter.yaw;
            left += usize::from(angle < -0.02);
            right += usize::from(angle > 0.02);
            installed += 1;
        }
    }
    assert!(
        (8..48).contains(&installed) && left >= 2 && right >= 2,
        "installed={installed} left={left} right={right}"
    );
}

#[test]
fn service_fronts_keep_both_sides_clear_and_follow_the_installed_yaw() {
    let mut counts = [[0usize; 4]; 2];
    let mut setbacks = BTreeSet::new();
    let mut orders = [[0usize; 2]; 2];
    let mut queues = 0;
    for (k, layout) in [IndoorLayout::Cafe, IndoorLayout::Cafeteria]
        .into_iter()
        .enumerate()
    {
        for i in 0..48 {
            let seed = 487000 + 4 * i + k as u64;
            let density = [0.15, 0.45, 0.75, 1.][i as usize % 4];
            let scene = IndoorManifest::generate_with_humans(seed, layout, density, 0, 0.).unwrap();
            let program = &scene.functional_programs()[0];
            let object = |kind| {
                program
                    .members
                    .iter()
                    .map(|&id| &scene.objects[id])
                    .find(|o| o.kind == kind)
                    .unwrap()
            };
            let counter = object(ObjectKind::ServiceCounter);
            let other = object(if k == 0 {
                ObjectKind::DisplayCase
            } else {
                ObjectKind::TrayReturn
            });
            let to_local = counter.transform().compute_affine().inverse();
            let side = to_local.transform_point3(other.position).x;
            orders[k][usize::from(side > 0.)] += 1;
            let angle = (counter.yaw / FRAC_PI_2).round() as i32;
            counts[k][angle.rem_euclid(4) as usize] += 1;
            let wall = if angle == 1 {
                program.min.x - counter.bounds().0.x
            } else if angle == -1 {
                counter.bounds().1.x - program.max.x
            } else if angle == 0 {
                program.min.y - counter.bounds().0.z
            } else {
                counter.bounds().1.z - program.max.y
            };
            setbacks.insert((-wall * 100.).round() as i32);
            // Check the manifest in fixture space independently of the
            // world-space bounds used by placement and validation.
            for o in [counter, other] {
                let local = o.transform().compute_affine().inverse();
                for sign in [-1., 1.] {
                    if sign < 0. && o.kind == ObjectKind::TrayReturn {
                        continue;
                    }
                    let role = if sign > 0. {
                        ReservationRole::Browsing
                    } else {
                        ReservationRole::StaffAccess
                    };
                    let front = o.size.z * 0.5;
                    let inside = |r: &Reservation, x: f32, z: f32| {
                        let at = o
                            .transform()
                            .transform_point(Vec3::new(x, 0., sign * (front + z)))
                            .xz();
                        at.cmpge(r.min - 0.001).all() && at.cmple(r.max + 0.001).all()
                    };
                    assert!(
                        program.reservations.iter().any(|r| r.role == role
                            && inside(r, -o.size.x * 0.49, 0.075)
                            && inside(r, o.size.x * 0.49, 0.90)),
                        "{seed} {:?} {role:?}",
                        o.kind
                    );
                }
                for q in program
                    .reservations
                    .iter()
                    .filter(|r| r.role == ReservationRole::Queue && o.id == counter.id)
                {
                    let center = (q.min + q.max) * 0.5;
                    let c = local.transform_point3(Vec3::new(center.x, 0., center.y));
                    assert!(
                        c.x.abs() < counter.size.x * 0.5
                            && (0.43..0.65).contains(&(c.z - counter.size.z * 0.5))
                    );
                    assert!(program
                        .reservations
                        .iter()
                        .filter(|r| r.role == ReservationRole::Circulation)
                        .all(|r| !r.overlaps(q.min.extend(0.).xzy(), q.max.extend(2.).xzy())));
                    queues += 1;
                }
            }
            scene.validate_public_programs().unwrap();
            if i % 16 == 0 {
                let again =
                    IndoorManifest::generate_with_humans(seed, layout, density, 0, 0.).unwrap();
                assert_eq!(
                    serde_json::to_vec(&scene).unwrap(),
                    serde_json::to_vec(&again).unwrap()
                );
            }
        }
    }
    eprintln!(
        "installed facings {counts:?}, orders {orders:?}, {} setbacks, {queues} queues",
        setbacks.len()
    );
    assert!(counts.iter().flatten().all(|&n| n >= 3));
    assert!(orders.iter().flatten().all(|&n| n >= 9));
    assert!(setbacks.len() >= 20 && queues >= 35);
}

#[test]
fn cafeteria_reuses_the_shared_row_and_walks_when_adding_smaller_tables() {
    fn furnished(version: u32) -> IndoorManifest {
        // Isolate the installed furniture. The number of seats changes
        // attendance, and each occupant can turn or pull out their chair.
        let room =
            IndoorManifest::furnished_fixture(version, 7_800_009, IndoorLayout::Mixed, 0.65, 0.)
                .unwrap();
        validation::validate_layout_for_generator(&room, version).unwrap();
        room.validate_public_programs().unwrap();
        room
    }
    fn paths(room: &IndoorManifest) -> Vec<&Reservation> {
        // Screens and their viewing areas are installed after tables.
        room.functional_programs()[0]
            .reservations
            .iter()
            .filter(|r| r.role != ReservationRole::Viewing)
            .collect()
    }
    fn row(room: &IndoorManifest) -> Vec<&IndoorObject> {
        let table = room
            .objects
            .iter()
            .find(|o| o.kind == ObjectKind::Table && o.variant == tables::SHARED_ROW_VARIANT)
            .unwrap();
        room.objects
            .iter()
            .filter(|o| {
                o.id == table.id
                    || (o.kind == ObjectKind::Chair && o.interaction_target == Some(table.id))
            })
            .collect()
    }
    let original = furnished(MIXED_SEATING_VERSION - 1);
    let mixed = furnished(MIXED_SEATING_VERSION);
    assert_eq!(original.functional_programs()[0].accepted_capacity, 9);
    assert_eq!(mixed.functional_programs()[0].accepted_capacity, 20);
    assert_eq!(row(&original).len(), 10);
    assert_eq!(row(&original), row(&mixed));
    assert!(!paths(&original).is_empty());
    assert_eq!(paths(&original), paths(&mixed));
    assert_eq!(mixed.objects, furnished(MIXED_SEATING_VERSION).objects);
}

#[test]
fn cafeteria_row_seats_can_be_occupied_and_the_staff_can_round_the_counter() {
    let room =
        IndoorManifest::generate_with_humans(37, IndoorLayout::Cafeteria, 0.65, 0, 0.25).unwrap();
    let p = &room.functional_programs()[0];
    assert!(p.parameters.table_rows.cafeteria_rows);
    let objects = || p.members.iter().map(|&id| &room.objects[id]);
    let mut row_seats = 0;
    let mut occupied = [0; 2];
    for chair in objects().filter(|o| o.kind == ObjectKind::Chair) {
        let table = &room.objects[chair.interaction_target.unwrap()];
        assert_eq!(table.kind, ObjectKind::Table);
        let row = table.variant == tables::SHARED_ROW_VARIANT;
        if room
            .humans
            .iter()
            .any(|h| h.pose.seated() && h.chair == Some(chair.id))
        {
            occupied[usize::from(row)] += 1;
        }
        if !row {
            continue;
        }
        assert_ne!(chair.variant, 11);
        assert!(chairs::supports_upright_occupant(chair));
        row_seats += 1;
    }
    assert!(row_seats >= 10 && occupied[1] >= 10 && occupied[0] > 0);
    let counter = objects()
        .find(|o| o.kind == ObjectKind::ServiceCounter)
        .unwrap();
    let to_world = counter.transform();
    let connects = [-1., 1.].into_iter().any(|side| {
        let x = side * (counter.size.x * 0.5 + 0.41);
        p.reservations.iter().any(|r| {
            r.role == ReservationRole::EquipmentAccess
                && [-1., 1.].into_iter().all(|sign| {
                    let pt = to_world
                        .transform_point(Vec3::new(x, 0., sign * (counter.size.z * 0.5 + 0.5)))
                        .xz();
                    (pt - 0.32).cmpge(r.min).all() && (pt + 0.32).cmple(r.max).all()
                })
        })
    });
    assert!(connects);
}

#[test]
fn validation_rejects_detached_service_access() {
    let scene =
        IndoorManifest::generate_with_humans(487001, IndoorLayout::Cafeteria, 0.15, 0, 0.).unwrap();
    for role in [
        ReservationRole::StaffAccess,
        ReservationRole::Browsing,
        ReservationRole::Queue,
    ] {
        let mut changed = scene.clone();
        let p = &mut changed.assembly_diagnostics.programs[0];
        let route = p.reservations.iter_mut().find(|r| r.role == role).unwrap();
        route.min.x += 0.15;
        route.max.x += 0.15;
        if role == ReservationRole::Queue {
            route.max.x += 2.;
        }
        assert!(changed.validate_public_programs().is_err(), "{role:?}");
    }
}

#[test]
fn tables_and_signs_leave_the_crossing_to_a_side_counter_open() {
    // A side station can be several metres from the central aisle. Protect
    // the passage around the stub of the counter even after seats and
    // interaction props have been placed.
    for (seed, layout, density, people) in [
        (487620, IndoorLayout::Cafe, 1., 0.5),
        (488017, IndoorLayout::Cafeteria, 0.75, 1.),
        (487041, IndoorLayout::Cafeteria, 0.75, 0.5),
    ] {
        let scene = IndoorManifest::generate_with_humans(seed, layout, density, 0, people).unwrap();
        scene.validate_public_programs().unwrap();
        validation::validate_layout(&scene).unwrap();
        validation::validate_geometry(&scene).unwrap();
        let p = &scene.functional_programs()[0];
        let aisle = p.dining_aisle().unwrap();
        let counter = p
            .members
            .iter()
            .map(|&i| &scene.objects[i])
            .find(|o| o.kind == ObjectKind::ServiceCounter)
            .unwrap();
        let front = guest_access(layout, counter).unwrap();
        assert_eq!(Front::of(counter).depth, 0);
        let links = || {
            p.reservations
                .iter()
                .filter(|r| r.role == ReservationRole::EquipmentAccess)
        };
        let turn = links()
            .find(|r| {
                (r.max.x - r.min.x) > 2.
                    && ((r.min.y - front.max.y).abs() < 0.001
                        || (r.max.y - front.min.y).abs() < 0.001)
            })
            .unwrap();
        let overlap = |a: f32, b: f32, c: f32, d: f32| b.min(d) - a.max(c);
        let crossing = links().any(|r| {
            let touches = |other: &Reservation| {
                overlap(r.min.x, r.max.x, other.min.x, other.max.x) >= -0.001
                    && overlap(r.min.y, r.max.y, other.min.y, other.max.y) >= 0.759
            };
            touches(aisle) && (touches(turn) || touches(&front))
        });
        assert!(crossing, "{seed}: disconnected service line");
        let other = p
            .reservations
            .iter()
            .find(|r| r.role == ReservationRole::Browsing && **r != front)
            .unwrap();
        let lo = other.max.y.min(front.max.y);
        let hi = other.min.y.max(front.min.y);
        assert!(
            hi > lo
                && links().any(|r| (r.min.y - lo).abs() < 0.001
                    && (r.max.y - hi).abs() < 0.001
                    && r.max.x - r.min.x >= 0.759),
            "{seed}: gap between service positions left open to furniture"
        );
    }
}

#[test]
fn pastry_cases_leave_the_rear_handles_accessible() {
    // These bays used to admit furniture behind the glazing on the staff
    // side. Cover both standalone cafés and a café inside a public suite.
    for seed in [487_060u64, 487_300, 487_552, 487_624, 487_887] {
        let i = (seed - 487_000) as usize;
        let layout = if i.is_multiple_of(4) {
            IndoorLayout::Cafe
        } else {
            IndoorLayout::PublicSuite
        };
        let density = [0.15, 0.45, 0.75, 1.][i / 4 % 4];
        let mut room = IndoorManifest::generate_with_humans(seed, layout, density, 0, 0.).unwrap();
        let (index, bay) = room
            .functional_programs()
            .iter()
            .enumerate()
            .find(|(_, p)| p.activity == IndoorLayout::Cafe)
            .unwrap();
        let case = bay
            .members
            .iter()
            .map(|&id| &room.objects[id])
            .find(|o| o.kind == ObjectKind::DisplayCase)
            .unwrap();
        if seed == 487_624 {
            // The aisle here is wide enough for a side-facing pair. Forcing
            // the full counter setback on the pastry case sealed both ends.
            let counter = bay
                .members
                .iter()
                .map(|&id| &room.objects[id])
                .find(|o| o.kind == ObjectKind::ServiceCounter)
                .unwrap();
            assert!(room.staff_turn(index, counter, &room.columns()).is_some());
        }
        let rear = staff_access(case);
        assert!(
            room.clear_front(bay, &rear, case.position.y, &room.columns()),
            "case rear in {seed}"
        );
        let placement = bay.reservations.iter().position(|r| *r == rear).unwrap();
        room.assembly_diagnostics.programs[index]
            .reservations
            .remove(placement);
        let validate =
            |scene: &IndoorManifest| line::validate(scene, &scene.functional_programs()[index]);
        assert!(validate(&room).is_err(), "{seed}");
        room.generator_version = 485;
        validate(&room).unwrap();
    }
}

#[test]
fn compact_suite_cafe_keeps_its_case_and_both_working_lanes() {
    // Moving the bar past the return gives both fixtures their full
    // width. The narrower bay still needs the compact service line.
    let mut room =
        IndoorManifest::generate_with_humans(695, IndoorLayout::Mixed, 0., 4, 1.).unwrap();
    check_cafe_pair(&room, false);
    validation::validate_layout(&room).unwrap();
    assert_eq!(
        room,
        IndoorManifest::generate_with_humans(695, IndoorLayout::Mixed, 0., 4, 1.).unwrap()
    );

    // Refit just the anchors within the original working rectangle.
    // Test the same counter stock, display and access constraints.
    room.objects.clear();
    room.humans.clear();
    room.assembly_diagnostics.programs.clear();
    room.generator_version = 509;
    room.furnish_public_anchors();
    check_cafe_pair(&room, true);
}

fn check_cafe_pair(room: &IndoorManifest, fitted: bool) {
    let (index, bay) = room
        .functional_programs()
        .iter()
        .enumerate()
        .find(|(_, p)| p.activity == IndoorLayout::Cafe)
        .unwrap();
    let members = |kind| {
        bay.members
            .iter()
            .map(|&i| &room.objects[i])
            .filter(move |o| o.kind == kind)
    };
    let [counter, case] = [ObjectKind::ServiceCounter, ObjectKind::DisplayCase].map(|kind| {
        assert_eq!(members(kind).count(), 1);
        members(kind).next().unwrap()
    });
    assert_eq!(counter.yaw, case.yaw);
    assert!((1.45..=3.).contains(&counter.size.x) && (0.80..=1.95).contains(&case.size.x));
    if fitted {
        assert!(counter.size.x < bay.parameters.service_length_metres);
    } else {
        assert_eq!(counter.size.x, bay.parameters.service_length_metres);
    }
    let columns = room.columns();
    for o in [counter, case] {
        for path in [staff_access(o), guest_access(bay.activity, o).unwrap()] {
            assert!(bay.reservations.contains(&path));
            assert!(room.clear_front(bay, &path, o.position.y, &columns));
        }
    }
    assert!(room.staff_turn(index, counter, &columns).is_some());
    line::validate(room, bay).unwrap();
}
