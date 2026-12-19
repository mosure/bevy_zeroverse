use super::*;
use crate::scene::procedural_indoor::{
    objects::{literature, tables},
    validation::validate_layout,
};

#[test]
fn classroom_groups_share_worktops_and_keep_writing_places_out_of_the_aisle() {
    let (mut paired, mut single, mut hybrid, mut rows, mut props) = (0, 0, 0, 0, 0);
    let mut open_books = 0;
    for seed in 0..96 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Classroom, 0.65, 0, 0.25)
                .unwrap();
        validate_layout(&scene).unwrap();
        let p = scene
            .functional_programs()
            .iter()
            .find(|p| p.activity == IndoorLayout::Classroom)
            .unwrap();
        let zone = || p.members.iter().map(|&i| &scene.objects[i]);
        let tables: Vec<_> = zone()
            .filter(|o| tables::classroom_table(o).is_some())
            .collect();
        rows += usize::from(tables.is_empty());
        hybrid += usize::from(
            !tables.is_empty()
                && zone().any(|o| {
                    o.kind == ObjectKind::Desk || (o.kind == ObjectKind::Chair && o.variant == 10)
                }),
        );
        let aisle = &p.reservations[0];
        for &table in &tables {
            let mate = tables
                .iter()
                .copied()
                .find(|t| tables::classroom_mates(table, t));
            let chairs: Vec<_> = zone()
                .filter(|o| o.kind == ObjectKind::Chair && o.interaction_target == Some(table.id))
                .collect();
            if let Some(other) = mate {
                assert!(!chairs.is_empty());
                assert_eq!(table.size, other.size);
                paired += usize::from(table.id < other.id);
            } else {
                assert!(chairs.len() >= 2);
                single += 1;
            }
            for &o in chairs.iter().chain([&table]) {
                let (a, b) = o.bounds();
                assert!(b.x <= aisle.min.x || a.x >= aisle.max.x);
                assert!(a.z >= p.min.y + 2.64);
            }
            for chair in chairs {
                let direction = (table.position - chair.position).with_y(0.).normalize();
                let forward = Quat::from_rotation_y(chair.yaw) * Vec3::NEG_Z;
                assert!(direction.dot(forward) > 0.75);
            }
            for piece in scene.objects.iter().filter(|o| o.support == Some(table.id)) {
                // A student's computer can have a routed power lead. It belongs
                // to the device and the wire may leave the top on the way to power.
                if piece.kind == ObjectKind::Cable {
                    assert_eq!(
                        scene.objects[piece.interaction_target.unwrap()].kind,
                        ObjectKind::Laptop
                    );
                    assert!(scene.prop_clear(piece, table, 0.));
                    continue;
                }
                assert!(scene.prop_clear(piece, table, 0.));
                assert!((piece.position.y - table.position.y - table.size.y).abs() < 0.004);
                if piece.kind == ObjectKind::TableMicrophoneArray {
                    assert!(scene.clutter.active(table.seed));
                    continue;
                }
                assert!(
                    matches!(
                        piece.kind,
                        ObjectKind::Notebook
                            | ObjectKind::Notepad
                            | ObjectKind::Pencil
                            | ObjectKind::PenHolder
                            | ObjectKind::Books
                            | ObjectKind::Phone
                            | ObjectKind::WaterBottle
                            | ObjectKind::Laptop
                    ),
                    "unexpected student desk item {:?} in seed {seed}",
                    piece.kind
                );
                assert!(p.members.contains(&piece.id));
                if matches!(
                    piece.kind,
                    ObjectKind::Notebook | ObjectKind::Notepad | ObjectKind::Laptop
                ) {
                    let seat = &scene.objects[piece.interaction_target.unwrap()];
                    assert_eq!(seat.kind, ObjectKind::Chair);
                    assert_eq!(seat.interaction_target, Some(table.id));
                    assert!(
                        scene.chair_item_in_reach(piece, seat),
                        "seed {seed}, {:?} on table {}",
                        piece.kind,
                        table.id
                    );
                    if piece.kind == ObjectKind::Notebook {
                        let book = literature::parameters(piece);
                        if book.opened {
                            let spread = literature::spread::Spread::new(piece, &book);
                            let down = spread.leaf(&book, false, 0.5, 1.).0
                                - spread.leaf(&book, false, 0.5, 0.).0;
                            // Measure the page's printed direction, including its slope and opening.
                            let toward =
                                Quat::from_rotation_y(piece.yaw - seat.yaw) * down.normalize();
                            assert!(
                                toward.z > 0.72,
                                "seed {seed} page {:?} faces away from seat {}",
                                piece.id,
                                seat.id
                            );
                            open_books += 1;
                        }
                    }
                }
                assert!(
                    piece.finish_seed.is_none(),
                    "student belongings inherited furniture stock"
                );
                props += 1;
            }
        }
    }
    assert!(
        paired > 4 && single > 4 && hybrid > 4 && rows > 4 && props > 4 && open_books > 4,
        "paired={paired} single={single} hybrid={hybrid} rows={rows} props={props} open_books={open_books}"
    );
}

#[test]
fn classroom_groups_follow_density_and_leave_clear_tables_when_clutter_is_off() {
    use crate::scene::procedural_indoor::items::distribution::ClutterSettings;
    let mut seats = [0; 2];
    for (cohort, density) in [0.15, 0.95].into_iter().enumerate() {
        for seed in 0..64 {
            let room = IndoorManifest::generate_with_clutter(
                seed,
                IndoorLayout::Classroom,
                density,
                0,
                0.,
                ClutterSettings {
                    probability: 0.,
                    ..Default::default()
                },
            )
            .unwrap();
            for table in room
                .objects
                .iter()
                .filter(|o| tables::classroom_table(o).is_some())
            {
                seats[cohort] += room
                    .objects
                    .iter()
                    .filter(|o| {
                        o.kind == ObjectKind::Chair && o.interaction_target == Some(table.id)
                    })
                    .count();
                assert!(!room.objects.iter().any(|o| o.support == Some(table.id)));
            }
        }
    }
    assert!(
        seats[0] > 0 && seats[1] > seats[0],
        "low/high density seats {seats:?}"
    );
}

#[test]
fn writing_stations_keep_their_working_edge_and_leave_a_teaching_area() {
    let (mut single, mut double, mut with_tablet, mut with_groups) = (0, 0, 0, 0);
    let (mut large, mut fitted, mut modest) = (0, 0, 0);
    let mut families = std::collections::BTreeSet::new();
    let (mut mixed, mut matching) = (0, 0);
    for seed in 5042001..5042129 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Classroom, 0.65, 0, 0.45)
                .unwrap();
        validate_layout(&scene).unwrap();
        for p in scene
            .functional_programs()
            .iter()
            .filter(|p| p.activity == IndoorLayout::Classroom)
        {
            let objects = || p.members.iter().map(|&id| &scene.objects[id]);
            let aisle = &p.reservations[0];
            let front = p.min.y + CLASSROOM_FRONT_M;
            let mut frames = std::collections::BTreeSet::new();
            let mut n = 0;
            let mut tablet = false;
            let mut desks = false;
            for o in objects() {
                match o.kind {
                    ObjectKind::Desk => {
                        desks = true;
                        let seats = objects().filter(|s| {
                            s.kind == ObjectKind::Chair && s.interaction_target == Some(o.id)
                        });
                        // A chair can be centred yet turned away from its
                        // desk. Follow the seated person's forward ray until
                        // it crosses the near edge of their own station.
                        let mut positions = Vec::new();
                        for seat in seats {
                            let relative =
                                Quat::from_rotation_y(-o.yaw) * (seat.position - o.position);
                            let direction = Quat::from_rotation_y(seat.yaw - o.yaw) * Vec3::NEG_Z;
                            let gap = relative.z - 0.5 * o.size.z;
                            assert!(
                                relative.y.abs() < 0.001 && gap > 0. && direction.z < 0.,
                                "{seed} {relative:?} {direction:?}"
                            );
                            let hit = relative.x + direction.x * gap / -direction.z;
                            let half = 0.5 * o.size.x;
                            assert!(
                                relative.x.abs() < half && hit.abs() < half,
                                "{seed} desk {} seat {} at {relative:?}, hit {hit}",
                                o.id,
                                seat.id
                            );
                            positions.push((relative.x, hit));
                        }
                        match positions.as_slice() {
                            [_] => single += 1,
                            [(a, u), (b, v)] => {
                                double += 1;
                                assert!(
                                    a * b < 0. && a * u > 0. && b * v > 0.,
                                    "{seed} shared desk {} {positions:?}",
                                    o.id
                                );
                            }
                            _ => panic!("room {seed}, desk {}: {positions:?}", o.id),
                        }
                    }
                    ObjectKind::Chair => {
                        n += 1;
                        if o.interaction_target.is_none() {
                            assert_eq!(o.variant, 10);
                            tablet = true;
                        } else {
                            frames.insert(o.variant);
                        }
                    }
                    _ => continue,
                }
                let (lo, hi) = o.bounds();
                assert!(lo.z >= front - 0.001, "{seed} {} in teaching area", o.id);
                assert!(
                    hi.x <= aisle.min.x + 0.001 || lo.x >= aisle.max.x - 0.001,
                    "{seed} {} in aisle",
                    o.id
                );
            }
            assert!(frames.len() <= 2);
            mixed += usize::from(frames.len() == 2);
            matching += usize::from(frames.len() == 1 && n >= 5);
            families.extend(frames);
            assert_eq!(p.accepted_capacity, n);
            assert!(p.requested_capacity >= n);
            with_tablet += usize::from(tablet && desks);
            with_groups += usize::from(desks && objects().any(tables::is_classroom_table));
            let usable = (p.max.x - p.min.x - (aisle.max.x - aisle.min.x)) * (p.max.y - front);
            if usable > 55. {
                large += 1;
                fitted += usize::from(n >= 10);
                modest += usize::from(n < 15);
            }
        }
    }
    assert!(
        mixed >= 8 && matching >= 16,
        "{mixed} mixed, {matching} matching"
    );
    assert_eq!(
        families.into_iter().collect::<Vec<_>>(),
        [
            2,
            3,
            4,
            crate::scene::procedural_indoor::objects::chairs::ENSEMBLE_CHAIR
        ]
    );
    assert!(single > 40 && double > 4 && with_tablet > 6 && with_groups > 4,
        "{single} singles, {double} pairs, {with_tablet} mixed tablets, {with_groups} mixed islands");
    assert!(
        large > 10 && fitted * 2 >= large && modest > 0,
        "{large} large, {fitted} fitted, {modest} smaller classes"
    );
}

#[test]
fn study_supplies_fit_the_real_working_edge_and_follow_the_clutter_setting() {
    use crate::scene::procedural_indoor::{
        clutter::pen_holder::case::Style, items::distribution::ClutterSettings,
        layout::dining_places::MAX_DINING_REACH_M,
    };
    use std::collections::BTreeSet;
    use ObjectKind::*;
    for layout in [IndoorLayout::Classroom, IndoorLayout::LectureHall] {
        let mut pages = 0;
        let mut loose = 0;
        let mut books = 0;
        let mut bags = BTreeSet::new();
        let mut seats = 0;
        let mut empty = 0;
        for seed in 0..96 {
            let active = seed % 6 != 0;
            let room = IndoorManifest::generate_with_clutter(
                seed,
                layout,
                0.72,
                0,
                0.,
                ClutterSettings {
                    probability: if active { 1. } else { 0. },
                    ..Default::default()
                },
            )
            .unwrap();
            validate_layout(&room).unwrap();
            for surface in room.objects.iter().filter(|o| room.has_study_places(o)) {
                let mut writing = false;
                let mut sheet = false;
                let mut supplied = false;
                for piece in room
                    .objects
                    .iter()
                    .filter(|o| o.support == Some(surface.id))
                {
                    if !matches!(piece.kind, Pencil | Books | PenHolder | Notepad | Notebook) {
                        continue;
                    }
                    assert!(active);
                    supplied = true;
                    sheet |= matches!(piece.kind, Notepad | Notebook);
                    writing |= piece.kind == Pencil;
                    if piece.kind == Books {
                        books += 1;
                        assert_eq!(literature::parameters(piece).volumes, 1);
                    }
                    if let Some(style) = Style::identify(piece, room.generator_version) {
                        bags.insert(style as u32);
                    }
                    if matches!(piece.kind, Books | PenHolder) {
                        assert!(room.prop_clear(piece, surface, 0.));
                        assert!(
                            (piece.position.y - surface.position.y - surface.size.y).abs() < 1e-5
                        );
                        assert!(room.objects.iter().any(|o| o.kind == Chair
                            && o.interaction_target == Some(surface.id)
                            && o.position.xz().distance(piece.position.xz())
                                <= MAX_DINING_REACH_M + 1e-5));
                    }
                }
                if active {
                    seats += 1;
                    pages += usize::from(sheet && writing);
                    loose += usize::from(!sheet && writing);
                    empty += usize::from(!supplied);
                }
            }
        }
        assert!(loose>0 && pages>loose && books>0 && empty>0,
          "{layout:?}: {seats} worktops, {pages} notes, {loose} spare pens, {books} books, {empty} clear");
        assert_eq!(bags.len(), 3, "{layout:?}");
    }
}

#[test]
fn study_supplies_travel_to_ordinary_worktops() {
    use crate::scene::procedural_indoor::clutter::pen_holder::case::{Style, VERSION};
    use std::collections::BTreeSet;
    use ObjectKind::*;
    let mut locations = BTreeSet::new();
    let mut cases = BTreeSet::new();
    let mut pots = 0;
    // Admission depends on the actual desk clutter and footprint.
    // Stop when every construction has reached an ordinary worktop.
    for seed in 42..362 {
        if cases.len() == 3 && locations.len() >= 2 && pots > 0 {
            break;
        }
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.73, 0, 0.).unwrap();
        for piece in scene.objects.iter().filter(|o| o.kind == PenHolder) {
            let surface = &scene.objects[piece.support.unwrap()];
            if scene.has_study_places(surface) || surface.neighbor {
                continue;
            }
            if let Some(style) = Style::identify(piece, scene.generator_version) {
                assert!(Style::identify(piece, VERSION - 1).is_none());
                assert!(scene.prop_clear(piece, surface, 0.));
                assert!((piece.position.y - surface.position.y - surface.size.y).abs() < 1e-5);
                cases.insert(style as u32);
                locations.insert(surface.kind as u32);
            } else {
                pots += 1;
            }
        }
    }
    assert_eq!(cases.len(), 3, "{cases:?}, {locations:?} and {pots} pots");
    assert!(
        pots > 0 && locations.len() >= 2,
        "{locations:?} and {pots} pots"
    );
}
