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
