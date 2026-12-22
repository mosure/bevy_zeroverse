use super::*;
use crate::scene::procedural_indoor::{
    items::distribution::ClutterSettings, objects::audit, validation::validate_layout,
};
use ObjectKind::*;

#[test]
fn an_oblique_pair_uses_the_real_edge_and_keeps_the_laptop_operator() {
    let mut scene =
        IndoorManifest::generate_with_humans(14, IndoorLayout::Conference, 0.75, 0, 0.).unwrap();
    scene.humans.clear();
    scene.clutter = ClutterSettings {
        probability: 1.,
        minimum: 0.65,
        maximum: 1.,
        ..default()
    };
    let (mut screens, mut sloped, mut proposals) = (0, 0, 0);
    for seed in 0..80 {
        let mut table = audit::fixture(Table, seed);
        table.id = 0;
        table.size = Vec3::new(1.52, 0.745, 2.8);
        table.yaw = 0.62;
        scene.objects = vec![table.clone()];
        let mut chair = audit::fixture(Chair, seed + 17);
        chair.id = 1;
        chair.interaction_target = Some(0);
        let outline = tables::outline(&table);
        let edge = nearest_edge(&outline, Vec2::new(1.54, 1.75)).unwrap();
        let outward = -edge.1.perp();
        let centre = edge.0.lerp(Vec2::ZERO, 0.04) + outward * 0.38;
        chair.position = table
            .transform()
            .transform_point(Vec3::new(centre.x, 0., centre.y));
        chair.yaw = table.yaw + outward.x.atan2(outward.y) + 0.12;
        scene.objects.push(chair.clone());
        let polygon = OnceCell::new();
        let places = Place::at_table(&scene, &table, &polygon);
        assert_eq!(places.len(), 1, "{seed}");
        let place = places[0];
        assert_eq!(place.seat, 1);
        assert!(
            nearest_edge(&outline, place.edge)
                .unwrap()
                .0
                .distance(place.edge)
                < 1e-5
        );
        assert!(place.front.dot(place.inward) > 0.);
        if place.inward.abs().min_element() > 0.1 {
            sloped += 1;
        }
        // A chair turned outwards must not attract a new set of belongings.
        scene.objects[1].yaw += PI;
        assert!(Place::at_table(&scene, &table, &polygon).is_empty());
        scene.objects[1] = chair.clone();
        scene.conference_props(&table, &mut stream(seed, 6570));
        for obj in scene.objects[2..].iter().filter(|p| p.kind != Microphone) {
            proposals += 1;
            assert!(scene.prop_clear(obj, &table, 0.012));
            assert!(obj.position.xz().distance(chair.position.xz()) <= MAX_DINING_REACH_M + 1e-5);
            if obj.kind == Laptop {
                screens += 1;
                assert_eq!(obj.interaction_target, Some(chair.id));
                assert!(obj.screen_faces_user(chair.position));
            }
        }
    }
    assert!(
        screens > 0 && proposals > 25 && sloped > 5,
        "{screens} {proposals} {sloped}"
    );
}

#[test]
fn long_meeting_tables_keep_belongings_near_people_and_allow_some_shared_items() {
    let (mut total, mut front, mut relaxed, mut work, mut spare) = (0, 0, 0, 0, 0);
    for seed in 5052011..5052139 {
        let s = IndoorManifest::generate_with_clutter(
            seed,
            IndoorLayout::Conference,
            0.73,
            0,
            0.5,
            ClutterSettings {
                probability: 1.,
                minimum: 0.5,
                maximum: 1.,
                ..default()
            },
        )
        .unwrap();
        validate_layout(&s).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        for t in s
            .objects
            .iter()
            .filter(|o| o.kind == Table && !o.neighbor && !s.is_dining_table(o))
        {
            let seats: Vec<_> = s
                .objects
                .iter()
                .filter(|o| o.kind == Chair && o.interaction_target == Some(t.id))
                .collect();
            if seats.len() < 5 {
                continue;
            }
            let mut supplied = false;
            for item in s.objects.iter().filter(|p| p.support == Some(t.id)) {
                assert_ne!(item.kind, Printer);
                supplied |= matches!(item.kind, Stapler | TapeDispenser | PenHolder);
                if !is_drink(item.kind)
                    && !matches!(
                        item.kind,
                        Phone | Notebook | Notepad | Pencil | Laptop | Headphones | Bag
                    )
                {
                    continue;
                }
                let in_front = seats.iter().any(|c| {
                    let delta = item.position.xz() - c.position.xz();
                    delta.length() <= 0.90
                        && delta.dot((Quat::from_rotation_y(c.yaw) * Vec3::NEG_Z).xz()) > 0.10
                });
                total += 1;
                front += usize::from(in_front);
                if !in_front {
                    relaxed += 1;
                }
            }
            work += usize::from(supplied);
            spare += usize::from(!supplied);
        }
    }
    assert!(
        total > 200 && front * 4 >= 3 * total && relaxed > 0,
        "{front}/{total}"
    );
    assert!(
        work > 0 && spare > work,
        "equipped {work}, other tables {spare}"
    );
}
