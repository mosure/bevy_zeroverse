use super::*;
use crate::scene::procedural_indoor::{objects::audit, validation::validate_layout};
use std::f32::consts::PI;

#[test]
fn mounting_uses_local_height_and_leaves_space_above_the_housing() {
    let mut low = 0;
    let mut high = 0;
    for seed in 0..512 {
        let mut rng = stream(seed, 173);
        let size = crate::scene::procedural_indoor::objects::clocks::dimensions(&mut rng);
        let mut repeat = rng.clone();
        let y = mount(0., 4., size, &mut rng).unwrap();
        assert!((mount(-0.38, 3.62, size, &mut repeat).unwrap() + 0.38 - y).abs() < 1e-5);
        let centre = y + size.y * 0.5;
        assert!((1.29..3.37).contains(&centre));
        low += usize::from(centre < 1.68);
        high += usize::from(centre > 2.35);
        let y = mount(0.27, 2.65, size, &mut rng).unwrap();
        assert!(y + size.y <= 2.35 + 1e-5 && y + size.y * 0.5 >= 1.56 - 1e-5);
        assert!(mount(1.23, 2.65, size, &mut rng).is_none());
    }
    assert!(
        (23..95).contains(&low) && (36..112).contains(&high),
        "{low} {high}"
    );
}

#[test]
fn readers_across_a_partition_and_opposing_hall_seats_can_have_their_own_clock() {
    let mut room =
        IndoorManifest::generate_with_humans(7_500_041, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    let wall = &mut room.program.as_mut().unwrap().partitions;
    wall.truncate(1);
    wall[0].axis = 0;
    wall[0].coordinate = 0.;
    wall[0].start = -3.;
    wall[0].end = 3.;
    let mut old = audit::fixture(ObjectKind::Clock, 121);
    old.position = Vec3::new(-2., 1.55, 0.);
    old.yaw = 0.;
    old.size.y = 0.33;
    let mut other = old.clone();
    other.position.x = 2.;
    room.objects = vec![old];
    assert!(serves_new_space(&room, &other));
    other.position.x = -0.3;
    assert!(!serves_new_space(&room, &other));
    room.objects[0].position.z = 3.4;
    other.position = Vec3::new(2., 1.69, 3.4);
    assert!(!serves_new_space(&room, &other));
    room.program.as_mut().unwrap().partitions.clear();
    other.position.z = -5.;
    other.yaw = PI;
    assert!(serves_new_space(&room, &other));
    other.yaw = 0.21;
    assert!(!serves_new_space(&room, &other));
}

#[test]
fn small_kitchen_uses_a_single_dial_and_ordinary_rooms_still_vary() {
    let mut counts = [0; 3];
    for seed in 7_500_000..7_500_144 {
        let room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        let clocks: Vec<_> = room
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::Clock && !o.neighbor)
            .collect();
        counts[clocks.len().min(2)] += 1;
        if seed == 7_500_040 {
            assert_eq!(clocks.len(), 1);
            validate_layout(&room).unwrap();
        }
        for c in clocks {
            assert!(room.wall_attachment_clear(c), "{seed}");
            let height = c.position.y - room.floor_height(c.position.xz()) + c.size.y * 0.5;
            assert!(height >= 1.29 - 0.001, "{seed} {height}");
        }
    }
    assert!(
        counts[0] > 45 && counts[1] > 16 && counts[2] > 1,
        "{counts:?}"
    );
}
