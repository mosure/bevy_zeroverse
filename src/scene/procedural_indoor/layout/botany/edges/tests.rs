use super::*;
use crate::scene::procedural_indoor::{objects, validation};

#[test]
fn crown_setback_uses_the_projected_bounds_on_oblique_walls() {
    let mut plant = objects::audit::fixture(ObjectKind::Plant, 2);
    plant.size = Vec3::new(0.86, 1.1, 0.43);
    let polygon = [
        Vec2::new(-6., -4.),
        Vec2::new(2., -4.),
        Vec2::new(5., -1.),
        Vec2::new(5., 4.),
        Vec2::new(-6., 4.),
    ];
    let perimeter = polygon::edges(&polygon)
        .map(|(a, b)| a.distance(b))
        .sum::<f32>();
    let mut rng = stream(42, 9876);
    let mut touched = [false; 5];
    for _ in 0..96 {
        plant.yaw = rng.random_range(-std::f32::consts::PI..std::f32::consts::PI);
        let gap = rng.random_range(0.31..0.53);
        let (at, dir) = wall_site(&polygon, perimeter, &plant, gap, &mut rng).unwrap();
        let (i, (a, b)) = polygon::edges(&polygon)
            .enumerate()
            .find(|(_, (a, b))| (*b - *a).normalize().dot(dir) > 0.9999)
            .unwrap();
        touched[i] = true;
        plant.position = Vec3::new(at.x, 0., at.y);
        let (lo, hi) = plant.bounds();
        let half = (hi - lo).xz() * 0.5;
        let tangent = half.dot(dir.abs());
        let normal = half.dot(dir.perp().abs());
        assert!(((at - a).dot(dir.perp()) - normal - gap).abs() < 1e-5);
        assert!((at - a).dot(dir) >= tangent + 0.10 - 1e-5);
        assert!((b - at).dot(dir) >= tangent + 0.10 - 1e-5);
    }
    assert!(touched.into_iter().all(|b| b));
}

fn changing_room(version: u32) -> IndoorManifest {
    let room = IndoorManifest::furnished_fixture(version, 7_800_004, IndoorLayout::Mixed, 0.65, 0.)
        .unwrap();
    validation::validate_layout_for_generator(&room, version).unwrap();
    room.validate_public_programs().unwrap();
    room
}

fn pots(room: &IndoorManifest) -> Vec<&IndoorObject> {
    room.objects
        .iter()
        .filter(|p| p.kind == ObjectKind::Plant && p.support.is_none() && !p.neighbor)
        .collect()
}

#[test]
fn changing_room_pots_leave_the_open_floor_without_changing_stock() {
    let before = changing_room(VERSION - 1);
    let after = changing_room(VERSION);
    let replay = changing_room(VERSION);
    let (old, new) = (pots(&before), pots(&after));
    assert_eq!(new, pots(&replay));
    assert_eq!(old.len(), 2);
    assert_eq!(old.len(), new.len());
    let mut moved = 0;
    for (a, b) in old.into_iter().zip(new) {
        let mut expected = a.clone();
        expected.position = b.position;
        assert_eq!(expected, *b);
        if a.position != b.position {
            moved += 1;
            let shell = after.envelope.as_ref().unwrap();
            assert!(
                polygon::edges(&shell.footprint).any(|(a, boundary)| polygon::point_segment(
                    b.position.xz(),
                    a,
                    boundary
                ) < b.size.xz().max_element()
                    * 0.5
                    + 0.96)
            );
            assert!(after.placement_clear(b, 0.06));
            assert_eq!(b.position.y, after.floor_height(b.position.xz()));
        }
    }
    assert_eq!(moved, 2);
}

#[test]
fn failed_relocation_never_evicts_a_valid_plant() {
    let room = changing_room(VERSION - 1);
    let pot = pots(&room)[1];
    let structure = PlacementStructure::new();
    let open = AisleReserve { segments: vec![] };
    assert!(site(&room, pot, &open, &structure, None).is_some());
    let booked = AisleReserve {
        segments: (-30..=30)
            .map(|line| {
                let z = line as f32 * 0.5;
                (Vec3::new(-15., 0., z), Vec3::new(15., 0., z))
            })
            .collect(),
    };
    assert!(site(&room, pot, &booked, &structure, None).is_none());
}
