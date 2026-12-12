use super::*;
use crate::scene::procedural_indoor::{objects, validation};
#[test]
fn electrical_installations_vary_heights_and_sizes_without_mixing_socket_standards() {
    use std::collections::{BTreeMap, BTreeSet};
    let mut rows = Vec::new();
    let mut standards = BTreeSet::new();
    let mut depths = BTreeSet::new();
    let mut heights = BTreeSet::new();
    let mut raised = 0;
    for seed in 0..96 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.75, 0, 0.2).unwrap();
        validation::validate_layout(&scene).unwrap_or_else(|e| panic!("{seed}: {e}"));
        let p = electrical_parameters(&scene);
        assert_eq!(p, electrical_parameters(&scene));
        let mut counts = BTreeMap::new();
        for o in scene
            .objects
            .iter()
            .filter(|o| matches!(o.kind, ObjectKind::WallOutlet | ObjectKind::LightSwitch))
        {
            let h = o.position.y - scene.floor_height(o.position.xz());
            assert!(
                h > 0.12 && h < 1.75,
                "{seed}: invalid switch/outlet height {h}"
            );
            assert!(scene.wall_attachment_clear(o));
            let a = objects::build_object(o);
            objects::audit::check(o, &a).unwrap();
            if o.kind == ObjectKind::WallOutlet {
                assert_eq!(objects::wall::parameters(o).style as u32 % 3, p.standard);
                heights.insert((h * 100.).round() as i32);
                raised += usize::from(h > 0.7);
                if h > 0.7 {
                    assert!(
                        scene.objects.iter().any(|support| {
                            if !matches!(
                                support.kind,
                                ObjectKind::Desk
                                    | ObjectKind::KitchenCounter
                                    | ObjectKind::ServiceCounter
                                    | ObjectKind::Cabinet
                            ) {
                                return false;
                            }
                            let above = o.position.y - support.position.y - support.size.y;
                            let q = support
                                .transform()
                                .compute_affine()
                                .inverse()
                                .transform_point3(o.position)
                                .xz();
                            let half = support.size.xz() * 0.5;
                            (0.09..0.29).contains(&above) && q.distance(q.clamp(-half, half)) < 0.47
                        }),
                        "{seed}: raised outlet without a nearby worktop"
                    );
                }
            }
            standards.insert(p.standard);
            depths.insert((o.size.z * 1000.).round() as u32);
            *counts.entry(format!("{:?}", o.kind)).or_insert(0usize) += 1;
        }
        rows.push(serde_json::json!({"seed":seed,"installation":p,"accepted":counts}));
    }
    assert_eq!(standards.len(), 3);
    assert!(depths.len() >= 8 && heights.len() >= 30);
    assert!(raised > 5, "raised outlets never admitted: {raised}");
    println!(
        "electrical population: {}",
        serde_json::json!({"rooms":96,"standards":standards,"plate_depth_mm_bins":depths,"outlet_height_cm_bins":heights,"raised_outlets":raised,"samples":rows})
    );
}

#[test]
fn fitted_lockers_leave_visible_wall_elevations_for_decor_and_switches() {
    use crate::scene::procedural_indoor::objects::public::education;
    let mut sets = 0;
    for seed in 94500..94532 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Classroom, 0.65, 0, 0.25)
                .unwrap();
        for bank in scene
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::Locker && o.variant == education::WALL_BANK)
        {
            let normal = bank.transform().rotation * Vec3::Z;
            let wall = bank
                .transform()
                .with_translation(bank.position - normal * (bank.size.z * 0.5 + 0.10));
            let y = bank.position.y + bank.size.y;
            assert!(scene.storage_covers_wall_patch(wall, 0., 0.4, y - 0.12, y + 0.15));
            assert!(!scene.storage_covers_wall_patch(wall, 0., 0.4, y + 0.02, y + 0.2));
            assert!(!scene.storage_covers_wall_patch(
                wall,
                bank.size.x * 0.5 + 0.25,
                0.4,
                y - 0.3,
                y
            ));
            for fixture in scene.objects.iter().filter(|o| {
                !o.neighbor
                    && matches!(
                        o.kind,
                        ObjectKind::WallArt | ObjectKind::Whiteboard | ObjectKind::Clock
                    )
            }) {
                assert!(
                    scene.wall_attachment_clear(fixture),
                    "{seed} {:?}",
                    fixture.kind
                );
            }
            sets += 1;
        }
    }
    assert!(sets > 10);
}

#[test]
fn a_skewed_wall_case_hides_only_the_patch_behind_it() {
    use crate::scene::procedural_indoor::objects::storage;
    let mut room =
        IndoorManifest::generate_with_humans(467234, IndoorLayout::Training, 0.32, 0, 0.).unwrap();
    let mut unit = objects::audit::fixture(ObjectKind::Bookcase, 72);
    unit.variant |= storage::WALL_UNIT;
    unit.size = Vec3::new(1., 1.6, 0.45);
    let frame = Transform::from_xyz(1., 0., -3.).with_rotation(Quat::from_rotation_y(1.2));
    unit.position = frame.transform_point(Vec3::new(-1., 0., 0.42));
    room.objects.clear();
    for angle in [-0.054, 0., 0.054] {
        unit.yaw = 1.2 + angle;
        room.objects.push(unit.clone());
        let check =
            |x, bottom| room.storage_covers_wall_patch(frame, x, 0.2, bottom, bottom + 0.13);
        assert!(check(-1., 0.55));
        assert!(check(-1., 1.55));
        assert!(!check(-1., 1.61));
        assert!(!check(-0.25, 1.32));
        room.objects.pop();
    }
}
