use super::*;
use crate::scene::procedural_indoor::{
    items::distribution::ClutterSettings, validation::validate_layout,
};

#[test]
fn a_reader_can_operate_the_pair_of_displays() {
    let room = IndoorManifest::generate_with_humans(5_021_440, IndoorLayout::Mixed, 0.65, 0, 0.45)
        .unwrap();
    validate_layout(&room).unwrap();
    let desk = room
        .objects
        .iter()
        .find(|o| o.kind == ObjectKind::Desk && o.seed == 9_174_356_499_897_931_472)
        .unwrap();
    let hardware = |kind| {
        room.objects
            .iter()
            .filter(move |o| o.support == Some(desk.id) && o.kind == kind)
    };
    assert_eq!(hardware(ObjectKind::Monitor).count(), 2);
    assert_eq!(hardware(ObjectKind::Keyboard).count(), 1);
    let keys = hardware(ObjectKind::Keyboard).next().unwrap();
    let mouse = hardware(ObjectKind::Mouse).next().unwrap();
    assert_eq!(keys.interaction_target, mouse.interaction_target);
    let display = &room.objects[keys.interaction_target.unwrap()];
    assert_eq!(display.kind, ObjectKind::Monitor);
    let owner = &room.objects[display.interaction_target.unwrap()];
    let facing = Quat::from_rotation_y(keys.yaw) * Vec3::Z;
    assert!((owner.position - keys.position).dot(facing) > 0.);
    assert!((keys.position - display.position).dot(facing) > 0.);
    assert!(keys.position.distance(mouse.position) < 0.53);
}

#[test]
fn equipment_can_be_used_with_or_without_loose_belongings() {
    let (mut left, mut right) = (0, 0);
    let mut widths = std::collections::BTreeSet::new();
    for probability in [0., 1.] {
        let (mut desks, mut active) = (0, 0);
        for layout in [
            IndoorLayout::Library,
            IndoorLayout::Training,
            IndoorLayout::Reception,
        ] {
            for seed in 81560..81584 {
                let r = IndoorManifest::generate_with_clutter(
                    seed,
                    layout,
                    0.65,
                    0,
                    0.32,
                    ClutterSettings {
                        probability,
                        ..Default::default()
                    },
                )
                .unwrap();
                validate_layout(&r).unwrap();
                for desk in r
                    .objects
                    .iter()
                    .filter(|o| o.kind == ObjectKind::Desk && !o.neighbor)
                {
                    let find = |kind| {
                        r.objects
                            .iter()
                            .find(|a| a.kind == kind && a.support == Some(desk.id))
                    };
                    if find(ObjectKind::Monitor).is_none() || find(ObjectKind::Laptop).is_some() {
                        continue;
                    }
                    desks += 1;
                    if let Some(board) = find(ObjectKind::Keyboard) {
                        active += 1;
                        assert_eq!(
                            r.objects[board.interaction_target.unwrap()].support,
                            Some(desk.id)
                        );
                        widths.insert((board.size.x * 50.).floor() as u32);
                        if let Some(pointer) = find(ObjectKind::Mouse) {
                            assert_eq!(pointer.interaction_target, board.interaction_target);
                            let local = Quat::from_rotation_y(-board.yaw)
                                * (pointer.position - board.position);
                            if local.x < 0. {
                                left += 1;
                            } else {
                                right += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(
            desks >= 40 && active * 10 > desks * 7 && active < desks,
            "{probability} {active} / {desks}"
        );
    }
    assert!(
        left > 0 && right > left && widths.len() >= 5,
        "{left} {right} {widths:?}"
    );
}

#[test]
fn tapered_worktops_leave_each_operator_a_real_support_margin() {
    use crate::scene::procedural_indoor::objects::audit;
    let mut curved = 0;
    let mut count = 0;
    for seed in 0..128 {
        let mut desk = audit::fixture(ObjectKind::Desk, seed);
        desk.variant = (seed % 3) as u32;
        desk.size = Vec3::new(1.20, 0.76, 0.73);
        let top = tables::outline(&desk);
        for side in [-1., 1.] {
            for x in [-0.17, 0., 0.17] {
                let half = rotated_half(Vec2::new(0.305, 0.120), 0.14 * side);
                let limit = tables::operator_edge(&top, side, x, half, 0.014);
                assert!(limit.is_finite());
                let at = |z| {
                    let p = Vec2::new(x, z) * side;
                    tables::supports_outline(&top, p - half, p + half, 0.014)
                };
                // Some oval corners do not carry the footprint at
                // any depth. Only check lanes open at the midline.
                if !at(0.) {
                    continue;
                }
                assert!(
                    at(limit - 0.0005) && !at(limit + 0.0005),
                    "{seed} {x} {side}"
                );
                count += 1;
                curved += usize::from(limit + half.y < desk.size.z * 0.5 - 0.032);
            }
        }
    }
    assert!(
        count > 650 && curved > 30,
        "{curved} curved / {count} feasible"
    );
}

#[test]
fn a_shallow_library_desk_can_fit_a_keyboard_along_its_taper() {
    let room = IndoorManifest::generate_with_humans(5_020_314, IndoorLayout::Mixed, 0.65, 0, 0.45)
        .unwrap();
    validate_layout(&room).unwrap();
    let display = room
        .objects
        .iter()
        .find(|o| o.kind == ObjectKind::Monitor && o.support == Some(4))
        .unwrap();
    for kind in [ObjectKind::Keyboard, ObjectKind::Mouse] {
        let device = room
            .objects
            .iter()
            .find(|o| o.kind == kind && o.interaction_target == Some(display.id))
            .unwrap_or_else(|| panic!("{kind:?}"));
        assert_eq!(device.support, display.support);
        assert!(room.prop_clear(device, &room.objects[4], 0.012));
    }
}
