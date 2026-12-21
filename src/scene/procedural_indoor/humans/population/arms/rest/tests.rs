use super::*;
use crate::scene::procedural_indoor::validation;

#[test]
fn a_late_reach_cannot_take_a_neighbours_seat_or_planted_hand() {
    use crate::scene::procedural_indoor::humans::fixtures::fitted_seat_at;
    let mut changed = 0;
    let mut planted = 0;
    for (room, wearer) in [
        (554, 8_813_074_350_118_519_931),
        (93003, 1_702_615_953_611_218_326),
        (93026, 4_250_382_505_007_064_828),
        (93001, 7_030_048_364_488_217_094),
        (93009, 9_543_644_152_988_348_292),
        (560, 5_584_620_127_464_711_407),
    ] {
        // Replay the same unsolved joints and the same neighbours in
        // the two fitting orders, independently of room sampling.
        let old = fitted_seat_at(room, wearer, SEATED_REACH_VERSION - 1);
        let new = fitted_seat_at(room, wearer, SEATED_REACH_VERSION);
        for (a, b) in old.humans.iter().zip(&new.humans) {
            assert_eq!(a.seed, b.seed);
            assert_eq!(a.position, b.position);
            assert_eq!(a.joints[13..], b.joints[13..]);
            let seat = a.chair.unwrap();
            assert_eq!(old.objects[seat].position, new.objects[seat].position);
            for arm in 0..2 {
                let k = 5 + 4 * arm;
                let initial = &a.joints[k..k + 4];
                let final_pose = &b.joints[k..k + 4];
                if a.worktop_contact.as_ref().is_some_and(|c| c.palms[arm]) {
                    planted += 1;
                    assert!(b.worktop_contact.as_ref().unwrap().palms[arm]);
                    assert_eq!(initial, final_pose);
                } else if initial != final_pose {
                    changed += 1;
                }
            }
        }
    }
    assert!(
        changed > 0 && planted > 0,
        "changed={changed}, planted={planted}"
    );
}

#[test]
fn diners_can_rest_one_arm_and_still_gesture_across_the_table() {
    let mut raised = [0_usize; 3];
    let mut high = 0;
    let mut left = 0;
    let mut right = 0;
    for (layout, start) in [
        (IndoorLayout::Restaurant, 8_000_401),
        (IndoorLayout::Cafeteria, 8_000_569),
        (IndoorLayout::Cafe, 8_000_737),
    ] {
        for seed in start..start + 48 {
            let scene = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.6).unwrap();
            validation::validate_layout(&scene).unwrap();
            for h in &scene.humans {
                let Some(table) = h
                    .chair
                    .and_then(|id| scene.objects[id].interaction_target)
                    .map(|id| &scene.objects[id])
                    .filter(|t| scene.dining_venue(t).is_some())
                else {
                    continue;
                };
                let height = table.position.y + table.size.y - h.position.y;
                let up = [8, 12].map(|i| h.joints[i].y > height + 0.12);
                raised[usize::from(up[0]) + usize::from(up[1])] += 1;
                left += usize::from(up == [true, false]);
                right += usize::from(up == [false, true]);
                high += usize::from([5, 9].iter().all(|&i| h.joints[i + 3].y > h.joints[i].y));
            }
        }
    }
    let count = raised.iter().sum::<usize>();
    eprintln!("Dining hands above the tabletop {raised:?}, left {left}, right {right}, both above shoulders {high}/{count}");
    // Preserve expressive two-handed gestures without making them the
    // default response to plates occupying the areas where palms can rest.
    assert!(count > 400 && raised[0] > count / 4);
    assert!(left > count / 10 && right > count / 10);
    assert!(raised[2] > count / 40 && raised[2] < count / 4);
    assert!(high * 10 < count);
}

#[test]
fn a_busy_worktop_allows_independent_rests_and_free_replies() {
    for layout in [
        IndoorLayout::Coworking,
        IndoorLayout::OpenOffice,
        IndoorLayout::Conference,
    ] {
        let mut gestures = [0usize; 4];
        let mut shoulders = 0;
        let mut contact = 0;
        let mut workers = 0;
        let mut working_low = 0;
        for seed in 5_801_200..5_801_240 {
            let room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.85).unwrap();
            validation::validate_layout(&room).unwrap();
            for h in &room.humans {
                let Some(table) = h
                    .chair
                    .and_then(|i| room.objects[i].interaction_target)
                    .map(|i| &room.objects[i])
                    .filter(|o| {
                        matches!(o.kind, ObjectKind::Desk | ObjectKind::Table)
                            && !o.neighbor
                            && !room.has_study_places(o)
                            && room.dining_venue(o).is_none()
                    })
                else {
                    continue;
                };
                let top = table.position.y + table.size.y - h.position.y;
                let up = [8, 12].map(|k| h.joints[k].y > top + 0.12);
                gestures[usize::from(up[0]) + 2 * usize::from(up[1])] += 1;
                if h.pose == HumanPoseKind::SeatedWorking {
                    workers += 1;
                    working_low += usize::from(up != [true; 2]);
                }
                shoulders += usize::from([5, 9].iter().all(|&k| h.joints[k + 3].y > h.joints[k].y));
                if let Some(c) = &h.worktop_contact {
                    assert_eq!(c.table, table.id);
                    c.validate(h, &room).unwrap();
                    contact += 1;
                }
            }
        }
        let n = gestures.iter().sum::<usize>();
        eprintln!("{layout:?} hands {gestures:?}, both above shoulders {shoulders}/{n}, contact {contact}, low work {working_low}/{workers}");
        // A free hand on either side, quiet readers and animated replies
        // should all be present. Preserve the long tail of emphatic poses.
        assert!(n > 100 && workers > 20 && contact > 5);
        assert!(gestures[0] > n / 4 && gestures[1] > n / 10 && gestures[2] > n / 10);
        assert!(gestures[3] > 0 && gestures[3] * 4 < n && shoulders * 10 < n);
        assert!(working_low * 4 > workers * 3);
    }
}

#[test]
fn pulled_out_desk_chairs_leave_a_mix_of_supports_and_gestures() {
    let mut supported = [0usize; 4];
    let mut distant = 0;
    let mut air = 0;
    let mut near_input = 0;
    let mut users = 0;
    for (layout, first) in [
        (IndoorLayout::OpenOffice, 301100),
        (IndoorLayout::Coworking, 501170),
    ] {
        for seed in first..first + 72 {
            let room = IndoorManifest::generate_with_humans(seed, layout, 0.71, 0, 0.85).unwrap();
            validation::validate_layout(&room).unwrap();
            for h in &room.humans {
                if !matches!(
                    h.pose,
                    HumanPoseKind::SeatedWorking | HumanPoseKind::SeatedListening
                ) {
                    continue;
                }
                let Some(desk) = h
                    .chair
                    .and_then(|k| room.objects[k].interaction_target)
                    .map(|k| &room.objects[k])
                    .filter(|d| d.kind == ObjectKind::Desk)
                else {
                    continue;
                };
                let local = desk.transform().compute_affine().inverse();
                let person = h.transform().compute_affine();
                let scale = h.stature / 1.75;
                let tip =
                    [7, 11].map(|i| person.transform_point3(h.joints[i + 1] * 2. - h.joints[i]));
                let held = [0, 1].map(|i| {
                    h.worktop_contact.as_ref().is_some_and(|w| w.palms[i])
                        || poses::lap::palm_down(h, &h.joints, i)
                });
                supported[usize::from(held[0]) + 2 * usize::from(held[1])] += 1;
                let space = |p| {
                    (local.transform_point3(p).xz().abs() - desk.size.xz() * 0.5).max_element()
                        / scale
                };
                if space(h.position) > 0.45 {
                    distant += 1;
                    let top = desk.position.y + desk.size.y;
                    if held == [false; 2]
                        && tip
                            .into_iter()
                            .all(|p| (top..top + 0.2 * scale).contains(&p.y) && space(p) > 0.05)
                    {
                        air += 1;
                    }
                }
                if h.pose != HumanPoseKind::SeatedWorking {
                    continue;
                }
                let mut has_input = false;
                let mut near = false;
                for o in &room.objects {
                    if o.support != Some(desk.id)
                        || !matches!(o.kind, ObjectKind::Keyboard | ObjectKind::Mouse)
                        || !o
                            .interaction_target
                            .is_some_and(|j| room.objects[j].interaction_target == h.chair)
                    {
                        continue;
                    }
                    has_input = true;
                    let inverse = o.transform().compute_affine().inverse();
                    near |= tip.into_iter().any(|p| {
                        let t = inverse.transform_point3(p);
                        let gap = (t.xz().abs() - 0.5 * o.size.xz()).max(Vec2::ZERO);
                        gap.length() < 0.06 * scale
                            && (0.0..0.15 * scale).contains(&(t.y - o.size.y))
                    });
                }
                users += usize::from(has_input);
                near_input += usize::from(near);
            }
        }
    }
    eprintln!("seated support {supported:?}, both hands over the gap {air}/{distant}, a hand over controls {near_input}/{users}");
    assert!(distant > 50 && air * 8 < distant);
    let total = supported.iter().sum::<usize>();
    assert!(supported.iter().all(|n| *n * 18 > total));
    assert!(users > 70 && near_input * 18 > users && near_input < users / 2);
}

/// The same row can have an elbow near the pad and another draped
/// around the front. A new rest must not move the occupied hand,
/// displace the shoulder, or stretch the forearm to get there.
#[test]
fn a_reader_can_let_one_arm_relax_at_different_inclinations() {
    let make = |version, seed| {
        IndoorManifest::furnished_fixture(version, seed, IndoorLayout::Classroom, 0.65, 0.75)
            .unwrap()
    };
    let version = relaxed::VERSION;
    let mut flat = [false; 2];
    let mut down = [false; 2];
    for (seed, readers) in [
        (
            119,
            [
                (1, 5_395_643_620_157_530_391),
                (1, 13_793_107_863_446_062_640),
            ],
        ),
        (
            200,
            [
                (0, 6_513_779_397_554_102_499),
                (0, 14_871_205_415_771_425_292),
            ],
        ),
        (
            269,
            [
                (1, 16_179_568_975_362_635_666),
                (0, 8_509_062_008_803_375_136),
            ],
        ),
    ] {
        let earlier = make(version - 1, seed);
        let now = make(version, seed);
        let again = make(version, seed);
        for (arm, id) in readers {
            let (a, b) = (earlier.wearer(id), now.wearer(id));
            assert_eq!((a.chair, a.position, a.pose), (b.chair, b.position, b.pose));
            assert_eq!(again.wearer(id).joints, b.joints);
            let k = 5 + 4 * arm;
            assert_eq!(a.joints[..=k], b.joints[..=k]);
            assert_eq!(a.joints[k + 4..], b.joints[k + 4..]);
            for j in k..k + 3 {
                let length = |h: &IndoorHuman| h.joints[j].distance(h.joints[j + 1]);
                assert!((length(a) - length(b)).abs() < 1e-5);
            }
            let pitch = |h: &IndoorHuman| (h.joints[k + 1] - h.joints[k + 2]).normalize().y;
            assert!((0.7..0.95).contains(&pitch(a)));
            flat[arm] |= pitch(b).abs() < 0.15;
            down[arm] |= pitch(b) > 0.95;
        }
    }
    assert_eq!(flat, [true; 2]);
    assert_eq!(down, [true; 2]);
}
