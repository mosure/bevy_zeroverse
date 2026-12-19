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
