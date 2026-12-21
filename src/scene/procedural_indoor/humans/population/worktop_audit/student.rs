use super::*;

#[derive(Default, Debug)]
struct Hands {
    occupied: usize,
    both_high: usize,
    both_low: usize,
    planted: usize,
    lap: usize,
    either_rest: usize,
    both_rest: usize,
}

impl Hands {
    fn sample(&mut self, h: &IndoorHuman, above: [f32; 2], planted: [bool; 2], lap: [bool; 2]) {
        let high = above.map(|v| v > 0.12 * h.stature / 1.75);
        let resting = [0, 1].map(|a| planted[a] || lap[a]);
        self.occupied += 1;
        self.both_high += usize::from(high == [true; 2]);
        self.both_low += usize::from(high == [false; 2]);
        self.planted += usize::from(planted.contains(&true));
        self.lap += usize::from(lap.contains(&true));
        self.either_rest += usize::from(resting.contains(&true));
        self.both_rest += usize::from(resting == [true; 2]);
    }
}

fn check_arm_lengths(h: &IndoorHuman) {
    let [upper, forearm] = h.arm_lengths();
    for arm in 0..2 {
        let k = 5 + arm * 4;
        let [root, elbow, wrist, palm] = std::array::from_fn(|i| h.joints[k + i]);
        assert!((root.distance(elbow) - upper).abs() < 1e-4);
        assert!((elbow.distance(wrist) - forearm).abs() < 1e-4);
        assert!(palm.is_finite() && (palm.distance(wrist) - 0.075 * h.stature / 1.75).abs() < 1e-4);
    }
}

fn sample(rooms: u64) {
    let mut classroom = Hands::default();
    let mut readers = Hands::default();
    for seed in 0..rooms {
        let room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::LectureHall, 0.65, 0, 0.75)
                .unwrap();
        super::super::super::validate(&room).unwrap();
        for h in &room.humans {
            let Some(table) = h
                .chair
                .and_then(|i| room.objects[i].interaction_target)
                .map(|id| &room.objects[id])
                .filter(|o| room.is_lecture_desk(o))
            else {
                continue;
            };
            let top = table.position.y + table.size.y - h.position.y;
            let up = [7, 11].map(|k| h.joints[k].y - top);
            let plant = h.worktop_contact.as_ref().map_or([false; 2], |s| s.palms);
            let lap = [0, 1].map(|a| !plant[a] && poses::lap::palm_down(h, &h.joints, a));
            classroom.sample(h, up, plant, lap);
            if h.pose_program.as_ref().unwrap().page_target_m().is_some() {
                readers.sample(h, up, plant, lap);
                check_arm_lengths(h);
            }
        }
    }
    println!("Lecture hands {classroom:?}, readers {readers:?}");
    assert!(classroom.occupied > 100 && readers.occupied >= 4);
    assert!(classroom.either_rest * 2 > classroom.occupied);
    assert!(
        classroom.both_rest > 0
            && classroom.both_high > 0
            && classroom.planted > 0
            && classroom.lap > 0
    );
    assert!(readers.either_rest * 2 >= readers.occupied);
}

#[test]
fn relaxed_students_still_have_free_gestures_and_anatomical_reaches() {
    sample(30);
}

#[test]
#[ignore = "seated arm fit in shared rows"]
fn study_hands_population() {
    sample(192);
}

#[test]
fn a_blocked_reader_can_rest_one_arm_outside_either_pad() {
    use crate::scene::procedural_indoor::objects::chairs::parameters_at;

    // Same seated readers, mirrored free arms. Both previously held the
    // free hand well above the book for lack of a path over the armrest.
    for (seed, id, arm) in [(119, 107, 1), (200, 79, 0)] {
        let load = |version| {
            IndoorManifest::furnished_fixture(version, seed, IndoorLayout::Classroom, 0.65, 0.75)
                .unwrap()
        };
        let before = load(540);
        let after = load(541);
        super::super::super::validate(&after).unwrap();
        let previous = before.humans.iter().find(|h| h.id == id).unwrap();
        let reader = after
            .humans
            .iter()
            .find(|h| h.seed == previous.seed)
            .unwrap();
        assert_eq!(reader.chair, previous.chair);
        assert!(reader
            .pose_program
            .as_ref()
            .unwrap()
            .page_target_m()
            .is_some());
        let chair = &after.objects[reader.chair.unwrap()];
        let table = &after.objects[chair.interaction_target.unwrap()];
        let top = table.position.y + table.size.y - reader.position.y;
        let (_, pad) = parameters_at(chair, after.generator_version)
            .arm_pad_bounds(chair, after.generator_version)
            .unwrap();
        let side = [-1., 1.][arm];
        let wrist = 7 + 4 * arm;
        let other = 5 + 4 * (1 - arm);
        let fingers = 2. * reader.joints[wrist + 1] - reader.joints[wrist];
        assert!(previous.joints[wrist].y > top + 0.12);
        assert!(reader.joints[wrist].y < top - 0.08);
        assert!(side * fingers.x > pad.x + 0.02);
        assert_eq!(
            &reader.joints[other..other + 4],
            &previous.joints[other..other + 4]
        );
        assert_eq!(&reader.joints[13..], &previous.joints[13..]);
        check_arm_lengths(reader);
    }
}

#[test]
fn a_forearm_can_turn_over_either_end_of_a_padded_seat() {
    use crate::scene::procedural_indoor::objects::chairs::parameters_at;

    // At both desks a hand used to fall on the far side of the armrest.
    // Compare the same readers even when the room gains a separate prop.
    for (seed, wearer, arm) in [
        (200, 14_871_205_415_771_425_292, 0),
        (225, 17_794_712_366_797_901_491, 1),
        (351, 13_005_644_320_297_332_033, 1),
    ] {
        let load = |version| {
            IndoorManifest::furnished_fixture(version, seed, IndoorLayout::Classroom, 0.65, 0.75)
                .unwrap()
        };
        let old = load(543);
        let room = load(544);
        super::super::super::validate(&room).unwrap();
        let first = &old.humans[old.wearer_index(wearer)];
        let reader = &room.humans[room.wearer_index(wearer)];
        assert_eq!(reader.chair, first.chair);
        assert_eq!(reader.position, first.position);
        assert_eq!(&reader.joints[13..], &first.joints[13..]);
        let k = 5 + 4 * arm;
        let other = 5 + 4 * (1 - arm);
        assert_eq!(
            &reader.joints[other..other + 4],
            &first.joints[other..other + 4]
        );
        assert_eq!(reader.joints[k], first.joints[k]);
        assert!(reader
            .pose_program
            .as_ref()
            .unwrap()
            .page_target_m()
            .is_some());
        let chair = &room.objects[reader.chair.unwrap()];
        let (lo, hi) = parameters_at(chair, room.generator_version)
            .arm_pad_bounds(chair, room.generator_version)
            .unwrap();
        let [shoulder, elbow, wrist] = [k, k + 1, k + 2].map(|j| reader.joints[j]);
        assert!(
            elbow.x.abs() + 0.025 < first.joints[k + 1].x.abs(),
            "{seed} elbow {elbow:?}"
        );
        assert!(wrist.z < lo.z && wrist.y < hi.y, "{seed} wrist {wrist:?}");
        let angle = (elbow - shoulder).normalize().x.abs();
        assert!(angle < 0.65);
        check_arm_lengths(reader);
    }
}

#[test]
fn a_reader_with_two_armrests_can_lower_both_hands() {
    // A change in the first occupant that fits can renumber the entire
    // class. Locate the reader by the arm supports and the actual page.
    let mut padded = 0;
    let mut lowered = 0;
    for seed in 100..356 {
        let room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Classroom, 0.65, 0, 0.75)
                .unwrap();
        super::super::super::validate(&room).unwrap();
        for h in &room.humans {
            let Some(seat) = h.chair.map(|i| &room.objects[i]) else {
                continue;
            };
            if !h
                .pose_program
                .as_ref()
                .is_some_and(|p| p.page_target_m().is_some())
                || crate::scene::procedural_indoor::objects::chairs::parameters_at(
                    seat,
                    room.generator_version,
                )
                .arm_pad(seat, room.generator_version)
                .is_none()
            {
                continue;
            }
            let table = &room.objects[seat.interaction_target.unwrap()];
            let top = table.position.y + table.size.y - h.position.y;
            padded += 1;
            lowered += usize::from([7, 11].iter().all(|&k| h.joints[k].y < top + 0.11));
            check_arm_lengths(h);
        }
    }
    assert!(
        padded >= 4 && lowered * 4 >= padded * 3,
        "{lowered}/{padded}"
    );
}
