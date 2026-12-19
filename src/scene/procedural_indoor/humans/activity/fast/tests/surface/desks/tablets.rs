//! A writing tablet belongs to one side of a chair. A listener should not
//! reach through it, even if the work surface on the next row looks close.
use super::*;
use crate::scene::procedural_indoor::{
    humans::poses::contact_tests::{contact_at, upper_contact},
    objects::{self, chairs::TeachingSeat},
    program::STUDY_PLACES_VERSION,
};

#[test]
fn both_handed_writing_chairs_leave_room_for_their_occupant() {
    let mut sides = [0; 2];
    let mut original_hits = 0;
    for (layout, seed) in [
        (IndoorLayout::Mixed, 232),
        (IndoorLayout::LectureHall, 2),
        (IndoorLayout::Classroom, 4),
        (IndoorLayout::Classroom, 19),
        (IndoorLayout::Classroom, 39),
        (IndoorLayout::Classroom, 43),
        (IndoorLayout::Classroom, 44),
        (IndoorLayout::Classroom, 47),
        (IndoorLayout::Classroom, 58),
    ] {
        let (density, people) = if layout == IndoorLayout::Mixed {
            (0.7, 0.7)
        } else {
            (0.65, 0.75)
        };
        let s = IndoorManifest::generate_with_humans(seed, layout, density, 0, people).unwrap();
        humans::validate(&s).unwrap();
        for person in &s.humans {
            let Some(seat) = person
                .chair
                .map(|id| &s.objects[id])
                .filter(|o| o.kind == ObjectKind::Chair && o.variant == 10)
            else {
                continue;
            };
            let p = TeachingSeat::sample(seat);
            let t = p.tablet.unwrap();
            sides[usize::from(t.left_handed)] += 1;
            assert!(seat.interaction_target.is_none() && person.worktop_contact.is_none());
            assert_eq!(seat.position, person.position);
            assert!((seat.yaw - person.yaw).abs() < 1e-5);
            if let Some(arm) = person.pose_program.as_ref().and_then(|p| p.tablet_arm) {
                assert_eq!(arm.left_handed, t.left_handed);
                assert!(!humans::poses::lap::palm_down(
                    person,
                    &person.joints,
                    arm.index()
                ));
            }
            let body = humans::build_human(person);
            let hit = |version| {
                upper_contact(
                    p.seat_height_metres,
                    &objects::build_object_at_version(seat, None, version),
                    &body,
                )
            };
            original_hits += usize::from(hit(STUDY_PLACES_VERSION - 1));
            assert!(
                !hit(s.generator_version),
                "{layout:?} {seed}, seat {} actor {}",
                seat.id,
                person.id
            );
        }
    }
    println!("Writing chair regressions right/left={sides:?} original top on fitted pose={original_hits}");
    assert!(sides[0] > 10 && sides[1] > 0 && original_hits > 6);
}

#[test]
fn a_writing_support_must_belong_to_the_actual_chair() {
    let mut s =
        IndoorManifest::generate_with_humans(2, IndoorLayout::LectureHall, 0.65, 0, 0.75).unwrap();
    humans::validate(&s).unwrap();
    let actor = s
        .humans
        .iter()
        .position(|h| {
            h.pose_program
                .as_ref()
                .is_some_and(|p| p.tablet_arm.is_some())
        })
        .unwrap();
    let p = s.humans[actor].pose_program.as_ref().unwrap();
    let arm = p.tablet_arm.unwrap();
    let set = |s: &mut IndoorManifest, next| {
        s.humans[actor].pose_program.as_mut().unwrap().tablet_arm = Some(next)
    };
    for changed in [
        humans::poses::TabletArm {
            left_handed: !arm.left_handed,
            ..arm
        },
        humans::poses::TabletArm {
            height_m: arm.height_m + 0.05,
            ..arm
        },
        humans::poses::TabletArm {
            lower_xz: arm.lower_xz - Vec2::X * 0.03,
            ..arm
        },
    ] {
        set(&mut s, changed);
        assert!(humans::validate(&s).unwrap_err().contains("writing arm"));
    }
    set(&mut s, arm);
    humans::validate(&s).unwrap();
}

#[test]
fn both_writing_arms_survive_the_full_seated_motion() {
    let result = survey([
        (IndoorLayout::LectureHall, 2),
        (IndoorLayout::Classroom, 77),
        (IndoorLayout::Classroom, 197),
    ]);
    assert!(result.left > 0 && result.animated > result.left && result.moving > 0);
    assert_eq!(result.contact, 0);
}

#[test]
#[ignore = "dressed triangle crossings above the seat throughout a full classroom motion sweep"]
fn tablet_pose_survey() {
    let result =
        survey((0..192).flat_map(|seed| {
            [IndoorLayout::Classroom, IndoorLayout::LectureHall].map(|l| (l, seed))
        }));
    assert!(result.left > 30 && result.animated > 200);
    assert!(result.moving * 3 > result.animated);
    assert!(
        result.lifted > result.fitted / 12 && result.lifted < result.fitted / 2,
        "{result:?}"
    );
    assert_eq!(result.contact, 0);
}

#[derive(Debug, Default)]
struct Survey {
    fitted: usize,
    left: usize,
    animated: usize,
    moving: usize,
    lifted: usize,
    frames: usize,
    contact: usize,
}

fn survey(rooms: impl IntoIterator<Item = (IndoorLayout, u64)>) -> Survey {
    let mut out = Survey::default();
    for (layout, seed) in rooms {
        let mut scene = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.75).unwrap();
        let tablet = |o: &crate::scene::procedural_indoor::layout::IndoorObject| {
            o.kind == ObjectKind::Chair && o.variant == 10
        };
        if !scene
            .humans
            .iter()
            .any(|h| h.chair.is_some_and(|id| tablet(&scene.objects[id])))
        {
            continue;
        }
        let g = prepare_seated_motion(&mut scene, true);
        for (h, b) in scene.humans.iter().zip(&g.humans) {
            let Some(id) = h.chair.filter(|&id| tablet(&scene.objects[id])) else {
                continue;
            };
            let seat = &scene.objects[id];
            let chair = &g.objects[id];
            let p = TeachingSeat::sample(seat);
            out.fitted += 1;
            let arm = usize::from(!p.tablet.unwrap().left_handed);
            let k = 6 + 4 * arm;
            out.lifted += usize::from(h.joints[k + 1].y - h.joints[k].y > 0.06);
            let active = scene
                .supported_activities
                .iter()
                .find(|a| a.actor_id == h.id);
            let mut contact = upper_contact(p.seat_height_metres, chair, b);
            if let Some(a) = active {
                out.left += usize::from(p.tablet.unwrap().left_handed);
                out.animated += 1;
                let mut paths = [vec![], vec![]];
                let mut reach = 0_f32;
                for step in 0..=20 {
                    let f = b.fast_clip.as_ref().unwrap().at(a.phase(step as f32 / 20.));
                    for (arm, points) in paths.iter_mut().enumerate() {
                        let p = f.joints[7 + arm * 4];
                        for &q in points.iter() {
                            reach = reach.max(p.distance(q));
                        }
                        points.push(p);
                    }
                    out.frames += 1;
                    contact |= contact_at(p.seat_height_metres, chair, b, Some(&f));
                }
                out.moving += usize::from(reach > 0.08);
            }
            if contact {
                out.contact += 1;
                println!(
                    "Tablet contact {layout:?} seed={seed} chair={id} actor={} animated={}",
                    h.id,
                    active.is_some()
                );
            }
        }
    }
    println!("Writing seats {out:?}");
    out
}
