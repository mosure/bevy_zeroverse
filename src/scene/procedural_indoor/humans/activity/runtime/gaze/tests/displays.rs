use super::*;
use crate::scene::procedural_indoor::{
    envelope::ray_triangle, layout::IndoorLayout, materials::Surface, objects,
};

/// Exercise the fitted eye centres against the emitted glass, including
/// head inclination, eyelid animation and the actor's actual body cycle.
fn desk_looks(rooms: u64) {
    let config = crate::human_motion::HumanMotionConfig {
        engine: crate::human_motion::HumanMotionEngine::Procedural,
        max_actors: 16,
        fraction: 1.,
        locomotion_fraction: 0.,
        frames: 160,
        ..default()
    };
    let mut people = 0;
    let mut small = 0;
    let mut total = 0;
    let mut turns = 0;
    let mut hits = [0; 2];
    let mut errors = [0.; 2];
    for layout in [
        IndoorLayout::Coworking,
        IndoorLayout::OpenOffice,
        IndoorLayout::Conference,
    ] {
        for seed in 543..543 + rooms {
            let mut room = IndoorManifest::generate_with_humans(seed, layout, 0.52, 0, 1.).unwrap();
            fast::select(&mut room, &config);
            for a in &room.supported_activities {
                let h = room.humans.iter().find(|h| h.id == a.actor_id).unwrap();
                if h.pose != HumanPoseKind::SeatedWorking
                    || h.pose_program
                        .as_ref()
                        .is_none_or(|p| p.seated_focus_m.is_none())
                    || a.facial_motion.is_none()
                {
                    continue;
                }
                let desk = room.objects[h.chair.unwrap()].interaction_target.unwrap();
                let mut displays = vec![];
                let world_to_actor = h.transform().to_matrix().inverse();
                for o in room.objects.iter().filter(|o| {
                    o.support == Some(desk)
                        && matches!(
                            o.kind,
                            objects::ObjectKind::Monitor | objects::ObjectKind::Laptop
                        )
                }) {
                    let transform = world_to_actor * o.transform().to_matrix();
                    let mut glass = vec![];
                    for ((s, _), g) in &objects::build_manifest_object(&room, o).parts {
                        if *s == Surface::Screen {
                            glass.extend(g.indices.as_chunks::<3>().0.iter().map(|f| {
                                f.map(|i| {
                                    transform.transform_point3(g.positions[i as usize].into())
                                })
                            }));
                        }
                    }
                    assert!(!glass.is_empty());
                    displays.push(glass);
                }
                assert!(!displays.is_empty());
                let mut body = body::build_for_scene(&room, h);
                let centres = body.facial_rig.as_ref().unwrap().eyes;
                let actor = Participant::new(a.clone(), &mut body, h).unwrap();
                let gaze = actor.gaze.as_deref().unwrap();
                let work = gaze.work.as_ref().unwrap();
                assert!(matches!(work.kind, facial::WorkFocus::Display));
                let mut baseline = Gaze::fit(
                    &body,
                    a.facial_motion.unwrap(),
                    actor.face_timeline.as_deref(),
                    false,
                )
                .unwrap();
                baseline.work = None;
                people += 1;
                let mut frame = actor.clip.0[0].clone();
                for i in 0..=96 {
                    let t = i as f32 / 96.;
                    actor.clip.sample_into(a.phase(t) / TAU, &mut frame);
                    let eyes = centres.map(|p| frame.bones[4].transform_point3(p));
                    let from = (eyes[0] + eyes[1]) * 0.5;
                    let delta = (angles(frame.head.inverse() * (work.point - from))
                        - gaze.rest_angles)
                        .length();
                    let target = |g: &Gaze| g.target(&actor.clip, t, &frame, Some(a));
                    let directions = [target(&baseline), target(gaze)];
                    if delta >= 0.29 {
                        assert!(directions[0].distance(directions[1]) < 1e-5);
                        turns += 1;
                    }
                    for (k, d) in directions.into_iter().enumerate() {
                        let focus = from + frame.head * d;
                        if delta < 0.16 {
                            errors[k] +=
                                (focus - from).angle_between(work.point - from).to_degrees();
                        }
                        hits[k] += usize::from(displays.iter().any(|glass| {
                            eyes.iter().all(|eye| {
                                glass.iter().any(|triangle| {
                                    ray_triangle(*eye, (focus - *eye).normalize(), *triangle)
                                        .is_some()
                                })
                            })
                        }));
                    }
                    small += usize::from(delta < 0.16);
                    total += 1;
                }
            }
        }
    }
    let mean = errors.map(|deg| deg / small as f32);
    println!("desk focus {people} actors, {small} small turns mean angular errors (degrees) {mean:?}, {turns} wider glances unchanged, both eyes intersect glass {hits:?}/{total}");
    assert!(people > 0 && small > 0);
    assert!(errors[1] < errors[0] * 0.70);
    assert!(hits[1] > hits[0]);
    if rooms >= 64 {
        // Keep both task attention and intentional look-away moments.
        assert!(people >= 40 && turns > total / 20 && total - hits[1] > total / 20);
    }
}

#[test]
fn seated_glances_steady_on_fitted_screens() {
    desk_looks(3);
}

#[test]
#[ignore = "192-room comparison of animated gaze against emitted screen triangles"]
fn display_gaze_census() {
    desk_looks(64);
}
