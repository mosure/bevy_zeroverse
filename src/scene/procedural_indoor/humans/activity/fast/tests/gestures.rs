use super::*;

#[test]
fn standing_phrases_vary_through_time_and_replay_from_the_manifest() {
    let mut room =
        IndoorManifest::generate_with_humans(93000, IndoorLayout::OpenOffice, 0.65, 0, 1.).unwrap();
    let h = &room.humans[0];
    let mut counts = [0_u32; 10];
    let mut hands = [0_u32; 2];
    for action in [Action::Converse, Action::Wave, Action::Reach] {
        for seed in 0..256 {
            let frames = [40, 160, 1200][seed as usize % 3];
            let mut a = take(action);
            a.actor_id = h.id;
            a.lead = if seed % 2 == 0 { 1. } else { -1. };
            a.sample_gestures(seed, h, frames, 399);
            let g = a.gestures.as_ref().unwrap();
            assert!(g.valid(&a, frames, &room));
            assert_eq!(
                g,
                &GestureSequence::sample(&a, seed ^ h.seed.rotate_left(31), frames, 399).unwrap()
            );
            let json = serde_json::to_string(&a).unwrap();
            assert_eq!(a, serde_json::from_str(&json).unwrap());
            if frames == 1200 {
                assert!(g.strokes.len() >= 9);
                assert!(g
                    .strokes
                    .windows(2)
                    .any(|w| (w[0].duration_s - w[1].duration_s).abs() > 0.15));
            }
            for s in &g.strokes {
                counts[s.kind as usize] += 1;
                hands[usize::from(s.right_lead)] += 1;
                if action == Action::Wave {
                    assert_eq!(s.right_lead, a.lead > 0.);
                }
            }
            for w in g.strokes.windows(2) {
                let end = w[0].start_s + w[0].duration_s;
                assert!(w[1].start_s - end >= 0.31);
                assert!(g.at((end + w[1].start_s) * 0.5).is_none());
            }
        }
    }
    eprintln!("GESTURE_SAMPLE stroke_counts={counts:?} lead_hands={hands:?}");
    assert!(
        counts.iter().enumerate().all(|(i, &n)| {
            n > if i == StrokeKind::Sweep as usize {
                100
            } else {
                200
            }
        }) && hands.iter().all(|&n| n > 1500)
    );
    let mut cfg = policy();
    cfg.locomotion_fraction = 0.;
    cfg.prompt_sampling.gesture = 20.;
    let mut old = room.clone();
    old.generator_version = 375;
    select(&mut old, &cfg);
    select(&mut room, &cfg);
    let mut now = room.fast_human_motion.clone().unwrap();
    assert!(now.actors.iter().any(|a| a.gestures.is_some()));
    for a in &mut now.actors {
        verify_and_strip_face(&room, a, now.frames);
        a.gestures = None;
    }
    assert_eq!(now, old.fast_human_motion.unwrap());
    let mut a = room
        .fast_human_motion
        .as_ref()
        .unwrap()
        .actors
        .iter()
        .find(|a| a.gestures.is_some())
        .unwrap()
        .clone();
    let mut g = a.gestures.take().unwrap();
    g.strokes[0].duration_s = f32::NAN;
    assert!(!g.valid(&a, cfg.frames, &room));
}

#[test]
fn listener_selection_respects_sightlines_sections_heading_and_moving_people() {
    let mut room =
        IndoorManifest::generate_with_humans(93000, IndoorLayout::OpenOffice, 0.65, 0, 1.).unwrap();
    let mut blocker = room.objects[0].clone();
    room.envelope = None;
    room.program = None;
    room.objects.clear();
    room.humans = vec![
        sample_person(
            111,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingConversation,
            None,
            false,
        ),
        sample_person(
            222,
            1,
            Vec3::new(0., 0., -2.2),
            PI,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        ),
    ];
    let listener = |scene: &IndoorManifest, action: Option<Action>| {
        let mut a = take(Action::Converse);
        a.sample_gestures(97, &scene.humans[0], 160, 399);
        let mut takes = vec![a];
        if let Some(action) = action {
            let mut peer = take(action);
            peer.actor_id = 1;
            takes.push(peer);
        }
        gesture::assign_listeners(scene, &mut takes);
        takes[0].gestures.as_ref().unwrap().listener
    };
    assert_eq!(listener(&room, None).unwrap().actor_id, 1);
    for action in [
        Action::Walk,
        Action::Bend,
        Action::FloorReach,
        Action::PickUp,
    ] {
        assert!(listener(&room, Some(action)).is_none());
    }
    room.humans[1].chair = Some(0);
    assert!(listener(&room, None).is_some());
    room.indoor_motion =
        Some(crate::scene::procedural_indoor::motion::IndoorMotionReport::new(default()));
    assert!(listener(&room, None).is_none());
    room.humans[1].chair = None;
    room.humans[1].neighbor = true;
    assert!(listener(&room, None).is_none());
    room.humans[1].neighbor = false;
    room.humans[0].yaw = PI;
    assert!(listener(&room, None).is_none());
    room.humans[0].yaw = 0.;
    blocker.position = Vec3::new(0., 1.4, -1.0);
    blocker.yaw = 0.;
    blocker.size = Vec3::new(0.9, 2.6, 0.22);
    room.objects.push(blocker);
    assert!(listener(&room, None).is_none());
}

#[test]
fn furnished_social_rooms_admit_gestures_toward_visible_people() {
    use crate::scene::procedural_indoor::{motion, preparation::SceneGeometry};

    let mut cfg = policy();
    cfg.locomotion_fraction = 0.;
    cfg.prompt_sampling.gesture = 12.;
    let mut social = 0;
    let mut visible = 0;
    let mut example = None;
    for layout in [
        IndoorLayout::OpenOffice,
        IndoorLayout::Coworking,
        IndoorLayout::Lounge,
        IndoorLayout::Cafe,
    ] {
        for seed in 93000..93016 {
            let mut room =
                IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.85).unwrap();
            stage(&mut room, &cfg);
            select(&mut room, &cfg);
            let actors = &room.fast_human_motion.as_ref().unwrap().actors;
            social += actors
                .iter()
                .filter(|t| matches!(t.action, Action::Converse | Action::Wave))
                .count();
            let targets: Vec<_> = actors
                .iter()
                .filter_map(|t| Some((t.actor_id, t.gestures.as_ref()?.listener?.actor_id)))
                .collect();
            visible += targets.len();
            if example.is_some() || targets.is_empty() {
                continue;
            }
            room.sample_cameras(1).unwrap();
            let (mut g, _) = bevy::tasks::block_on(SceneGeometry::build(&room));
            motion::prepare(&mut room, &mut g);
            let m = room.fast_human_motion.as_ref().unwrap();
            m.validate(&room).unwrap();
            for t in &m.actors {
                if let Some(l) = t.gestures.as_ref().and_then(|g| g.listener) {
                    assert!(targets.contains(&(t.actor_id, l.actor_id)));
                    let i = room.humans.iter().position(|h| h.id == t.actor_id).unwrap();
                    assert!(g.humans[i].fast_clip.is_some());
                    example = Some((layout, seed, t.actor_id, l.actor_id));
                    break;
                }
            }
        }
    }
    eprintln!(
        "GESTURE_SOCIAL rooms=64 social={social} visible={visible} admitted_example={example:?}"
    );
    assert!(example.is_some() && visible < social);
}

#[test]
fn fitted_gestures_keep_both_soles_planted_and_lead_the_hand_with_the_head() {
    let mut peak_speed = 0_f32;
    let mut max_bone_error = 0_f32;
    for seed in [13, 34, 74, 115, 241] {
        let h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingConversation,
            None,
            false,
        );
        let body = build_human(&h);
        let j = &body.local_joints;
        for (action, kind) in [
            (Action::Wave, StrokeKind::ForearmWave),
            (Action::Wave, StrokeKind::WristWave),
            (Action::Converse, StrokeKind::Beat),
            (Action::Converse, StrokeKind::OfferPalm),
            (Action::Converse, StrokeKind::OpenHands),
            (Action::Converse, StrokeKind::Sweep),
            (Action::Converse, StrokeKind::Point),
            (Action::Converse, StrokeKind::Measure),
            (Action::Wave, StrokeKind::Greeting),
            (Action::Reach, StrokeKind::Reach),
        ] {
            let mut a = take(action);
            let target = j[4] + Vec3::new(-0.55, -0.14, -2.3);
            let mut g = GestureSequence::sample(&a, seed, 160, 399).unwrap();
            g.listener = (action != Action::Reach).then_some(Listener {
                actor_id: 3,
                head_local_m: target,
            });
            g.strokes = vec![Stroke {
                kind,
                start_s: 1.,
                duration_s: 2.,
                peak_fraction: 0.43,
                hold_fraction: 0.20,
                right_lead: true,
                width: 0.62,
                height: 0.62,
                wave_arc: None,
                carry_into_next: 0.,
                other_hand: if matches!(kind, StrokeKind::OpenHands | StrokeKind::Measure) {
                    0.88
                } else {
                    0.15
                },
            }];
            a.gestures = Some(g);
            let clip = a.clip(120, &h, &body);
            if kind == StrokeKind::Greeting {
                let mut held = a.clone();
                held.gestures.as_mut().unwrap().strokes[0].hold_fraction = 0.34;
                let longer = held.clip(120, &h, &body);
                // Same lift, later release of the right wrist, same rest.
                assert_eq!(clip.0[40].joints, longer.0[40].joints);
                assert!(longer.0[52].joints[11].y > clip.0[52].joints[11].y + 0.05);
                assert_eq!(clip.0[60].joints, longer.0[60].joints);
            }
            let rest = &clip.0[0];
            assert_eq!(rest.joints, clip.0.last().unwrap().joints);
            assert_eq!(rest.head, clip.0.last().unwrap().head);
            for (i, f) in clip.0.iter().enumerate() {
                for k in [0, 13, 14, 15, 16, 17, 18, 19, 20] {
                    assert_eq!(f.joints[k], j[k]);
                    assert_eq!(f.bones[k], Mat4::IDENTITY);
                }
                assert!(f
                    .bones
                    .iter()
                    .all(|m| m.is_finite() && (0.998..1.002).contains(&m.determinant())));
                for k in [5, 6, 7, 9, 10, 11] {
                    let error =
                        (f.joints[k].distance(f.joints[k + 1]) - j[k].distance(j[k + 1])).abs();
                    max_bone_error = max_bone_error.max(error);
                    if i > 0 && matches!(k, 7 | 11) {
                        peak_speed =
                            peak_speed.max(20. * clip.0[i - 1].joints[k].distance(f.joints[k]));
                    }
                }
            }
            let peak = &clip.0[41];
            assert!(peak.joints[11].distance(rest.joints[11]) > 0.18);
            assert!(clip.0[24].joints[11].distance(rest.joints[11]) < 0.001);
            if action == Action::Reach {
                let towards = (peak.joints[11] - peak.joints[4]).normalize();
                assert!(peak.head.mul_vec3(Vec3::NEG_Z).dot(towards) > 0.88);
                assert!(clip.0[24].head.angle_between(rest.head) > 0.04);
            } else {
                assert!(
                    (peak.head * Vec3::NEG_Z).dot((target - peak.joints[4]).normalize()) > 0.985
                );
            }
            if matches!(kind, StrokeKind::OpenHands | StrokeKind::Measure) {
                assert!(peak.joints[7].distance(rest.joints[7]) > 0.15);
            }
            if kind == StrokeKind::Measure {
                let width = |i: usize| clip.0[i].joints[7].distance(clip.0[i].joints[11]);
                assert!(width(46) > width(37) + 0.075);
            }
        }
    }
    eprintln!(
        "GESTURE_FIT max_bone_error_m={max_bone_error:.8} peak_wrist_speed_mps={peak_speed:.4}"
    );
    assert!(max_bone_error < 0.0003 && peak_speed < 3.2);
}

#[test]
fn sampled_strokes_keep_hands_outside_the_face_and_avoid_joint_flips() {
    let mut min_hand_to_head = f32::INFINITY;
    let mut max_head_step = 0_f32;
    let mut max_arm_step = 0_f32;
    for seed in 0..24 {
        let h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingPresenting,
            None,
            false,
        );
        let body = build_human(&h);
        for action in [Action::Converse, Action::Wave, Action::Reach] {
            let mut a = take(action);
            a.lead = if seed % 2 == 0 { -1. } else { 1. };
            a.frequency_hz = if action == Action::Reach { 0.38 } else { 0.69 };
            a.sample_gestures(339, &h, 160, 399);
            let clip = a.clip(160, &h, &body);
            for (index, pair) in clip.0.windows(2).enumerate() {
                let (older, f) = (&pair[0], &pair[1]);
                max_head_step = max_head_step.max(older.head.angle_between(f.head));
                for k in [5, 9] {
                    for joint in k..k + 3 {
                        let previous = older.bones[joint].to_scale_rotation_translation().1;
                        let next = f.bones[joint].to_scale_rotation_translation().1;
                        let delta = previous.angle_between(next);
                        assert!(delta < 0.90, "seed {seed} {action:?} frame {index} bone {joint} delta {delta}, stroke {:?}", a.gestures.as_ref().unwrap().at(index as f32/20.));
                        max_arm_step = max_arm_step.max(delta);
                    }
                    let wrist = f.joints[k + 2];
                    let fingers = f.joints[k + 3] - wrist;
                    let nearest = ((f.joints[4] - wrist).dot(fingers) / fingers.length_squared())
                        .clamp(0., 1.);
                    min_hand_to_head =
                        min_hand_to_head.min((wrist + nearest * fingers).distance(f.joints[4]));
                }
            }
        }
    }
    eprintln!("GESTURE_SAFETY min_hand_to_head_m={min_hand_to_head:.3} max_head_step_rad={max_head_step:.3} max_arm_step_rad={max_arm_step:.3}");
    assert!(min_hand_to_head > 0.15);
    assert!(max_head_step < 0.75 && max_arm_step < 0.90);
}

#[test]
#[ignore = "paired timing of the same fitted arms and source frames"]
fn paired_standing_gesture_clip_cost() {
    use std::{hint::black_box, time::Instant};
    let h = sample_person(
        422,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingConversation,
        None,
        false,
    );
    let body = build_human(&h);
    for frames in [160, 1200] {
        let mut ms = [vec![], vec![]];
        for round in 0..40 {
            let old = take([Action::Converse, Action::Wave, Action::Reach][round % 3]);
            let mut current = old.clone();
            current.sample_gestures(round as u64, &h, frames, 399);
            let arms = [old, current];
            for index in [round % 2, 1 - round % 2] {
                let start = Instant::now();
                let clip = black_box(arms[index].clip(frames, &h, &body));
                ms[index].push(start.elapsed().as_secs_f64() * 1000.);
                assert_eq!(clip.0.len(), frames);
            }
        }
        let stats = ms.map(|mut v| {
            v.sort_by(f64::total_cmp);
            [v[20], v[37]]
        });
        eprintln!(
            "GESTURE_COST frames={frames} previous_ms={:?} current_ms={:?}",
            stats[0], stats[1]
        );
    }
}

#[test]
fn blocked_walkers_respect_listeners_and_allowed_actions_across_clip_lengths() {
    let mut room =
        IndoorManifest::generate_with_humans(94301, IndoorLayout::Cafeteria, 0.65, 0, 0.85)
            .unwrap();
    let h = room.humans[0].clone();
    let peer = Listener {
        actor_id: room.humans[1].id,
        head_local_m: Vec3::new(0., 1.5, -2.),
    };
    let mut cases = [0; 2];
    for seed in 0..48 {
        room.seed = seed;
        let frames = [40, 160, 1200][seed as usize % 3];
        let attempt = |listener, allowed: &[Action]| {
            let mut t = walking::walk_version(&h, seed, 459);
            t.wait_in_place(&room, &h, frames, listener, allowed);
            assert!(t.route.is_empty() && t.walking_form.is_none() && t.gaze_lead_seconds == 0.);
            assert!(allowed.contains(&t.action));
            if let Some(g) = &t.gestures {
                assert!(g.valid(&t, frames, &room));
                assert_eq!(g.listener, listener);
            }
            t
        };
        let all = [Action::Converse, Action::Look, Action::Reach];
        let social = attempt(Some(peer), &all);
        assert_eq!(social.action, Action::Converse);
        let single = attempt(None, &all);
        assert_eq!(single, attempt(None, &all));
        assert!(matches!(single.action, Action::Look | Action::Reach));
        cases[usize::from(single.action == Action::Look)] += 1;
        let stretch = attempt(None, &[Action::Converse, Action::Reach]);
        assert_eq!(stretch.action, Action::Reach);
        assert_eq!(
            stretch,
            serde_json::from_str(&serde_json::to_string(&stretch).unwrap()).unwrap()
        );
        let old = attempt(None, &[Action::Converse, Action::Look]);
        assert_eq!(old.action, Action::Converse);
    }
    assert!(cases.into_iter().all(|n| n >= 10));
}
