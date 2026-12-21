use super::*;

#[test]
fn cardio_effort_and_attention_are_seeded_and_legacy_recipes_replay() {
    let mut means = [[0.0; 2]; 2];
    let mut counts = [0; 3];
    for (station, action) in [
        SupportedAction::Pedal { rocking_angle: 0. },
        SupportedAction::BeltWalk,
    ]
    .into_iter()
    .enumerate()
    {
        for seed in 0..512 {
            for energetic in [0, 1] {
                let sample = || CardioForm::sample(action, energetic as f32, &mut stream(seed, 91));
                let (form, frequency) = sample();
                assert_eq!(sample(), (form, frequency));
                assert!((0.64..1.42).contains(&frequency));
                means[station][energetic] += frequency / 512.;
                counts[form.attention as usize] += 1;
            }
        }
        assert!(means[station][1] > means[station][0] + 0.10);
    }
    assert!(counts.iter().all(|&n| n > 180));
    for layout in [IndoorLayout::FitnessRoom, IndoorLayout::CyclingStudio] {
        let mut room = IndoorManifest::generate_with_humans(93000, layout, 0.65, 0, 1.).unwrap();
        let cfg = HumanMotionConfig {
            max_actors: 16,
            locomotion_fraction: 0.,
            ..policy()
        };
        select(&mut room, &cfg);
        let activities = room.supported_activities.clone();
        select(&mut room, &cfg);
        assert_eq!(activities, room.supported_activities);
        let a = activities.iter().find(|a| a.cardio_form.is_some()).unwrap();
        let h = room.humans.iter().find(|h| h.id == a.actor_id).unwrap();
        let mut invalid = a.clone();
        invalid.cardio_form.as_mut().unwrap().effort = 1.01;
        assert!(!invalid.fits_actor(h));
        invalid.cardio_form.as_mut().unwrap().effort = f32::NAN;
        assert!(!invalid.fits_actor(h));
        assert!(a.fits_actor(h));
        assert_eq!(
            serde_json::from_value::<SupportedActivity>(serde_json::to_value(a).unwrap()).unwrap(),
            *a
        );
        room.generator_version = 372;
        select(&mut room, &cfg);
        let old = room
            .supported_activities
            .iter()
            .find(|s| s.actor_id == a.actor_id)
            .unwrap();
        assert!(old.cardio_form.is_none());
        assert_eq!(old.start_cycle, a.start_cycle);
        let json = serde_json::to_value(old).unwrap();
        assert!(json.get("cardio_form").is_none());
        assert_eq!(
            serde_json::from_value::<SupportedActivity>(json).unwrap(),
            *old
        );
    }
    eprintln!(
        "CARDIO_POLICY {}",
        serde_json::json!({"attention_counts":counts,"mean_cadence_hz":means})
    );
}

#[test]
fn cardio_preserves_installed_contacts_and_couples_arms_to_the_fitted_stride() {
    let mut strokes = [0_usize; 2];
    let mut bodies = [0; 2];
    let mut samples = 0;
    let mut link_error = 0.0_f32;
    let mut shoulder_m = Vec::new();
    let mut hand_m = Vec::new();
    for (station, layout) in [IndoorLayout::CyclingStudio, IndoorLayout::FitnessRoom]
        .into_iter()
        .enumerate()
    {
        'cohort: for seed in 93000..93096 {
            let room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 1.).unwrap();
            for h in &room.humans {
                let Some(mut a) = SupportedActivity::sample(h, 1.) else {
                    continue;
                };
                if !matches!(
                    (station, a.action),
                    (0, SupportedAction::Pedal { .. }) | (1, SupportedAction::BeltWalk)
                ) {
                    continue;
                }
                let body = build_human(h);
                let rest = &body.local_joints;
                if !fit_pedals(&mut a, h, rest) {
                    continue;
                }
                if let SupportedAction::Pedal { rocking_angle } = a.action {
                    // A fitted crank now allows most riders a full turn. Sample
                    // both travel regimes deliberately, independent of seed order.
                    let kind = usize::from(rocking_angle != 0.);
                    if strokes[kind] == 6 {
                        continue;
                    }
                    strokes[kind] += 1;
                }
                let control = Clip::new(&a, h, &body);
                let mut max_shoulder = 0.0_f32;
                let mut max_hand = 0.0_f32;
                for (effort, attention) in [
                    (0.12, CardioAttention::Ahead),
                    (0.52, CardioAttention::LookAside),
                    (0.95, CardioAttention::LookDown),
                ] {
                    a.cardio_form = Some(CardioForm { effort, attention });
                    let clip = Clip::new(&a, h, &body);
                    assert_eq!(clip.0[0].joints, clip.0.last().unwrap().joints);
                    assert_eq!(clip.0[0].bones, clip.0.last().unwrap().bones);
                    let initial = clip.0[0].head * body.local_head_rotation.inverse();
                    let (yaw, pitch, _) = initial.to_euler(EulerRot::YXZ);
                    match attention {
                        CardioAttention::Ahead => assert!(yaw.abs() + pitch.abs() < 1e-4),
                        CardioAttention::LookDown => assert!(pitch < -0.1),
                        CardioAttention::LookAside => assert!(a.lead * yaw > 0.13),
                    }
                    let mut anti_phase = [(0.0_f32, 0.0_f32); 2];
                    for sample in 0..=192 {
                        let p = TAU * sample as f32 / 192.;
                        let f = clip.at(p);
                        let lower = control.at(p);
                        assert_eq!(&f.joints[13..], &lower.joints[13..]);
                        assert_eq!(&f.bones[13..], &lower.bones[13..]);
                        assert_eq!(f.joints[0], rest[0]);
                        assert!(f
                            .bones
                            .iter()
                            .all(|m| m.is_finite() && m.determinant() > 0.97));
                        assert!(f.head.angle_between(body.local_head_rotation) < 0.34);
                        assert!(f.head.angle_between(clip.0[0].head) < 0.065);
                        for (side, k) in [5, 9].into_iter().enumerate() {
                            max_shoulder = max_shoulder.max(f.joints[k].distance(rest[k]));
                            max_hand = max_hand.max(f.joints[k + 2].distance(rest[k + 2]));
                            for n in k..k + 3 {
                                link_error = link_error.max(
                                    (f.joints[n].distance(f.joints[n + 1])
                                        - rest[n].distance(rest[n + 1]))
                                    .abs(),
                                );
                            }
                            let flex = |j: &[Vec3]| {
                                (j[k + 1] - j[k])
                                    .angle_between(j[k + 2] - j[k + 1])
                                    .to_degrees()
                            };
                            let angle = flex(&f.joints);
                            assert!(
                                (flex(rest).min(8.) - 0.35..=flex(rest).max(145.) + 0.35)
                                    .contains(&angle),
                                "elbow flexion {seed} {angle}"
                            );
                            if station == 0 {
                                assert_eq!(&f.joints[k + 2..k + 4], &rest[k + 2..k + 4]);
                                assert_eq!(f.bones[k + 2], Mat4::IDENTITY);
                            } else {
                                let heel = f.joints[15 + 4 * side].z - rest[15 + 4 * side].z;
                                let wrist = f.joints[k + 2].z - rest[k + 2].z;
                                anti_phase[side].0 -= heel * wrist;
                                anti_phase[side].1 += (heel * wrist).abs();
                                assert!(f.joints[k + 2].y > f.joints[15 + 4 * side].y + 0.3);
                            }
                        }
                        samples += 1;
                    }
                    if station == 1 {
                        for (opposed, total) in anti_phase {
                            assert!(
                                total > 0.002 && opposed / total > 0.95,
                                "{seed} treadmill {opposed}/{total}"
                            );
                        }
                    }
                }
                if station == 0 {
                    shoulder_m.push(max_shoulder);
                } else {
                    hand_m.push(max_hand);
                }
                bodies[station] += 1;
                if bodies[station] == 12 {
                    break 'cohort;
                }
            }
        }
    }
    assert_eq!(bodies, [12, 12]);
    assert_eq!(strokes, [6, 6]);
    shoulder_m.sort_by(f32::total_cmp);
    hand_m.sort_by(f32::total_cmp);
    assert!(
        shoulder_m[6] > 0.008 && shoulder_m[11] < 0.16,
        "{shoulder_m:?}"
    );
    assert!(hand_m[6] > 0.045 && hand_m[11] < 0.5, "{hand_m:?}");
    assert!(link_error < 0.0025, "{link_error}");
    eprintln!(
        "CARDIO_FIT {}",
        serde_json::json!({"bodies":bodies,"full_partial":strokes,"samples":samples,"max_link_error_m":link_error,"rider_peak_shoulder_m":shoulder_m,"walker_peak_wrist_m":hand_m})
    );
}

#[test]
fn blocked_shoulder_motion_keeps_a_clear_crank_but_rejects_a_blocked_pedal() {
    use crate::scene::procedural_indoor::{materials::Surface, motion, preparation::SceneGeometry};
    let mut room =
        IndoorManifest::generate_with_humans(93000, IndoorLayout::CyclingStudio, 0.65, 0, 1.)
            .unwrap();
    let cfg = HumanMotionConfig {
        max_actors: 16,
        locomotion_fraction: 0.,
        ..policy()
    };
    select(&mut room, &cfg);
    let (mut geometry, _) = bevy::tasks::block_on(SceneGeometry::build(&room));
    motion::prepare(&mut room, &mut geometry);
    let a = room
        .supported_activities
        .iter()
        .find(|a| a.cardio_form.is_some() && matches!(a.action, SupportedAction::Pedal { .. }))
        .unwrap()
        .clone();
    let i = room.humans.iter().position(|h| h.id == a.actor_id).unwrap();
    let tf = room.humans[i].transform();
    let body = &geometry.humans[i];
    let clip = body.fast_clip.as_ref().unwrap();
    let f = clip
        .0
        .iter()
        .max_by(|a, b| {
            a.joints[6]
                .distance_squared(body.local_joints[6])
                .total_cmp(&b.joints[6].distance_squared(body.local_joints[6]))
        })
        .unwrap();
    // A folded elbow can enter the lower-body envelope even after the
    // rider drops the shoulder motion. Hit the moving upper sleeve above
    // that envelope, leaving the fitted drive and leg stroke unobstructed.
    let mut lower_only = a.clone();
    lower_only.cardio_form = None;
    let lower_clip = Clip::new(&lower_only, &room.humans[i], body);
    let skin = body.activity_skin.as_ref().unwrap();
    let (_, lower) = skin.envelopes(&lower_clip, None);
    let shoulder = f.joints[5].lerp(f.joints[6], 0.2);
    assert!(
        lower
            .into_iter()
            .all(|(lo, hi)| (shoulder + Vec3::splat(0.022)).cmplt(lo).any()
                || (shoulder - Vec3::splat(0.022)).cmpgt(hi).any()),
        "shoulder {shoulder:?} lower {lower:?}"
    );
    let upper = tf.transform_point(shoulder);
    let foot = tf.transform_point(f.joints[15]);
    let obstruct = |g: &mut SceneGeometry, p| {
        g.architecture
            .part(Surface::Wood, "exercise_clearance_fixture")
            .cuboid(Vec3::splat(0.024), 0., Transform::from_translation(p));
    };
    obstruct(&mut geometry, upper);
    room.supported_activities = vec![a.clone()];
    motion::prepare(&mut room, &mut geometry);
    let fitted = room
        .supported_activities
        .first()
        .expect("clear lower-body fallback");
    assert_eq!(fitted.actor_id, a.actor_id);
    assert_eq!(fitted.action, a.action);
    assert_eq!(fitted.cycles, a.cycles);
    assert!(fitted.cardio_form.is_none());
    obstruct(&mut geometry, foot);
    room.supported_activities = vec![a];
    motion::prepare(&mut room, &mut geometry);
    assert!(room.supported_activities.is_empty());
    assert!(geometry.humans[i].fast_clip.is_none());
}
