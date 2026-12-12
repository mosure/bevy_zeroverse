use super::*;
use crate::scene::procedural_indoor::{
    humans, layout::ObjectKind, motion, preparation::SceneGeometry,
};

#[test]
fn shared_table_retries_can_lower_either_hand_without_changing_the_seat() {
    use crate::scene::procedural_indoor::objects::audit::fixture;
    let mut table = fixture(ObjectKind::Table, 53);
    table.position = Vec3::ZERO;
    table.size.y = 0.74;
    for seed in 1..25 {
        let h = sample_person(
            seed,
            1,
            Vec3::ZERO,
            0.,
            HumanPoseKind::SeatedTalking,
            Some(0),
            false,
        );
        let mut lowered = [0; 2];
        for proposal in [1, 2] {
            let mut old = h.clone();
            let mut new = h.clone();
            humans::fit_worktop(&mut old, &table, proposal, poses::table::VERSION - 1);
            humans::fit_worktop(&mut new, &table, proposal, poses::table::VERSION);
            assert_eq!(old.joints[..5], new.joints[..5]);
            assert_eq!(old.joints[13..], new.joints[13..]);
            for (side, wrist) in [7, 11].into_iter().enumerate() {
                if new.joints[wrist].y < old.joints[wrist].y - 0.10 {
                    lowered[side] += 1;
                    assert!(new.joints[wrist].y > new.joints[13 + 4 * side].y);
                }
            }
        }
        assert_eq!(lowered, [1, 1], "seed {seed}");
    }
}

#[test]
fn table_attention_keeps_contacts_and_skin_attached_through_the_loop() {
    let h = sample_person(
        241,
        1,
        Vec3::ZERO,
        0.,
        HumanPoseKind::SeatedListening,
        Some(0),
        false,
    );
    let body = build_human(&h);
    let rest = &body.local_joints;
    let mut a = SupportedActivity::sample(&h, 1.).unwrap();
    a.seated_gesture = Some(SeatedGesture::Nod);
    let attention = TableAttention {
        yaw_rad: -0.77,
        pitch_rad: -0.18,
        torso_share: 0.46,
        hold_until: 0.59,
    };
    let base = Clip::new(&a, &h, &body);
    a.table_attention = Some(attention);
    assert!(a.fits_actor(&h));
    let clip = Clip::new(&a, &h, &body);
    for (f, original) in clip.0.iter().zip(&base.0) {
        assert_eq!(f.joints[13..], rest[13..]);
        assert_eq!(f.joints[..2], rest[..2]);
        for k in [2, 3, 5, 6, 7, 9, 10, 11] {
            assert!(
                (f.joints[k].distance(f.joints[k + 1])
                    - original.joints[k].distance(original.joints[k + 1]))
                .abs()
                    < 1e-5
            );
        }
        for k in [2, 3, 4, 5, 6, 7, 9, 10, 11] {
            assert!(f.joints[k].distance(f.bones[k].transform_point3(rest[k])) < 1e-5);
        }
    }
    assert_eq!(clip.0[0].bones, clip.0.last().unwrap().bones);
    assert!(clip.normalized(0.45).joints[5].distance(rest[5]) > 0.035);
    assert!(
        clip.normalized(0.45)
            .head
            .angle_between(base.normalized(0.45).head)
            > 0.60
    );

    a.action = SupportedAction::Seated {
        hands: [SeatedHandMotion::Still, SeatedHandMotion::Wrist],
    };
    assert!(!a.fits_actor(&h));
    a.table_attention = Some(TableAttention {
        torso_share: 0.,
        ..attention
    });
    assert!(a.fits_actor(&h));
    let clip = Clip::new(&a, &h, &body);
    for f in &clip.0 {
        assert_eq!(f.joints[5..9], rest[5..9]);
        assert_eq!(f.joints[9..12], rest[9..12]);
    }
    let recorded = serde_json::to_string(&a).unwrap();
    let replay = Clip::new(&serde_json::from_str(&recorded).unwrap(), &h, &body);
    for t in [0.6, 0., 0.23, 0.6] {
        assert_eq!(clip.normalized(t).bones, replay.normalized(t).bones);
    }
}

#[test]
fn blocked_table_strokes_follow_the_available_arm_and_keep_the_elbow_planted() {
    let mut max_shift = 0.0_f32;
    for seed in 60..68 {
        let h = sample_person(
            seed,
            1,
            Vec3::ZERO,
            0.,
            HumanPoseKind::SeatedTalking,
            Some(0),
            false,
        );
        let body = build_human(&h);
        let mut a = SupportedActivity::sample(&h, 1.).unwrap();
        let speech = (0..64)
            .find_map(|i| SeatedPhrases::sample(&h, &a, 0.30, 1., &mut stream(seed, i)))
            .unwrap();
        for side in 0..2 {
            let k = 5 + side * 4;
            let rest = &body.local_joints;
            let mut p = speech.clone();
            for s in &mut p.strokes {
                s.right_lead = side == 0;
            }
            a.seated_phrases = Some(p);
            let hands = std::array::from_fn(|i| {
                if side == i {
                    SeatedHandMotion::Forearm
                } else {
                    SeatedHandMotion::Still
                }
            });
            a.fit_seated_hands(hands, true);
            assert!(a
                .seated_phrases
                .as_ref()
                .unwrap()
                .strokes
                .iter()
                .all(|s| s.right_lead == (side == 1)));
            let clip = Clip::new(&a, &h, &body);
            assert_eq!(clip.0[0].bones, clip.0.last().unwrap().bones);
            for f in &clip.0 {
                assert_eq!(f.joints[k..=k + 1], rest[k..=k + 1]);
                let other = 5 + (1 - side) * 4;
                assert_eq!(f.joints[other..other + 4], rest[other..other + 4]);
                let wrist = f.joints[k + 2];
                assert!(
                    (wrist.distance(rest[k + 1]) - rest[k + 2].distance(rest[k + 1])).abs() < 1e-5
                );
                assert!(wrist.y >= rest[k + 2].y - 0.004);
                max_shift = max_shift.max(wrist.distance(rest[k + 2]));
            }
        }
    }
    assert!(
        max_shift > 0.13,
        "largest fixed-elbow wrist excursion {max_shift}"
    );
}

/// Include quiet and rejected participants in the denominator. Measure movement
/// relative to the seat so a swivel or moving camera can't pass the test.
#[test]
#[ignore = "fitted conference-room population and motion census"]
fn meeting_motion_in_occupied_rooms() {
    let preset = crate::app::BevyZeroverseConfig {
        dynamic_scene: true,
        ..default()
    };
    for (name, policy) in [
        (
            "seated",
            HumanMotionConfig::parse(transitions::SEATED_POLICY).unwrap(),
        ),
        ("dynamic", preset.effective_human_motion().unwrap().unwrap()),
    ] {
        let mut people = 0;
        let mut animated = 0;
        let mut mobile = 0;
        let mut speakers = 0;
        let mut raised_speaker_exposures = 0;
        for seed in [
            93000, 93001, 93002, 93003, 93004, 93005, 93006, 93007, 93008, 93009, 93010, 93026,
        ] {
            let mut scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Conference, 0.65, 0, 0.85)
                    .unwrap();
            stage(&mut scene, &policy);
            if name == "dynamic" {
                scene.indoor_motion = preset
                    .effective_indoor_motion()
                    .unwrap()
                    .map(motion::IndoorMotionReport::new);
            }
            select(&mut scene, &policy);
            let (mut geometry, _) = bevy::tasks::block_on(SceneGeometry::build(&scene));
            motion::prepare_world(&mut scene, &mut geometry);
            humans::validate(&scene).unwrap();
            for (h, b) in scene.humans.iter().zip(&geometry.humans) {
                let Some(table) = h
                    .chair
                    .and_then(|i| scene.objects[i].interaction_target)
                    .map(|i| &scene.objects[i])
                    .filter(|t| t.kind == ObjectKind::Table && !h.neighbor && h.pose.seated())
                else {
                    continue;
                };
                let a = scene
                    .supported_activities
                    .iter()
                    .find(|a| a.actor_id == h.id);
                let mut wrists = [Vec::new(), Vec::new()];
                let mut raised = 0;
                let mut head_turn = 0.0_f32;
                let mut first_head = None;
                for i in 0..=32 {
                    let frame =
                        a.map(|a| b.fast_clip.as_ref().unwrap().at(a.phase(i as f32 / 32.)));
                    let j = frame
                        .as_ref()
                        .map_or(b.local_joints.as_slice(), |f| &f.joints);
                    let q = frame.as_ref().map_or(b.local_head_rotation, |f| f.head);
                    head_turn = head_turn.max(q.angle_between(*first_head.get_or_insert(q)));
                    let top = table.position.y + table.size.y - h.position.y;
                    raised += usize::from(j[7].y.min(j[11].y) > top + 0.10);
                    for (side, k) in [7, 11].into_iter().enumerate() {
                        wrists[side].push(j[k]);
                        if h.worktop_contact.as_ref().is_some_and(|c| c.palms[side]) {
                            assert!(j[k].distance(b.local_joints[k]) < 1e-5);
                        }
                    }
                    for k in [0, 13, 14, 15, 16, 17, 18, 19, 20] {
                        assert!(j[k].distance(b.local_joints[k]) < 1e-5);
                    }
                }
                let span = wrists
                    .iter()
                    .flat_map(|w| w.iter().flat_map(|p| w.iter().map(|q| p.distance(*q))))
                    .fold(0.0_f32, f32::max);
                people += 1;
                animated += usize::from(a.is_some());
                mobile += usize::from(span > 0.08);
                if h.pose == HumanPoseKind::SeatedTalking {
                    speakers += 1;
                    raised_speaker_exposures += raised;
                }
                eprintln!(
                    "MEETING {name} {seed} {} {:?} {} {span:.4} {raised} {:.2} hands={:?} torso={:.3}",
                    h.id,
                    h.pose,
                    usize::from(a.is_some()),
                    head_turn.to_degrees(),
                    a.map(|a| a.action),
                    a.and_then(|a| a.table_attention).map_or(0., |p| p.torso_share)
                );
            }
        }
        assert!(people >= 24 && animated >= 8 && speakers >= 8);
        assert!(
            3 * mobile >= animated,
            "{name} wrist travel over 8 cm in {mobile}/{animated} active seats"
        );
        assert!(2 * raised_speaker_exposures < 33 * speakers, "{name} both wrists elevated in {raised_speaker_exposures} exposures across {speakers} speakers");
    }
}

#[test]
fn furniture_selected_sitters_keep_their_own_roles_and_metric_cadence() {
    let base = IndoorManifest::generate_with_humans(93001, IndoorLayout::Conference, 0.65, 0, 0.85)
        .unwrap();
    let mut policy = policy();
    policy.fraction = 0.;
    let realized = |frames, version| {
        let mut scene = base.clone();
        scene.generator_version = version;
        scene.indoor_motion = Some(motion::IndoorMotionReport::new(
            motion::IndoorMotionConfig {
                supported_person_fraction: 1.,
                ..default()
            },
        ));
        let mut p = policy.clone();
        p.frames = frames;
        select(&mut scene, &p);
        assert!(scene
            .fast_human_motion
            .as_ref()
            .unwrap()
            .selected
            .is_empty());
        scene
            .supported_activities
            .into_iter()
            .filter(|a| {
                let h = base.humans.iter().find(|h| h.id == a.actor_id).unwrap();
                h.meeting_table(&base).is_some()
            })
            .collect::<Vec<_>>()
    };
    let short = realized(160, facial::VERSION);
    let long = realized(640, facial::VERSION);
    let old = realized(160, facial::VERSION - 1);
    assert!(short.len() >= 4 && short.len() == long.len() && short.len() == old.len());
    let mut seeds = std::collections::HashSet::new();
    for ((a, b), legacy) in short.iter().zip(&long).zip(&old) {
        let face = a.facial_motion.unwrap();
        assert!(seeds.insert(face.seed));
        assert_eq!(a.actor_id, b.actor_id);
        assert!(a.seated_gesture.is_some() ^ a.seated_phrases.is_some());
        assert_eq!(a.seated_gesture, b.seated_gesture);
        assert_eq!(a.seated_phrases, b.seated_phrases);
        assert_eq!(a.facial_motion, b.facial_motion);
        assert!((a.cycles * face.seconds - 159. / crate::human_motion::POSE_HZ).abs() < 1e-5);
        assert!((b.cycles * face.seconds - 639. / crate::human_motion::POSE_HZ).abs() < 1e-5);
        let json = serde_json::to_value(legacy).unwrap();
        assert!(json.get("facial_motion").is_none() && json.get("head_still").is_none());
        assert_eq!(*legacy, serde_json::from_value(json).unwrap());
    }
}
