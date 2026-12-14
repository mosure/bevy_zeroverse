use super::*;
use crate::scene::procedural_indoor::humans::{body, rig::cranial_rotation};

#[test]
fn standing_looks_have_distinct_turns_and_fixed_supports() {
    let mut tracks = std::collections::BTreeSet::new();
    let mut peak = 0f32;
    let mut following = 0;
    for (id, pose) in [
        (29, HumanPoseKind::StandingRelaxed),
        (51, HumanPoseKind::StandingReading),
        (104, HumanPoseKind::StandingPreparing),
        (422, HumanPoseKind::StandingConversation),
    ] {
        let h = sample_person(id, 0, Vec3::ZERO, 0., pose, None, false);
        let body = body::build_expressive(&h);
        let j = &body.local_joints;
        let chest = cranial_rotation(j, 0.);
        for i in 0..24 {
            let mut t = take(Action::Look);
            t.lead = if i % 2 == 0 { 1. } else { -1. };
            t.amplitude = if i % 4 == 0 { 0.42 } else { 0.95 };
            t.frequency_hz = [0.16, 0.25, 0.41][i % 3];
            t.phase = i as f32 * 0.24;
            t.facial_motion = Some(FacialMotion {
                seed: id + i as u64,
                seconds: 7.95,
                speaking: false,
                articulated: true,
            });
            let clip = t.body_clip(160, &h, &body, bevy_zeroverse_capture::GENERATOR_VERSION);
            let mut shoulder_m = 0f32;
            let mut changes = Vec::new();
            for (k, f) in clip.0.iter().enumerate() {
                assert_eq!(f.joints[0], j[0]);
                assert_eq!(f.joints[1], j[1]);
                assert_eq!(&f.joints[13..], &j[13..]);
                assert!(f.head.is_normalized());
                shoulder_m = shoulder_m.max(f.joints[5].distance(j[5]));
                for (a, b) in [
                    (1, 2),
                    (2, 3),
                    (3, 4),
                    (2, 5),
                    (5, 6),
                    (6, 7),
                    (7, 8),
                    (2, 9),
                    (9, 10),
                    (10, 11),
                    (11, 12),
                ] {
                    assert!((f.joints[a].distance(f.joints[b]) - j[a].distance(j[b])).abs() < 2e-6);
                }
                if k > 0 {
                    peak = peak.max(f.head.angle_between(clip.0[k - 1].head));
                }
                let yaw = (chest.inverse() * f.head).to_euler(EulerRot::YXZ).0;
                assert!(yaw.abs() < 0.93);
                if k % 5 == 0 {
                    changes.push((yaw * 100.).round() as i32);
                }
            }
            if i % 4 == 0
                || matches!(
                    pose,
                    HumanPoseKind::StandingReading | HumanPoseKind::StandingPreparing
                )
            {
                for frame in &clip.0 {
                    assert_eq!(&frame.joints[5..13], &j[5..13]);
                }
            } else {
                assert!(shoulder_m > 0.004 && shoulder_m < 0.075, "{shoulder_m}");
                following += 1;
            }
            assert_ne!(changes.iter().min(), changes.iter().max());
            tracks.insert(changes);
            let replay = t.body_clip(160, &h, &body, bevy_zeroverse_capture::GENERATOR_VERSION);
            assert!(clip
                .0
                .iter()
                .zip(&replay.0)
                .all(|(a, b)| a.bones == b.bones && a.joints == b.joints && a.head == b.head));
        }
    }
    eprintln!(
        "LOOK_TURNS distinct={} following={following} max_head_step_deg={:.3}",
        tracks.len(),
        peak.to_degrees()
    );
    assert_eq!(tracks.len(), 96);
    assert!(peak < 0.14);
}

#[test]
fn pre_attention_manifest_keeps_the_original_look() {
    let mut room = IndoorManifest::generate(543, IndoorLayout::Coworking, 0.52, 0).unwrap();
    let h = sample_person(
        71,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingRelaxed,
        None,
        false,
    );
    let mut t = take(Action::Look);
    t.facial_motion = FacialMotion::sample(&h, &room, 7.95, false);
    room.humans = vec![h.clone()];
    room.fast_human_motion = Some(FastHumanMotion {
        frames: 160,
        strict: false,
        selected: vec![h.id],
        clearance_fallbacks: vec![],
        actors: vec![t.clone()],
    });
    let current = body::build_for_scene(&room, &h);
    room.generator_version = facial::ATTENTION_VERSION - 1;
    let old = body::build_for_scene(&room, &h);
    let prior = t.clip(160, &h, &old);
    let reference = skeleton::Rig::fit(&old);
    for (i, f) in prior.0.iter().enumerate() {
        let legacy = skeleton::frame(&t, &h, &reference, None, &[], i, 0);
        assert_eq!(legacy.joints, f.joints);
        assert_eq!(legacy.head, f.head);
    }
    assert!(!old.facial_rig.unwrap().attention());
    assert!(t
        .clip(160, &h, &current)
        .0
        .iter()
        .any(|f| f.joints[5] != current.local_joints[5]));
}

#[test]
fn free_attention_is_in_progress_at_entry_and_keeps_contact_and_speech_timing() {
    let mut counts = [[0; 3]; 2];
    let mut peak = 0f32;
    for (pose, action) in [
        (HumanPoseKind::StandingRelaxed, Action::Look),
        (HumanPoseKind::StandingPreparing, Action::Look),
        (HumanPoseKind::StandingConversation, Action::Converse),
        (HumanPoseKind::StandingWalking, Action::Walk),
    ] {
        let h = sample_person(422, 0, Vec3::ZERO, 0., pose, None, false);
        let mut body = body::build_expressive(&h);
        let frames = 80;
        for seed in 0..48 {
            let mut t = take(action);
            t.facial_motion = Some(FacialMotion {
                seed,
                seconds: 3.95,
                speaking: action == Action::Converse,
                articulated: true,
            });
            if action == Action::Converse {
                t.sample_gestures(seed, &h, frames, 462);
                assert!(t.gestures.is_some());
            }
            if action == Action::Walk {
                t.walking_form = Some(WalkingForm::sample(false, 462, &mut stream(seed, 23)));
                t.route = [(0, 0.), (frames - 1, 4.)]
                    .map(|(frame, d)| RouteKey {
                        frame,
                        distance_m: d,
                        position: Vec2::new(0., -d),
                        yaw: 0.,
                    })
                    .into();
            }
            let rig = body.facial_rig.as_mut().unwrap();
            rig.take_seconds = Some(3.95);
            rig.generator_version = 461;
            let old = t.clip(frames, &h, &body);
            body.facial_rig.as_mut().unwrap().generator_version = 462;
            let current = t.clip(frames, &h, &body);
            let base = t.body_clip(frames, &h, &body, bevy_zeroverse_capture::GENERATOR_VERSION);
            for (edge, k) in [0, frames - 1].into_iter().enumerate() {
                let f = &current.0[k];
                assert!(old.0[k].face.is_none());
                counts[edge][0] += usize::from(f.face.is_some());
                if action == Action::Converse {
                    counts[edge][1] += usize::from(f.head.angle_between(base.0[k].head) > 0.005);
                }
                if action == Action::Look {
                    counts[edge][2] +=
                        usize::from(f.head.angle_between(body.local_head_rotation) > 0.01);
                }
            }
            for (i, f) in current.0.iter().enumerate() {
                assert_eq!(&f.joints[13..], &old.0[i].joints[13..]);
                if action != Action::Look || pose == HumanPoseKind::StandingPreparing {
                    assert_eq!(&f.joints[5..13], &old.0[i].joints[5..13]);
                }
                if action == Action::Walk {
                    assert_eq!(f.joints, old.0[i].joints);
                    assert_eq!(f.head, old.0[i].head);
                }
                if i > 0 && action == Action::Look {
                    peak = peak.max(f.head.angle_between(current.0[i - 1].head));
                }
            }
        }
    }
    eprintln!("ONGOING_ATTENTION endpoints_active_192_nods_48_looks_96={counts:?} max_look_step_deg={:.3}",peak.to_degrees());
    for [face, nod, look] in counts {
        assert!(face > 55 && face < 165 && nod > 1 && look > 72);
    }
    assert!(peak < 0.14);
}
