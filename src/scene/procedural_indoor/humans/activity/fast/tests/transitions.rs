use super::*;
use crate::scene::procedural_indoor::humans::body::build_gesturing;

#[test]
fn starting_stopping_and_turning_load_the_body_without_moving_the_shoes() {
    let mut shift = [f32::INFINITY, 0_f32];
    let mut pause = [f32::INFINITY, 0_f32];
    let mut wrist_lag = 0_f32;
    let mut max_offset_step = 0_f32;
    for seed in [5, 22, 81, 106, 241, 422, 773, 1950] {
        let h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingWalking,
            None,
            false,
        );
        let body = build_human(&h);
        let mut a = walking::walk_version(&h, seed, 401);
        a.gaze_lead_seconds = 0.6;
        for (key, frame) in a.route.iter_mut().zip([0, 20, 86, 144, 173, 199, 232, 260]) {
            key.frame = frame;
        }
        let mut previous = walking::walk_version(&h, seed, 400);
        previous.route.clone_from(&a.route);
        previous.gaze_lead_seconds = a.gaze_lead_seconds;
        let old = previous.clip(261, &h, &body);
        let new = a.clip(261, &h, &body);
        let replay: Take = serde_json::from_slice(&serde_json::to_vec(&a).unwrap()).unwrap();
        assert_eq!(a, replay);
        let mut form = a.walking_form.unwrap();
        assert!(form.carriage.as_mut().unwrap().balance.take().is_some());
        assert_eq!(Some(form), previous.walking_form);
        let delta = |i: usize| new.0[i].joints[0] - old.0[i].joints[0];
        let load = delta(20).x * if a.lead > 0. { -1. } else { 1. };
        shift = [shift[0].min(load), shift[1].max(load)];
        assert!(delta(0).length() < 1e-5 && delta(260).length() < 1e-5);
        let displacement = (96..130)
            .map(|i| new.0[i].joints[0].distance(new.0[96].joints[0]))
            .fold(0., f32::max);
        pause = [pause[0].min(displacement), pause[1].max(displacement)];
        assert!(old.0[96].joints[0].distance(old.0[129].joints[0]) < 1e-5);
        for i in 0..261 {
            let (a, b) = (&new.0[i], &old.0[i]);
            for k in [15, 16, 19, 20] {
                assert!(
                    a.joints[k].distance(b.joints[k]) < 0.0001,
                    "body {seed} frame {i} foot {k}"
                );
            }
            if i > 0 {
                max_offset_step = max_offset_step.max(delta(i).distance(delta(i - 1)));
            }
            let wrist_relative = |f: &pose::Frame| {
                let rotation = |k: usize| f.bones[k].to_scale_rotation_translation().1;
                rotation(6).inverse() * rotation(7)
            };
            wrist_lag = wrist_lag.max(wrist_relative(a).angle_between(wrist_relative(b)));
        }
    }
    eprintln!("BALANCE start_shift_m={shift:?} quiet_pause_m={pause:?} max_offset_per_key_m={max_offset_step:.4} wrist_follow_deg={:.2}", wrist_lag.to_degrees());
    assert!(shift[0] > 0.018 && shift[1] < 0.065);
    assert!(pause[0] > 0.001 && pause[1] < 0.09);
    assert!(max_offset_step < 0.020 && wrist_lag > 0.015);
}

fn sitter(seed: u64, kind: HumanPoseKind) -> IndoorHuman {
    sample_person(seed, 0, Vec3::ZERO, 0., kind, Some(0), false)
}

#[test]
fn seated_sampling_tracks_role_available_hands_and_gesture_weight() {
    use std::collections::BTreeSet;
    let mut counts = [0; 3];
    let mut kinds = BTreeSet::new();
    let mut switches = 0;
    for (i, kind) in [
        HumanPoseKind::SeatedWorking,
        HumanPoseKind::SeatedListening,
        HumanPoseKind::SeatedTalking,
    ]
    .into_iter()
    .enumerate()
    {
        let h = sitter(41, kind);
        let mut a = SupportedActivity::sample(&h, 1.).unwrap();
        for seed in 0..256 {
            a.action = SupportedAction::Seated {
                hands: [SeatedHandMotion::Arm; 2],
            };
            let sample = |a: &SupportedActivity, weight| {
                SeatedPhrases::sample(&h, a, 0.28, weight, &mut stream(seed, 31))
            };
            assert!(sample(&a, 0.).is_none());
            let Some(p) = sample(&a, 1.) else { continue };
            assert_eq!(Some(p.clone()), sample(&a, 1.));
            assert!(p.valid());
            counts[i] += 1;
            switches += usize::from(p.strokes[0].right_lead != p.strokes[1].right_lead);
            for s in &p.strokes {
                kinds.insert(format!("{:?}", s.kind));
            }
            a.action = SupportedAction::Seated {
                hands: [SeatedHandMotion::Still, SeatedHandMotion::Arm],
            };
            assert!(sample(&a, 1.).unwrap().strokes.iter().all(|s| s.right_lead));
            a.action = SupportedAction::Seated {
                hands: [SeatedHandMotion::Still; 2],
            };
            assert!(sample(&a, 1.).is_none());
        }
    }
    eprintln!("SEATED_SAMPLER clips_per_256_work_listen_talk={counts:?} kinds={kinds:?} lead_switches={switches}");
    assert!(counts[0] < counts[1] && counts[1] < counts[2] && counts[2] > 175);
    assert!(
        switches > 135
            && kinds.len() >= 12
            && kinds.contains("RaiseHand")
            && kinds.contains("Beckon")
    );
}

#[test]
fn seated_phrases_reject_overlaps_invalid_clocks_and_conflicting_actions() {
    let h = sitter(115, HumanPoseKind::SeatedTalking);
    let mut a = SupportedActivity::sample(&h, 1.).unwrap();
    let phrases = (0..64)
        .find_map(|i| SeatedPhrases::sample(&h, &a, 0.28, 1., &mut stream(h.seed, i)))
        .unwrap();
    assert!(!serde_json::to_string(&a)
        .unwrap()
        .contains("seated_phrases"));
    a.seated_phrases = Some(phrases.clone());
    assert!(a.fits_actor(&h));
    a.seated_gesture = Some(SeatedGesture::Nod);
    assert!(!a.fits_actor(&h));
    a.seated_gesture = None;
    for change in 0..5 {
        let mut p = phrases.clone();
        match change {
            0 => p.strokes[1].start_s = p.strokes[0].start_s,
            1 => p.period_s = f32::NAN,
            2 => p.strokes[0].start_s = -1.,
            3 => p.strokes[0].hold_fraction = 1.,
            _ => p.resting_gaze_rad.x = f32::NAN,
        }
        a.seated_phrases = Some(p);
        assert!(!a.fits_actor(&h));
    }
}

#[test]
fn seated_attention_continues_through_a_quiet_gap_with_both_hands_at_rest() {
    let h = sitter(241, HumanPoseKind::SeatedListening);
    let body = build_gesturing(&h);
    let mut a = SupportedActivity::sample(&h, 1.).unwrap();
    let p = (0..64)
        .find_map(|i| SeatedPhrases::sample(&h, &a, 0.30, 1., &mut stream(h.seed, i)))
        .unwrap();
    let start = (p.strokes[0].start_s + p.strokes[0].duration_s) / p.period_s;
    let end = p.strokes[1].start_s / p.period_s;
    a.seated_phrases = Some(p.clone());
    let clip = Clip::new(&a, &h, &body);
    let pose = |u| clip.normalized(start + (end - start) * u);
    let first = pose(0.12);
    let last = pose(0.88);
    assert_eq!(first.bones[5..], last.bones[5..]);
    assert_eq!(first.fingers, [None, None]);
    assert_eq!(first.fingers, last.fingers);
    assert!((0.001..0.14).contains(&first.head.angle_between(last.head)));
    a.seated_phrases.as_mut().unwrap().resting_gaze_rad = Vec2::ZERO;
    let still = Clip::new(&a, &h, &body);
    assert!(
        still
            .normalized(start + (end - start) * 0.5)
            .head
            .angle_between(body.local_head_rotation)
            < 0.001
    );
}

#[test]
fn seated_strokes_return_to_the_chair_and_keep_the_other_hand_planted() {
    let mut highest = 0_f32;
    let mut clearance = f32::INFINITY;
    let mut speed = 0_f32;
    let mut max_turn = 0_f32;
    let mut moving_digits = 0;
    for seed in [13, 115, 241, 422, 773, 1949] {
        let h = sitter(seed, HumanPoseKind::SeatedTalking);
        let body = build_gesturing(&h);
        let mut a = SupportedActivity::sample(&h, 1.).unwrap();
        let p = (0..64)
            .find_map(|i| SeatedPhrases::sample(&h, &a, 0.28, 1., &mut stream(seed, i)))
            .unwrap();
        for side in 0..2 {
            for kind in [
                StrokeKind::Greeting,
                StrokeKind::RaiseHand,
                StrokeKind::Beckon,
                StrokeKind::Point,
            ] {
                let mut p = p.clone();
                let s = &mut p.strokes[0];
                s.right_lead = side == 1;
                s.kind = kind;
                s.wave_arc = s.wave_arc.filter(|_| kind.is_wave());
                p.strokes[1].right_lead = s.right_lead;
                a.seated_phrases = Some(p);
                a.action = SupportedAction::Seated {
                    hands: std::array::from_fn(|i| {
                        if i == side {
                            SeatedHandMotion::Arm
                        } else {
                            SeatedHandMotion::Still
                        }
                    }),
                };
                assert!(a.fits_actor(&h));
                let clip = Clip::new(&a, &h, &body);
                let copy: SupportedActivity =
                    serde_json::from_slice(&serde_json::to_vec(&a).unwrap()).unwrap();
                let replay = Clip::new(&copy, &h, &body);
                for t in [0.882, 0., 0.316, 1., 0.316] {
                    let (f, r) = (clip.normalized(t), replay.normalized(t));
                    assert_eq!(
                        (f.bones, f.joints, f.fingers),
                        (r.bones, r.joints, r.fingers)
                    );
                }
                let j = &body.local_joints;
                let k = 5 + 4 * side;
                let anchored = 5 + 4 * (1 - side);
                assert_eq!(clip.0.first().unwrap().bones, clip.0.last().unwrap().bones);
                for (i, f) in clip.0.iter().enumerate() {
                    assert!(f
                        .bones
                        .iter()
                        .all(|m| m.is_finite() && m.determinant() > 0.995));
                    assert_eq!(&f.joints[..4], &j[..4]);
                    assert_eq!(&f.joints[13..], &j[13..]);
                    assert_eq!(
                        &f.joints[anchored..=anchored + 3],
                        &j[anchored..=anchored + 3]
                    );
                    assert!(f.fingers[1 - side].is_none());
                    moving_digits += usize::from(f.fingers[side].is_some());
                    for b in k..k + 3 {
                        assert!(
                            (f.joints[b].distance(f.joints[b + 1]) - j[b].distance(j[b + 1])).abs()
                                < 0.0002
                        );
                        if i > 0 {
                            let turn = clip.0[i - 1].bones[b]
                                .to_scale_rotation_translation()
                                .1
                                .angle_between(f.bones[b].to_scale_rotation_translation().1);
                            max_turn = max_turn.max(turn);
                            assert!(
                                turn < 0.85,
                                "{seed}/{kind:?}/{side} frame {i} bone {b} turns {turn} rad"
                            );
                        }
                    }
                    let wrist = f.joints[k + 2];
                    if i > 0 {
                        speed = speed.max(
                            wrist.distance(clip.0[i - 1].joints[k + 2]) * (clip.0.len() - 1) as f32
                                / a.seated_phrases.as_ref().unwrap().period_s,
                        );
                    }
                    highest = highest.max(wrist.y - j[k].y);
                    clearance = clearance
                        .min(wrist.distance(f.joints[4]))
                        .min(f.joints[k + 3].distance(f.joints[4]));
                }
                a.action = SupportedAction::Seated {
                    hands: std::array::from_fn(|i| {
                        if i == side {
                            SeatedHandMotion::Wrist
                        } else {
                            SeatedHandMotion::Still
                        }
                    }),
                };
                let small = Clip::new(&a, &h, &body);
                assert!(small.0.iter().all(|f| f.joints[k..=k + 2] == j[k..=k + 2]));
                assert!(small.0.iter().any(|f| f.fingers[side].is_some()));
            }
        }
    }
    eprintln!("FITTED_SEATED clips=48 raised_above_shoulder_m={highest:.3} min_head_clearance_m={clearance:.3} max_wrist_mps={speed:.3} max_arm_turn_per_key={max_turn:.3} active_finger_keys={moving_digits}");
    assert!(highest > 0.15 && clearance > 0.12 && speed < 3.8 && moving_digits > 700);
}

#[test]
fn beckoning_curls_and_reopens_four_fitted_fingers_with_an_open_thumb() {
    let h = sitter(241, HumanPoseKind::SeatedTalking);
    let body = build_gesturing(&h);
    let mut least = f32::INFINITY;
    for rig in body.hand_rig.as_ref().unwrap() {
        let shape = |u| {
            rig.pose(Mat4::IDENTITY, StrokeKind::Beckon, 1., 0.6, u, None)
                .unwrap()
        };
        let (open, closed) = (shape(0.), shape(1.));
        assert_eq!(open, shape(0.));
        assert_eq!(open[..2], closed[..2]);
        for (i, [knuckle, middle]) in rig.anchors().into_iter().enumerate().skip(1) {
            let p = middle + (middle - knuckle) * 0.55;
            let movement = open[2 * i + 1]
                .transform_point3(p)
                .distance(closed[2 * i + 1].transform_point3(p));
            least = least.min(movement);
        }
    }
    eprintln!("BECKON smallest_fitted_finger_excursion_m={least:.4}");
    assert!(least > 0.012);
}

pub(super) const SEATED_POLICY: &str = r#"{"engine":"procedural","fraction":1,"frames":320,"max_actors":8,"locomotion_fraction":0,"prompt_sampling":{"gesture":1}}"#;

pub(super) fn seated_speaker(scene: &IndoorManifest) -> Option<(&SupportedActivity, &IndoorHuman)> {
    seated_gestures(scene).next()
}

pub(super) fn seated_gestures(
    scene: &IndoorManifest,
) -> impl Iterator<Item = (&SupportedActivity, &IndoorHuman)> {
    scene.supported_activities.iter().filter_map(|a| {
        let p = a.seated_phrases.as_ref()?;
        let SupportedAction::Seated { hands } = a.action else {
            return None;
        };
        let s = &p.strokes[0];
        if hands[usize::from(s.right_lead)] != SeatedHandMotion::Arm
            || !matches!(
                s.kind,
                StrokeKind::RaiseHand | StrokeKind::Greeting | StrokeKind::Beckon
            )
        {
            return None;
        }
        let h = scene.humans.iter().find(|h| h.id == a.actor_id)?;
        Some((a, h))
    })
}

#[test]
fn furnished_seated_speakers_keep_full_gestures_after_clearance() {
    use crate::scene::procedural_indoor::{motion, preparation::SceneGeometry};
    let cfg = HumanMotionConfig::parse(SEATED_POLICY).unwrap();
    // Keep the original speakers and obstacles, then check a present-day
    // gesture with the new arrangement of seats and loose belongings.
    let fixtures = [93006, 93026, 93009]
        .map(|seed| IndoorManifest::furnished_557(seed, IndoorLayout::Conference, 0.65, 0.85));
    let live = IndoorManifest::generate_with_humans(93006, IndoorLayout::Conference, 0.65, 0, 0.85)
        .unwrap();
    for mut scene in fixtures.into_iter().chain([live]) {
        let seed = scene.seed;
        stage(&mut scene, &cfg);
        select(&mut scene, &cfg);
        scene.sample_cameras(1).unwrap();
        let (mut g, _) = bevy::tasks::block_on(SceneGeometry::build(&scene));
        motion::prepare(&mut scene, &mut g);
        let (a, h) =
            seated_speaker(&scene).expect("furnished fixture retains a full seated gesture");
        assert!(a.fits_actor(h) && a.swept_bounds.is_some());
        let body = &g.humans[scene
            .humans
            .iter()
            .position(|actor| actor.id == h.id)
            .unwrap()];
        let p = a.seated_phrases.as_ref().unwrap();
        let s = &p.strokes[0];
        let clip = Clip::new(a, h, body);
        let k = 7 + 4 * usize::from(s.right_lead);
        let at = clip.normalized((s.start_s + s.peak_fraction * s.duration_s) / p.period_s);
        let movement = at.joints[k].distance(body.local_joints[k]);
        assert!(movement > 0.10 && at.fingers[usize::from(s.right_lead)].is_some());
        eprintln!("FURNISHED_SEATED room={seed} actor={} pose={:?} hands={:?} phrases={:?},{:?} shift_m={movement:.3}",h.id,h.pose,a.action,s.kind,p.strokes[1].kind);
    }
}

#[test]
fn free_gestures_add_held_and_beckoning_hands_on_the_existing_phrase_clock() {
    let room = IndoorManifest::generate_with_humans(93000, IndoorLayout::OpenOffice, 0.65, 0, 0.85)
        .unwrap();
    let h = &room.humans[0];
    let mut forms = [0; 4];
    for action in [Action::Wave, Action::Walk, Action::Converse] {
        for seed in 0..192 {
            let mut old = if action == Action::Walk {
                walking::walk(h, seed)
            } else {
                take(action)
            };
            old.actor_id = h.id;
            old.sample_gestures(seed, h, 180, 400);
            let mut new = old.clone();
            new.sample_gestures(seed, h, 180, 401);
            let (Some(p), Some(q)) = (&old.gestures, &new.gestures) else {
                assert_eq!(old.gestures, new.gestures);
                continue;
            };
            assert!(q.valid(&new, 180, &room));
            assert_eq!(p.strokes.len(), q.strokes.len());
            for (a, b) in p.strokes.iter().zip(&q.strokes) {
                assert_eq!(
                    (a.start_s, a.duration_s, a.right_lead),
                    (b.start_s, b.duration_s, b.right_lead)
                );
                if a.kind != b.kind {
                    let i = match (action, b.kind) {
                        (Action::Wave, StrokeKind::RaiseHand) => 0,
                        (Action::Wave, StrokeKind::Beckon) => 1,
                        (Action::Walk, StrokeKind::Beckon) => 2,
                        (Action::Converse, StrokeKind::Beckon) => 3,
                        _ => panic!("unexpected gesture change {a:?} -> {b:?}"),
                    };
                    forms[i] += 1;
                }
            }
        }
    }
    eprintln!("ADDITIONAL_GESTURES raised_wave_beckon_wave_beckon_walk_beckon_talk={forms:?}");
    assert!(forms.iter().all(|&count| count > 0));
}
