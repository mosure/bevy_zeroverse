use super::*;
use crate::scene::procedural_indoor::humans::{
    activity::binding::shoe_side, body::build_gesturing,
};

#[test]
fn slow_and_brisk_routes_change_both_step_length_and_cadence() {
    let mut rows = Vec::new();
    let mut peaks = [Vec::new(), Vec::new()];
    for seed in [13, 81, 241, 422, 773, 1950] {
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
        let ankles = [body.local_joints[15], body.local_joints[19]];
        let mut soles = [vec![], vec![]];
        for &v in &body.parts[&HumanSurface::Sole].positions {
            let p = Vec3::from(v);
            let i = shoe_side(p, ankles);
            soles[i].push(p - ankles[i]);
        }
        let mut counts = [[0; 2]; 2];
        for (v, version) in [399, 400].into_iter().enumerate() {
            let form = WalkingForm::sample(false, version, &mut stream(seed, 23));
            for (speed, end_frame) in [300, 120].into_iter().enumerate() {
                let mut a = take(Action::Walk);
                a.route = [(0, 0.), (end_frame, 8.)]
                    .map(|(frame, d)| RouteKey {
                        frame,
                        distance_m: d,
                        position: Vec2::new(0., -d),
                        yaw: 0.,
                    })
                    .into();
                let walk = gait::Walk::fit(&a, form, &h, &body, version);
                let mut previous = None;
                let mut high = (0.0, 0.0);
                for frame in 0..end_frame {
                    let g = walk.sample(&a, &h, frame);
                    let side = usize::from(g.phase >= PI);
                    let phase = g.phase / PI - side as f32;
                    if previous != Some(side) {
                        if previous.is_some() && high.0 > 0.01 {
                            peaks[v].push(high.1);
                        }
                        previous = Some(side);
                        counts[v][speed] += 1;
                        high = (0., 0.);
                    }
                    let (ankle, q) = g.feet[side];
                    let up = q.inverse() * Vec3::Y;
                    let floor = ankle.y
                        + soles[side]
                            .iter()
                            .map(|p| up.dot(*p))
                            .fold(f32::INFINITY, f32::min);
                    if floor > high.0 {
                        high = (
                            floor,
                            (phase - form.contact_fraction) / (1. - 2. * form.contact_fraction),
                        );
                    }
                }
                assert!(
                    walk.sample(&a, &h, end_frame)
                        .root
                        .distance(Vec3::NEG_Z * 8.)
                        < 1e-5
                );
            }
        }
        assert_eq!(counts[0][0], counts[0][1]);
        assert!(
            counts[1][0] > counts[0][0] && counts[1][1] < counts[0][1],
            "{counts:?}"
        );
        // Faster walking still turns over faster despite the longer stride.
        assert!(counts[1][1] as f32 / 6. > counts[1][0] as f32 / 15.);
        rows.push(counts[1]);
    }
    for p in &mut peaks {
        p.sort_by(f32::total_cmp);
    }
    let medians = peaks.each_ref().map(|v| v[v.len() / 2]);
    assert!(
        (0.46..0.54).contains(&medians[0]) && medians[1] < medians[0] - 0.065,
        "{medians:?}"
    );
    eprintln!("FOOTWORK 8m_steps_slow_brisk={rows:?} actual_shoe_peak_phase_399_400={medians:?}");
}

#[test]
fn social_phrases_vary_on_a_separate_replayable_stream() {
    let scene =
        IndoorManifest::generate_with_humans(93003, IndoorLayout::OpenOffice, 0.65, 0, 0.85)
            .unwrap();
    let h = &scene.humans[0];
    let mut sample = [[0; 5]; 2];
    let (mut linked, mut quiet, mut alternating) = (0, 0, 0);
    let mut freq = [0; 4];
    for seed in 0..256 {
        for action in [Action::Walk, Action::Converse, Action::Wave] {
            let mut a = if action == Action::Walk {
                walking::walk(h, seed)
            } else {
                take(action)
            };
            a.actor_id = h.id;
            let n = if action == Action::Walk {
                180
            } else {
                [40, 160, 1200][seed as usize % 3]
            };
            let old = GestureSequence::sample(&a, seed, n, 399);
            let new = GestureSequence::sample(&a, seed, n, 400);
            assert_eq!(old.is_some(), new.is_some());
            let (Some(old), Some(new)) = (old, new) else {
                continue;
            };
            assert!(new.valid(&a, n, &scene), "{action:?} {seed}");
            let replay: GestureSequence =
                serde_json::from_value(serde_json::to_value(&new).unwrap()).unwrap();
            assert_eq!(replay, GestureSequence::sample(&a, seed, n, 400).unwrap());
            assert_eq!(old.strokes.len(), new.strokes.len());
            for (before, s) in old.strokes.iter().zip(&new.strokes) {
                assert_eq!(
                    (before.start_s, before.duration_s, before.right_lead),
                    (s.start_s, s.duration_s, s.right_lead)
                );
                assert!(before.wave_arc.is_none() && before.carry_into_next == 0.);
                if action != Action::Wave {
                    let group = &mut sample[usize::from(action == Action::Walk)];
                    for (n, yes) in group.iter_mut().zip([
                        s.kind == StrokeKind::Count,
                        s.kind == StrokeKind::TraceLoop,
                        s.other_hand > 0.23,
                        s.other_hand < 0.15,
                        s.kind == StrokeKind::Measure,
                    ]) {
                        *n += usize::from(yes);
                    }
                }
                if let Some(w) = s.wave_arc {
                    freq[usize::from(w.frequency_hz > 0.) + 2 * usize::from(w.incline_rad > 0.)] +=
                        1;
                }
            }
            for pair in new
                .strokes
                .windows(2)
                .filter(|_| action == Action::Converse)
            {
                if pair[0].carry_into_next > 0. {
                    linked += 1;
                    alternating += usize::from(pair[0].right_lead != pair[1].right_lead);
                } else {
                    quiet += 1;
                }
            }
        }
    }
    assert!(sample.iter().flatten().all(|&v| v >= 4), "{sample:?}");
    assert!(freq.iter().all(|&n| n > 100) && linked > 100 && quiet > 100 && alternating > 30);
    eprintln!("PHRASING seeds=256 standing_walking_count_trace_two_hand_one_hand_measure={sample:?} wave_direction_inclination={freq:?} linked={linked} rested={quiet} switched_sides={alternating}");
}

#[test]
fn conversational_handoffs_keep_the_wrists_aloft_and_return_to_rest() {
    for (seed, switch) in [(13, false), (81, true), (422, false), (773, true)] {
        let h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        let body = build_gesturing(&h);
        let mut a = take(Action::Converse);
        a.sample_gestures(seed, &h, 200, 400);
        let s = &mut a.gestures.as_mut().unwrap().strokes;
        let mut first = s[0];
        first.start_s = 1.;
        first.duration_s = 2.;
        first.kind = StrokeKind::OfferPalm;
        first.wave_arc = None;
        first.right_lead = false;
        first.other_hand = 0.;
        first.carry_into_next = 0.77;
        let mut second = first;
        second.start_s = 3.8;
        second.kind = StrokeKind::TraceLoop;
        second.right_lead = switch;
        second.carry_into_next = 0.;
        *s = vec![first, second];
        let active = a.clip(200, &h, &body);
        a.gestures.as_mut().unwrap().strokes[0].carry_into_next = 0.;
        let resting = a.clip(200, &h, &body);
        let mut lift = [0.0; 2];
        for (i, k) in [7, 11].into_iter().enumerate() {
            lift[i] = active.0[68].joints[k].y - resting.0[68].joints[k].y;
            for key in [0, 20, 119, 145, 199] {
                assert_eq!(active.0[key].joints[k], resting.0[key].joints[k]);
            }
            for f in &active.0[58..80] {
                assert!(f.joints[k].distance(f.joints[4]) > 0.16);
                assert!(
                    (f.joints[k].distance(f.joints[k - 1])
                        - body.local_joints[k].distance(body.local_joints[k - 1]))
                    .abs()
                        < 0.0002
                );
            }
            for pair in active.0[58..80].windows(2) {
                assert!(pair[0].joints[k].distance(pair[1].joints[k]) < 0.055);
            }
        }
        assert!(lift[0] > 0.07, "{seed} {lift:?}");
        assert!(
            if switch {
                lift[1] > 0.06
            } else {
                lift[1].abs() < 0.001
            },
            "{seed} {lift:?}"
        );
    }
}

#[test]
fn counting_extends_fitted_digits_in_sequence_on_both_hands() {
    for seed in [13, 422, 773] {
        let h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        let body = build_gesturing(&h);
        for hand in body.hand_rig.as_ref().unwrap() {
            for width in [0.25, 0.8] {
                let stages = [0.33, 0.51, 0.71].map(|t| {
                    hand.pose(Mat4::IDENTITY, StrokeKind::Count, 1., width, t, None)
                        .unwrap()
                });
                let angle = |i: usize, at: usize| {
                    stages[at][2 * i]
                        .to_scale_rotation_translation()
                        .1
                        .angle_between(stages[at + 1][2 * i].to_scale_rotation_translation().1)
                };
                assert!(angle(2, 0) > 0.45 && angle(2, 1) < 0.002);
                assert!(angle(3, 0) < 0.002);
                assert!(if width > 0.44 {
                    angle(3, 1) > 0.45
                } else {
                    angle(3, 1) < 0.002
                });
                for i in [0, 1, 4] {
                    assert!(angle(i, 0) < 0.002 && angle(i, 1) < 0.002);
                }
            }
        }
    }
}

#[test]
fn travelling_hands_clear_the_face_and_preserve_the_route_and_leg_pose() {
    let kinds = [
        StrokeKind::Count,
        StrokeKind::TraceLoop,
        StrokeKind::Measure,
        StrokeKind::WristWave,
        StrokeKind::ForearmWave,
    ];
    let (mut elbow, mut head_distance, mut hand_separation) = (180_f32, 2_f32, 2_f32);
    let mut bimanual = 0;
    for seed in [22, 81, 422, 773] {
        let h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingWalking,
            None,
            false,
        );
        let body = build_gesturing(&h);
        let mut a = walking::walk(&h, seed);
        a.walking_form = Some(WalkingForm::sample(false, 400, &mut stream(seed, 23)));
        let plain = a.clip(180, &h, &body);
        a.sample_gestures(seed, &h, 180, 400);
        for kind in kinds {
            let p = a.gestures.as_mut().unwrap();
            p.strokes.truncate(1);
            let s = &mut p.strokes[0];
            s.kind = kind;
            s.start_s = 0.60;
            s.duration_s = 2.55;
            s.peak_fraction = 0.35;
            s.hold_fraction = 0.32;
            s.other_hand = if kind == StrokeKind::Measure {
                0.92
            } else {
                0.34
            };
            s.wave_arc = kind.is_wave().then_some(WaveArc {
                rhythm: None,
                frequency_hz: 1.85,
                incline_rad: -0.55,
            });
            let clip = a.clip(180, &h, &body);
            let mut excursion = [0.0_f32; 2];
            for (f, ordinary) in clip.0.iter().zip(&plain.0) {
                for k in [0, 13, 14, 15, 16, 17, 18, 19, 20] {
                    assert_eq!(f.joints[k], ordinary.joints[k]);
                }
                hand_separation = hand_separation.min(f.joints[8].distance(f.joints[12]));
                for (i, k) in [5, 9].into_iter().enumerate() {
                    let [s, e, w, p] = std::array::from_fn(|n| f.joints[k + n]);
                    elbow = elbow.min((s - e).angle_between(w - e).to_degrees());
                    head_distance = head_distance.min(p.distance(f.joints[4]));
                    excursion[i] = excursion[i].max(p.distance(ordinary.joints[k + 3]));
                    for b in k..k + 3 {
                        assert!(
                            (f.joints[b].distance(f.joints[b + 1])
                                - body.local_joints[b].distance(body.local_joints[b + 1]))
                            .abs()
                                < 0.0003
                        );
                    }
                }
            }
            if kind == StrokeKind::Measure {
                assert!(excursion.iter().all(|&v| v > 0.18), "{excursion:?}");
                bimanual += 1;
            }
        }
    }
    eprintln!("WALK_HANDS takes=20 two_hand_widths={bimanual} min_elbow_deg={elbow:.2} hand_head_m={head_distance:.3} hand_hand_m={hand_separation:.3}");
    assert!(elbow > 28. && head_distance > 0.16 && hand_separation > 0.12);
}
