use super::*;
use crate::scene::procedural_indoor::humans::body::build_gesturing;

/// Farthest fitted skin vertex and binding on each distal finger joint.
pub(super) fn fitted_fingertips(body: &HumanAssembly, side: usize) -> [(Vec3, usize); 5] {
    let skin = body.activity_skin.as_ref().unwrap();
    let first = digits::BODY_BONES + digits::HAND_BONES * side;
    let anchors = body.hand_rig.as_ref().unwrap()[side].anchors();
    std::array::from_fn(|d| {
        let distal = first + d * 2 + 1;
        body.parts[&HumanSurface::Skin]
            .positions
            .iter()
            .zip(&skin.parts[&HumanSurface::Skin])
            .filter(|&(_, &b)| usize::from(skin.palette[b as usize].bones[0]) == distal)
            .map(|(&p, &b)| (Vec3::from(p), b as usize))
            .max_by_key(|(p, _)| p.distance_squared(anchors[d][1]).to_bits())
            .expect("fitted distal skin")
    })
}

#[test]
fn a_finger_wave_rolls_across_real_fingertips_while_its_thumb_and_wrist_follow_the_open_wave() {
    for (seed, side, roll) in [(241, 0, 0.82), (422, 1, -0.82)] {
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
        let mut a = take(Action::Wave);
        a.sample_gestures(seed, &h, 100, 402);
        let g = a.gestures.as_mut().unwrap();
        g.finger_expression = Some(1.);
        g.strokes.truncate(1);
        g.strokes[0] = Stroke {
            kind: StrokeKind::WristWave,
            start_s: 0.25,
            duration_s: 3.4,
            peak_fraction: 0.30,
            hold_fraction: 0.38,
            right_lead: side == 1,
            width: 0.67,
            height: 0.58,
            other_hand: 0.,
            carry_into_next: 0.,
            wave_arc: Some(WaveArc {
                frequency_hz: 1.35,
                incline_rad: 0.15,
                rhythm: Some(WaveRhythm {
                    initial_rate_bias: 0.,
                    amplitude_change: 0.,
                    finger_roll: roll,
                }),
            }),
        };
        let encoded = serde_json::to_vec(&a).unwrap();
        let wave = a.clip(100, &h, &body);
        let replay: Take = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(
            replay.clip(100, &h, &body).normalized(0.395).fingers,
            wave.normalized(0.395).fingers
        );
        a.gestures.as_mut().unwrap().strokes[0]
            .wave_arc
            .as_mut()
            .unwrap()
            .rhythm
            .as_mut()
            .unwrap()
            .finger_roll = 0.;
        let open = a.clip(100, &h, &body);
        for (f, plain) in wave.0.iter().zip(&open.0) {
            assert_eq!(
                (f.joints, f.bones, f.head),
                (plain.joints, plain.bones, plain.head)
            );
            assert_eq!(f.fingers[1 - side], plain.fingers[1 - side]);
            assert_eq!(
                f.fingers[side].as_ref().map(|p| &p[..2]),
                plain.fingers[side].as_ref().map(|p| &p[..2])
            );
        }
        assert_eq!(wave.0[5].fingers, open.0[5].fingers);
        assert_eq!(wave.0[75].fingers, open.0[75].fingers);

        let skin = body.activity_skin.as_ref().unwrap();
        let mut peaks = [0; 4];
        let mut distance = [0.; 4];
        for (digit, (p, b)) in fitted_fingertips(&body, side)
            .into_iter()
            .skip(1)
            .enumerate()
        {
            let binding = skin.palette[b];
            // One complete curl within the plateau, sampled on the real 20 Hz clock.
            (peaks[digit], distance[digit]) = (34..49)
                .map(|key| {
                    let p1 = binding.matrix(&wave.0[key]).transform_point3(p);
                    let p0 = binding.matrix(&open.0[key]).transform_point3(p);
                    (key, p1.distance(p0))
                })
                .max_by(|x, y| x.1.total_cmp(&y.1))
                .unwrap();
        }
        eprintln!(
            "FINGER_WAVE side={side} sampled_peak_keys={peaks:?} fitted_skin_curl_m={distance:?}"
        );
        assert!(distance.iter().all(|d| (0.008..0.14).contains(d)));
        assert!(peaks
            .windows(2)
            .all(|k| if roll > 0. { k[0] < k[1] } else { k[0] > k[1] }));
    }
}

pub(super) const POINT_POLICY: &str = r#"{"engine":"procedural","fraction":1,"max_actors":8,"locomotion_fraction":0,"prompt_sampling":{"gesture":1,"exercise":0,"dance":0,"idle":0,"floor":0}}"#;

pub(super) fn complete_stroke(
    motion: &FastHumanMotion,
    kind: StrokeKind,
) -> Option<(&Take, &Stroke)> {
    motion.actors.iter().find_map(|a| {
        let s = a.gestures.as_ref()?.strokes.iter().find(|s| {
            s.kind == kind
                && s.start_s >= 0.
                && (s.start_s + s.duration_s) * 20. < motion.frames as f32
        })?;
        Some((a, s))
    })
}

#[test]
fn furnished_speakers_keep_different_articulated_hands_after_clearance() {
    use crate::scene::procedural_indoor::{motion, preparation::SceneGeometry};
    let cfg = HumanMotionConfig::parse(POINT_POLICY).unwrap();
    let mut missing = vec![StrokeKind::Point, StrokeKind::Count, StrokeKind::TraceLoop];
    for seed in 93000..93256 {
        let mut scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::OpenOffice, 0.65, 0, 0.85)
                .unwrap();
        stage(&mut scene, &cfg);
        select(&mut scene, &cfg);
        if missing
            .iter()
            .all(|&k| complete_stroke(scene.fast_human_motion.as_ref().unwrap(), k).is_none())
        {
            continue;
        }
        scene.sample_cameras(1).unwrap();
        let (mut geometry, _) = bevy::tasks::block_on(SceneGeometry::build(&scene));
        motion::prepare(&mut scene, &mut geometry);
        let fast = scene.fast_human_motion.as_ref().unwrap();
        fast.validate(&scene).unwrap();
        missing.retain(|&kind| {
            let Some((actor, stroke)) = complete_stroke(fast, kind) else {
                return true;
            };
            let i = scene
                .humans
                .iter()
                .position(|h| h.id == actor.actor_id)
                .unwrap();
            let clip = geometry.humans[i].fast_clip.as_ref().unwrap();
            let frame = ((stroke.start_s + stroke.duration_s * stroke.peak_fraction) * 20.).round()
                as usize;
            assert!(clip.0[frame].fingers[usize::from(stroke.right_lead)].is_some());
            eprintln!(
                "ADMITTED_HAND kind={kind:?} width={:.2} room={seed} actor={} frame={frame}",
                stroke.width, actor.actor_id
            );
            false
        });
        if missing.is_empty() {
            return;
        }
    }
    panic!("no admitted speaker for {missing:?} in the office panel");
}

#[test]
fn fitted_fingers_move_real_skin_during_a_stroke_and_seek_with_the_wrist() {
    let mut range = [f32::INFINITY, 0.0];
    let mut digit_vertices = 0;
    let mut active_keys = 0;
    let mut index_direction = Vec::new();
    for (seed, right) in [(13, false), (422, true), (773, false), (241, true)] {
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
        let skin = body.activity_skin.as_ref().unwrap();
        let side = usize::from(right);
        let first = digits::BODY_BONES + digits::HAND_BONES * side;
        let wrist = 7 + 4 * side;
        let mut a = take(Action::Converse);
        a.sample_gestures(seed, &h, 100, 399);
        let program = a.gestures.as_mut().unwrap();
        program.strokes = vec![Stroke {
            kind: StrokeKind::Point,
            start_s: 0.5,
            duration_s: 2.1,
            peak_fraction: 0.40,
            hold_fraction: 0.23,
            right_lead: right,
            width: 0.75,
            height: 0.65,
            wave_arc: None,
            carry_into_next: 0.,
            other_hand: 0.,
        }];
        let clip = a.clip(100, &h, &body);
        let replay: Take = serde_json::from_slice(&serde_json::to_vec(&a).unwrap()).unwrap();
        let replay = replay.clip(100, &h, &body);
        let mut wrist_only = a.clone();
        wrist_only.gestures.as_mut().unwrap().finger_expression = None;
        let reference = wrist_only.clip(100, &h, &body);
        for (f, r) in clip.0.iter().zip(&reference.0) {
            assert_eq!((f.joints, f.bones, f.head), (r.joints, r.bones, r.head));
            assert!(f.fingers[1 - side].is_none());
            active_keys += usize::from(f.fingers[side].is_some());
        }
        for t in [0.78, 0.313, 0.0, 0.391, 0.12, 0.313] {
            assert_eq!(clip.normalized(t).fingers, replay.normalized(t).fingers);
        }
        let t = 31.5 / 99.;
        let f = clip.normalized(t);
        let rest = reference.normalized(t);
        let [knuckle, middle] = body.hand_rig.as_ref().unwrap()[side].anchors()[1];
        let pointing = f
            .skin_bone(first + 2)
            .transform_vector3(middle - knuckle)
            .normalize();
        index_direction.push(pointing.dot((f.joints[wrist] - f.joints[wrist - 2]).normalize()));
        let broad = skin.pose_sweeps(&clip, None).nth(6).unwrap();
        let refined = skin.blended_sweep(&clip, 6);
        let palette: Vec<_> = skin
            .palette
            .iter()
            .map(|b| (b.matrix(&f), b.matrix(&rest)))
            .collect();
        let mut travel = [0.0_f32; 5];
        let mut counts = [0; 5];
        for (&v, &i) in body.parts[&HumanSurface::Skin]
            .positions
            .iter()
            .zip(&skin.parts[&HumanSurface::Skin])
        {
            let b = skin.palette[i as usize].bones[0] as usize;
            if !(first..first + digits::HAND_BONES).contains(&b) {
                continue;
            }
            let digit = (b - first) / 2;
            let (m, r) = palette[i as usize];
            let point = m.transform_point3(v.into());
            for (lo, hi) in [broad, refined] {
                assert!(
                    (point + Vec3::splat(1e-5)).cmpge(lo).all()
                        && (point - Vec3::splat(1e-5)).cmple(hi).all()
                );
            }
            travel[digit] = travel[digit].max(point.distance(r.transform_point3(v.into())));
            counts[digit] += 1;
        }
        assert!(
            counts.iter().all(|&n| n >= 8),
            "missing fitted digits {counts:?}"
        );
        assert!(
            travel[1..].iter().all(|&d| d > 0.001) && travel.iter().any(|&d| d > 0.012),
            "{seed}: {travel:?}"
        );
        let peak = travel.into_iter().fold(0.0_f32, f32::max);
        range = [range[0].min(peak), range[1].max(peak)];
        digit_vertices += counts.into_iter().sum::<usize>();
        for i in first..first + digits::HAND_BONES {
            assert_eq!(clip.0[0].skin_bone(i), clip.0[0].bones[wrist]);
            assert_eq!(clip.0[90].skin_bone(i), clip.0[90].bones[wrist]);
        }
    }
    assert!((100..175).contains(&active_keys));
    assert!(
        index_direction.iter().all(|&d| d > 0.),
        "index points back towards shoulder {index_direction:?}"
    );
    eprintln!("DIGITS fitted_bodies=4 measured_vertices={digit_vertices} active_hand_keys={active_keys}/800 peak_skin_displacement_m={range:?} index_reach_cos={index_direction:?}");
}

#[test]
fn open_palm_and_point_share_attached_knuckles_but_have_different_outer_fingers() {
    for seed in [81, 422] {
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
        for hand in body.hand_rig.as_ref().unwrap().iter() {
            let open = hand
                .pose(Mat4::IDENTITY, StrokeKind::Greeting, 1., 1., 0.5, None)
                .unwrap();
            let point = hand
                .pose(Mat4::IDENTITY, StrokeKind::Point, 1., 1., 0.5, None)
                .unwrap();
            assert_eq!(open[2], point[2]);
            assert_eq!(open[3], point[3]);
            for i in 4..10 {
                let angle = open[i]
                    .to_scale_rotation_translation()
                    .1
                    .angle_between(point[i].to_scale_rotation_translation().1);
                assert!(
                    angle > 0.23,
                    "outer finger {i} changed only {angle} radians"
                );
            }
            for (digit, [base, middle]) in hand.anchors().into_iter().enumerate() {
                for m in [&open, &point] {
                    let proximal = m[2 * digit];
                    let distal = m[2 * digit + 1];
                    assert!(proximal.transform_point3(base).distance(base) < 1e-5);
                    assert!(
                        proximal
                            .transform_point3(middle)
                            .distance(distal.transform_point3(middle))
                            < 1e-5
                    );
                    assert!((distal.determinant() - 1.).abs() < 1e-5);
                }
            }
        }
    }
}
