use super::*;

#[test]
fn floor_efforts_sample_independent_replayable_timing_and_targets() {
    let mut room =
        IndoorManifest::generate_with_humans(93000, IndoorLayout::OpenOffice, 0.65, 0, 0.85)
            .unwrap();
    let h = &room.humans[0];
    let mut sides = [0usize; 2];
    let mut knee_quartiles = [0usize; 4];
    let mut efforts = 0;
    for action in [Action::Bend, Action::FloorReach] {
        for seed in 0..192 {
            let mut t = take(action);
            t.lead = if seed % 2 == 0 { -1. } else { 1. };
            let frames = [40, 160, 1200][seed as usize % 3];
            t.sample_floor_motion(seed, h, frames);
            let m = t.floor_motion.as_ref().unwrap();
            assert!(m.valid(action, frames));
            if frames == 1200 {
                assert!(m.efforts.len() >= 7);
                assert!(m
                    .efforts
                    .iter()
                    .any(|e| (e.duration_s - m.efforts[0].duration_s).abs() > 0.10));
            }
            for e in &m.efforts {
                efforts += 1;
                sides[usize::from(e.right_hand)] += 1;
                knee_quartiles[(e.knee_share * 4.) as usize] += 1;
            }
            assert_eq!(
                Some(m.clone()),
                FloorMotion::sample(&t, seed ^ h.seed.rotate_left(31), frames)
            );
            assert_eq!(
                t,
                serde_json::from_slice(&serde_json::to_vec(&t).unwrap()).unwrap()
            );
            let mut bad = m.clone();
            bad.efforts[0].height_fraction = f32::NAN;
            assert!(!bad.valid(action, frames) && !m.valid(Action::PickUp, frames));
        }
    }
    assert!(knee_quartiles.iter().all(|&n| n > 100) && sides.iter().all(|&n| n > 500));
    eprintln!(
        "FLOOR_SAMPLE efforts={efforts} lead_hands={sides:?} knee_quartiles={knee_quartiles:?}"
    );
    let mut cfg = policy();
    cfg.locomotion_fraction = 0.;
    cfg.prompt_sampling.floor = 60.;
    let mut old = room.clone();
    old.generator_version = 376;
    select(&mut old, &cfg);
    select(&mut room, &cfg);
    let mut records = room.fast_human_motion.unwrap();
    assert!(records.actors.iter().any(|a| a.floor_motion.is_some()));
    for a in &mut records.actors {
        a.floor_motion = None;
    }
    assert_eq!(records, old.fast_human_motion.unwrap());
}

#[test]
fn fitted_floor_efforts_hold_the_shoes_clear_the_knees_and_reach_different_heights() {
    let mut lowest = [Vec::new(), Vec::new()];
    let mut old_floor = Vec::new();
    let mut bone_error = 0_f32;
    let mut min_hand_knee = f32::INFINITY;
    let mut floor_drops = Vec::new();
    let mut arm_to_leg = f64::INFINITY;
    let mut knee_outside_foot = 0.0_f32;
    let mut max_arm_step = 0_f32;
    let mut min_gaze = 1_f32;
    let mut min_knee = 180_f32;
    let mut sole_range = [f32::INFINITY, f32::NEG_INFINITY];
    let mut knee_by_style = [Vec::new(), Vec::new()];
    for seed in 0..20 {
        let pose = [
            HumanPoseKind::StandingWalking,
            HumanPoseKind::StandingReading,
            HumanPoseKind::StandingRelaxed,
            HumanPoseKind::StandingPresenting,
        ][seed % 4];
        let h = sample_person(79 + seed as u64, 0, Vec3::ZERO, 0., pose, None, false);
        let body = build_human(&h);
        let j = &body.local_joints;
        let mut sole_y = [f32::INFINITY; 2];
        for p in &body.parts[&HumanSurface::Sole].positions {
            let v = Vec3::from_array(*p);
            let side = crate::scene::procedural_indoor::humans::activity::binding::shoe_side(
                v,
                [j[15], j[19]],
            );
            sole_y[side] = sole_y[side].min(v.y);
        }
        for height in sole_y {
            sole_range[0] = sole_range[0].min(height);
            sole_range[1] = sole_range[1].max(height);
        }
        for (type_id, action) in [Action::Bend, Action::FloorReach].into_iter().enumerate() {
            let mut a = take(action);
            a.lead = if seed % 2 == 0 { -1. } else { 1. };
            a.amplitude = 0.66 + 0.33 * (seed % 5) as f32 / 4.;
            if action == Action::FloorReach {
                let prior = a.clip(160, &h, &body);
                old_floor.push(
                    prior
                        .0
                        .iter()
                        .map(|f| f.joints[8].y.min(f.joints[12].y))
                        .fold(f32::INFINITY, f32::min),
                );
            }
            for (style, knee_share) in [0.10, 0.90].into_iter().enumerate() {
                a.sample_floor_motion(543, &h, 160);
                let e = &mut a.floor_motion.as_mut().unwrap().efforts[0];
                e.start_s = 0.30;
                e.duration_s = 3.20;
                e.descent_fraction = 0.42;
                e.hold_fraction = 0.20;
                e.knee_share = knee_share;
                let lead = usize::from(e.right_hand);
                a.floor_motion.as_mut().unwrap().efforts.truncate(1);
                let clip = a.clip(160, &h, &body);
                let start = &clip.0[6];
                let peak = &clip.0[38];
                let hand = 8 + 4 * lead;
                lowest[type_id].push(peak.joints[hand].y);
                if action == Action::FloorReach {
                    floor_drops.push(start.joints[hand].y - peak.joints[hand].y);
                }
                let gaze = (peak.joints[hand] - peak.joints[4]).normalize();
                min_gaze = min_gaze.min((peak.head * Vec3::NEG_Z).dot(gaze));
                assert_eq!(start.joints, clip.0.last().unwrap().joints);
                assert_eq!(peak.joints, clip.0[41].joints);
                assert!(clip.0[10].head.angle_between(start.head) > 0.02);
                let knee = 14 + 4 * lead;
                let knee_angle = (peak.joints[knee - 1] - peak.joints[knee])
                    .angle_between(peak.joints[knee + 1] - peak.joints[knee])
                    .to_degrees();
                if action == Action::FloorReach {
                    knee_by_style[style].push(knee_angle);
                }
                for (n, f) in clip.0.iter().enumerate() {
                    for foot in [15, 16, 19, 20] {
                        assert_eq!(f.joints[foot], start.joints[foot]);
                        assert_eq!(f.bones[foot], start.bones[foot]);
                        assert!(
                            f.bones[foot]
                                .transform_point3(j[foot])
                                .distance(f.joints[foot])
                                < 1e-6
                        );
                        assert_eq!(f.joints[foot].y, j[foot].y);
                        assert!(f.joints[foot].distance(j[foot]) <= 0.111 * h.stature);
                        assert_eq!(f.bones[foot].transform_vector3(Vec3::Y), Vec3::Y);
                    }
                    for k in [5, 6, 7, 9, 10, 11, 13, 14, 17, 18] {
                        bone_error = bone_error.max(
                            (j[k].distance(j[k + 1]) - f.joints[k].distance(f.joints[k + 1])).abs(),
                        );
                        if n > 0 {
                            let angle = clip.0[n - 1].bones[k]
                                .to_scale_rotation_translation()
                                .1
                                .angle_between(f.bones[k].to_scale_rotation_translation().1);
                            max_arm_step = max_arm_step.max(angle);
                        }
                    }
                    for knee in [14, 18] {
                        let right = (j[9] - j[5]).with_y(0.).normalize();
                        let side = if knee == 14 { -1. } else { 1. };
                        knee_outside_foot = knee_outside_foot.max(
                            (f.joints[knee] - f.joints[knee + 1]).dot(side * right) / h.stature,
                        );
                        for elbow in [6, 10] {
                            arm_to_leg = arm_to_leg.min(
                                crate::scene::procedural_indoor::objects::equipment::wires::segment_distance_squared(
                                    f.joints[elbow], f.joints[elbow+1],
                                    f.joints[knee-1].lerp(f.joints[knee],0.20), f.joints[knee]
                                ).sqrt()
                            );
                        }
                        min_knee = min_knee.min(
                            (f.joints[knee - 1] - f.joints[knee])
                                .angle_between(f.joints[knee + 1] - f.joints[knee])
                                .to_degrees(),
                        );
                        for wrist in [7, 11] {
                            let palm = f.joints[wrist + 1] - f.joints[wrist];
                            let u = ((f.joints[knee] - f.joints[wrist]).dot(palm)
                                / palm.length_squared())
                            .clamp(0., 1.);
                            min_hand_knee = min_hand_knee
                                .min(f.joints[knee].distance(f.joints[wrist] + palm * u));
                        }
                    }
                    assert!(f
                        .bones
                        .iter()
                        .all(|b| b.is_finite() && (0.998..1.002).contains(&b.determinant())));
                }
            }
        }
    }
    let quantiles = |mut data: Vec<f32>| {
        data.sort_by(f32::total_cmp);
        [data[0], data[data.len() / 2], *data.last().unwrap()]
    };
    let heights = lowest.map(quantiles);
    let knee = knee_by_style.map(quantiles);
    eprintln!("FLOOR_FIT height_min_median_max_m={heights:?} previous_floor_m={:?} peak_knee_angle_deg={knee:?} bone_error_m={bone_error:.7} hand_knee_m={min_hand_knee:.4} max_joint_step_rad={max_arm_step:.3} min_gaze_dot={min_gaze:.3} min_knee_deg={min_knee:.1} sole_ground_m={sole_range:?}",quantiles(old_floor));
    eprintln!("FLOOR_LIMBS closest_forearm_to_thigh_axes_m={arm_to_leg:.5} max_lateral_knee_over_foot_statures={knee_outside_foot:.4}");
    assert!(knee_outside_foot < 0.08);
    assert!(arm_to_leg > 0.085, "forearm crosses thigh: {arm_to_leg}");
    let drops = quantiles(floor_drops);
    eprintln!("FLOOR_TRAVEL hand_descent_min_median_max_m={drops:?}");
    // This is the knuckle, not the end of an extended finger. A person with
    // short arms, a crossed stance or a bulky coat may stop at the shin.
    // Require genuinely low reaches and substantial travel across the panel.
    assert!((0.02..0.26).contains(&heights[1][0]) && heights[1][1] < 0.40 && heights[1][2] < 0.56);
    assert!(drops[0] > 0.21 && drops[1] > 0.38);
    assert!(heights[0][1] > heights[1][1] + 0.05);
    assert!(bone_error < 0.0003 && min_hand_knee > 0.09 && max_arm_step < 0.85);
    assert!(min_gaze > 0.84 && min_knee > 32. && knee[0][1] > knee[1][1] + 8.);
    assert!(sole_range[0] > -0.005 && sole_range[1] < 0.012);
}

#[test]
fn extended_fingers_clear_the_floor_on_lowest_allowed_reaches() {
    let mut room =
        IndoorManifest::generate_with_humans(93000, IndoorLayout::OpenOffice, 0.65, 0, 0.85)
            .unwrap();
    let mut lows = [f32::INFINITY; 2];
    for seed in [7, 35, 79, 104, 154, 227, 289, 422] {
        let h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingPresenting,
            None,
            false,
        );
        room.humans = vec![h.clone()];
        let mut t = take(Action::FloorReach);
        t.amplitude = 1.;
        t.sample_floor_motion(543, &h, 160);
        room.fast_human_motion = Some(FastHumanMotion {
            frames: 160,
            strict: false,
            selected: vec![0],
            clearance_fallbacks: vec![],
            actors: vec![t.clone()],
        });
        let mut body = crate::scene::procedural_indoor::humans::body::build_for_scene(&room, &h);
        let radii = body.hand_radii;
        assert!(radii.iter().all(|r| (0.10..0.28).contains(r)));
        let skin = body.activity_skin.as_ref().unwrap();
        let vertices: Vec<_> = body.parts[&HumanSurface::Skin]
            .positions
            .iter()
            .zip(&skin.parts[&HumanSurface::Skin])
            .filter_map(|(v, &b)| {
                matches!(skin.palette[b as usize].bones[0], 7 | 11)
                    .then_some((Vec3::from_array(*v), b as usize))
            })
            .collect();
        assert!(vertices.len() > 100);
        for (right, knee) in [(false, 0.04), (false, 0.96), (true, 0.04), (true, 0.96)] {
            let m = t.floor_motion.as_mut().unwrap();
            m.efforts.truncate(1);
            let e = &mut m.efforts[0];
            e.start_s = 0.;
            e.duration_s = 3.;
            e.height_fraction = 0.023;
            e.right_hand = right;
            e.knee_share = knee;
            for (i, measurement) in [[0.; 2], radii].into_iter().enumerate() {
                body.hand_radii = measurement;
                let clip = t.clip(160, &h, &body);
                for frame in clip.0[..61].iter().step_by(3) {
                    let matrices: Vec<_> = skin
                        .palette
                        .iter()
                        .map(|b| b.matrix(&frame.bones))
                        .collect();
                    for &(v, b) in &vertices {
                        lows[i] = lows[i].min(matrices[b].transform_point3(v).y);
                    }
                }
            }
        }
    }
    eprintln!("FLOOR_MESH bodies=8 extreme_reaches=32 unchecked_lowest_m={:.5} lowest_skinned_finger_m={:.5}",lows[0],lows[1]);
    assert!(lows[1] >= 0. && lows[1] < 0.12);
}

#[test]
fn a_smaller_clearance_retry_keeps_the_same_side_and_reduces_excursion() {
    let h = sample_person(
        902,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingRelaxed,
        None,
        false,
    );
    let body = build_human(&h);
    let mut a = take(Action::FloorReach);
    a.sample_floor_motion(8, &h, 160);
    let e = &mut a.floor_motion.as_mut().unwrap().efforts[0];
    e.start_s = 0.;
    e.duration_s = 3.;
    let hand = 8 + 4 * usize::from(e.right_hand);
    let k = ((e.descent_fraction + e.hold_fraction * 0.5) * 60.).round() as usize;
    let heights = [0., 0.35, 0.65, 1.].map(|amp| {
        a.amplitude = amp;
        let clip = a.clip(160, &h, &body);
        if amp == 0. {
            assert!(clip.0.iter().all(|f| f.bones == clip.0[0].bones));
        }
        clip.0[k].joints[hand].y
    });
    assert!(
        heights.windows(2).all(|w| w[0] > w[1] + 0.02),
        "heights {heights:?}"
    );
}

#[test]
#[ignore = "same-body CPU clip construction"]
fn paired_floor_motion_cost() {
    use std::{hint::black_box, time::Instant};
    let h = sample_person(
        422,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingRelaxed,
        None,
        false,
    );
    let body = build_human(&h);
    for frames in [160, 1200] {
        let mut times = [vec![], vec![]];
        for n in 0..42 {
            let a = take([Action::Bend, Action::FloorReach][n % 2]);
            let mut b = a.clone();
            b.sample_floor_motion(n as u64, &h, frames);
            let pair = [a, b];
            for i in [n % 2, 1 - n % 2] {
                let start = Instant::now();
                let clip = black_box(pair[i].clip(frames, &h, &body));
                times[i].push(start.elapsed().as_secs_f64() * 1000.);
                assert_eq!(clip.0.len(), frames);
            }
        }
        let stats = times.map(|mut t| {
            t.sort_by(f64::total_cmp);
            [t[21], t[39]]
        });
        eprintln!(
            "FLOOR_COST frames={frames} previous_median_p95_ms={:?} current_median_p95_ms={:?}",
            stats[0], stats[1]
        );
    }
}
