use super::*;
use crate::scene::procedural_indoor::humans::activity::binding::shoe_side;

pub(super) fn walk(h: &IndoorHuman, seed: u64) -> Take {
    walk_version(h, seed, 399)
}

pub(super) fn walk_version(h: &IndoorHuman, seed: u64, version: u32) -> Take {
    let mut t = take(Action::Walk);
    let mut r = stream(seed, 23);
    t.phase = r.random_range(0.0..TAU);
    t.walking_form = Some(WalkingForm::sample(seed.is_multiple_of(2), version, &mut r));
    t.lead = if seed.is_multiple_of(2) { -1. } else { 1. };
    // Two walking bouts, including a turn, with initial, intermediate and final holds.
    let mut previous = Vec2::ZERO;
    let mut distance = 0.;
    let origin = h.position.xz();
    t.route = [
        (0, 0., 0., 0.),
        (9, 0., 0., 0.),
        (65, 0., -2.8, 0.),
        (83, 0., -2.8, 0.),
        (106, 0., -3.85, -0.26),
        (132, 0.72, -4.90, -0.60),
        (165, 1.68, -6.23, -0.62),
        (179, 1.68, -6.23, -0.62),
    ]
    .into_iter()
    .map(|(frame, x, z, yaw)| {
        let point = Vec2::new(x, z);
        distance += previous.distance(point);
        previous = point;
        RouteKey {
            frame,
            position: origin + point,
            distance_m: distance,
            yaw,
        }
    })
    .collect();
    t
}

#[test]
fn fitted_shoes_roll_without_slipping_or_sinking_through_turns_and_holds() {
    check_fitted_contacts(399);
}

#[test]
fn personalized_steps_keep_fitted_shoes_planted_through_turns_and_holds() {
    check_fitted_contacts(400);
}

#[test]
fn current_gait_keeps_fitted_shoes_planted_through_turns_and_holds() {
    check_fitted_contacts(crate::scene::procedural_indoor::layout::GENERATOR_VERSION);
}

fn check_fitted_contacts(version: u32) {
    let mut penetration = 0.0_f32;
    let mut highest_support = 0.0_f32;
    let mut slip = 0.0_f32;
    let mut contacts = 0;
    let mut min_knee_deg = 180.0_f32;
    let mut resting_knees = [Vec::new(), Vec::new()];
    let mut pitch_range = [f32::INFINITY; 2];
    let mut clearance = [f32::INFINITY, 0.0];
    for seed in [5, 22, 81, 106, 241, 422, 773, 1950] {
        let h = sample_person(
            seed,
            0,
            Vec3::new(0.4, 0., -1.7),
            0.72,
            HumanPoseKind::StandingWalking,
            None,
            false,
        );
        let body = build_human(&h);
        let a = walk_version(&h, seed, version);
        let clip = a.clip(180, &h, &body);
        let mut previous_recipe = a.clone();
        previous_recipe.walking_form = None;
        let previous_clip = previous_recipe.clip(180, &h, &body);
        for (group, clip) in [&previous_clip, &clip].into_iter().enumerate() {
            for knee in [14, 18] {
                let j = &clip.0[0].joints;
                resting_knees[group].push(
                    (j[knee - 1] - j[knee])
                        .angle_between(j[knee + 1] - j[knee])
                        .to_degrees(),
                );
            }
        }
        let ankles = [body.local_joints[15], body.local_joints[19]];
        let mut shoes = [vec![], vec![]];
        for (&surface, mesh) in &body.parts {
            if matches!(
                surface,
                HumanSurface::Sole | HumanSurface::Shoes | HumanSurface::ShoeDetail
            ) {
                for &p in &mesh.positions {
                    let v = Vec3::from(p);
                    shoes[shoe_side(v, ankles)].push(v);
                }
            }
        }
        let signed_pitch = |m: Mat4| (-m.transform_vector3(Vec3::Z).y).clamp(-1., 1.).asin();
        let flat = [15, 19].map(|i| signed_pitch(clip.0[0].bones[i]));
        let mut apex = [0.0_f32; 2];
        let mut ends = [[0.0_f32; 2]; 2];
        let mut previous: [Option<(Vec3, Vec3)>; 2] = [None, None];
        for sample in 0usize..=358 {
            let frame = clip.normalized(sample as f32 / 358.);
            let mut lowest = f32::INFINITY;
            for (side, k) in [15, 19].into_iter().enumerate() {
                let m = frame.bones[k];
                let row = m.row(1);
                let y = |v: &Vec3| row.dot(v.extend(1.));
                let p = *shoes[side]
                    .iter()
                    .min_by(|a, b| y(a).total_cmp(&y(b)))
                    .unwrap();
                let ground = y(&p);
                let point = m.transform_point3(p);
                lowest = lowest.min(ground);
                penetration = penetration.max(-ground);
                apex[side] = apex[side].max(ground);
                if ground.abs() < 0.00002 {
                    if let Some((old, world)) = previous[side] {
                        if y(&old).abs() < 0.00002 {
                            contacts += 1;
                            slip = slip.max(world.xz().distance(m.transform_point3(old).xz()));
                        }
                    }
                    previous[side] = Some((p, point));
                } else {
                    previous[side] = None;
                }
                let pitch = signed_pitch(m) - flat[side];
                ends[side][0] = ends[side][0].max(-pitch);
                ends[side][1] = ends[side][1].max(pitch);
                if sample.is_multiple_of(2) {
                    min_knee_deg = min_knee_deg.min(
                        (frame.joints[k - 2] - frame.joints[k - 1])
                            .angle_between(frame.joints[k] - frame.joints[k - 1])
                            .to_degrees(),
                    );
                    for b in k - 2..=k {
                        let fitted = body.local_joints[b].distance(body.local_joints[b + 1]);
                        assert!(
                            (frame.joints[b].distance(frame.joints[b + 1]) - fitted).abs() < 0.0002
                        );
                    }
                }
            }
            highest_support = highest_support.max(lowest);
        }
        for side in 0..2 {
            for (i, value) in ends[side].iter().enumerate() {
                pitch_range[i] = pitch_range[i].min(*value);
            }
            clearance[0] = clearance[0].min(apex[side]);
            clearance[1] = clearance[1].max(apex[side]);
        }
        for (a, b) in [(0, 9), (65, 83), (165, 179)] {
            for k in [15, 19] {
                assert!(clip.0[a].joints[k].distance(clip.0[b].joints[k]) < 0.00002);
            }
        }
        let at = clip.normalized(0.527);
        let recipe: Take = serde_json::from_slice(&serde_json::to_vec(&a).unwrap()).unwrap();
        assert_eq!(
            recipe.clip(180, &h, &body).normalized(0.527).bones,
            at.bones
        );
    }
    eprintln!("SHOES version={version} bodies=8 samples=2872 worst_penetration_m={penetration:.7} highest_support_m={highest_support:.7} contact_slip_m={slip:.7} contact_pairs={contacts} min_knee_deg={min_knee_deg:.2} min_peak_toe_heel_deg={:?} peak_clearance_m={clearance:?}",pitch_range.map(f32::to_degrees));
    assert!(penetration < 0.0002 && highest_support < 0.0007);
    assert!(slip < 0.001 && contacts > 1800);
    assert!(pitch_range[0] > 0.14 && pitch_range[1] > 0.055);
    for v in &mut resting_knees {
        v.sort_by(f32::total_cmp);
    }
    eprintln!(
        "REST_KNEES old and new median angle {:.2} {:.2} degrees",
        resting_knees[0][8], resting_knees[1][8]
    );
    assert!((150.0..173.).contains(&resting_knees[1][8]));
    assert!(min_knee_deg > 82., "{min_knee_deg}");
    assert!(clearance[0] > 0.020 && clearance[1] < 0.13);
}

#[test]
fn accepting_weight_delays_arm_reversal_without_changing_shoe_contacts() {
    let mut dips = Vec::new();
    let mut lags = Vec::new();
    let mut sole_error = 0.0_f32;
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
        let a = walk(&h, seed);
        let mut old = a.clone();
        let carriage = old
            .walking_form
            .as_mut()
            .unwrap()
            .carriage
            .as_mut()
            .unwrap();
        carriage.response = None;
        let baseline = old.clip(180, &h, &body);
        let current = a.clip(180, &h, &body);
        let mut dip = 0.0_f32;
        for (f, orig) in current.0.iter().zip(&baseline.0) {
            dip = dip.max(orig.joints[0].y - f.joints[0].y);
            for foot in [15, 16, 19, 20] {
                sole_error = sole_error.max(f.joints[foot].distance(orig.joints[foot]));
            }
        }
        assert!((0.004..0.055).contains(&dip), "dip {dip}");
        dips.push(dip);
        // On the first straight, measure time shift independently of amplitude
        // using normalized cross-correlation of the shoulder-relative hand.
        let swing = |clip: &Clip, i: usize| clip.0[i].joints[11].z - clip.0[i].joints[9].z;
        let similarity = |lag: usize| {
            let samples = 18..60;
            let n = samples.len() as f32;
            let mx = samples.clone().map(|i| swing(&baseline, i)).sum::<f32>() / n;
            let my = samples
                .clone()
                .map(|i| swing(&current, i + lag))
                .sum::<f32>()
                / n;
            let (mut xx, mut xy, mut yy) = (0., 0., 0.);
            for i in samples {
                let x = swing(&baseline, i) - mx;
                let y = swing(&current, i + lag) - my;
                xx += x * x;
                xy += x * y;
                yy += y * y;
            }
            xy / (xx * yy).sqrt()
        };
        let lag = (0..=4)
            .max_by(|a, b| similarity(*a).total_cmp(&similarity(*b)))
            .unwrap();
        lags.push(lag);
        for frame in [0, 8, 179] {
            assert!(current.0[frame].joints[0].distance(baseline.0[frame].joints[0]) < 1e-5);
        }
    }
    assert!(sole_error < 0.00025, "shoe displacement {sole_error}");
    assert!(
        lags.iter().filter(|&&v| (1..=3).contains(&v)).count() >= 6,
        "lags {lags:?}"
    );
    eprintln!("GAIT matched_walkers=8 peak_loading_m={dips:?} measured_arm_delay_20hz_frames={lags:?} max_shoe_delta_m={sole_error:.7}");
}

#[test]
fn gait_distribution_replays_and_responds_to_effort() {
    let mut calm = [0.; 3];
    let mut brisk = [0.; 3];
    let mut holds = [0; 4];
    let mut widths = std::collections::HashSet::new();
    for seed in 0..256 {
        for (energetic, sum) in [(false, &mut calm), (true, &mut brisk)] {
            let a = WalkingForm::sample(energetic, 399, &mut stream(seed, 11));
            assert!(a.valid());
            assert_eq!(
                a,
                WalkingForm::sample(energetic, 399, &mut stream(seed, 11))
            );
            sum[0] += a.toe_off_rad;
            sum[1] += a.clearance_fraction;
            sum[2] += a.contact_fraction;
            widths.insert((a.track_fraction * 1000.).round() as i32);
            let hold = a.carriage.unwrap().response.unwrap().arm_hold;
            holds[usize::from(hold[0] > 0.) + 2 * usize::from(hold[1] > 0.)] += 1;
        }
    }
    assert!(
        widths.len() > 28
            && brisk[0] > 1.20 * calm[0]
            && brisk[1] > 1.13 * calm[1]
            && brisk[2] < 0.92 * calm[2]
    );
    assert!(holds[0] > 300 && holds[1] > 40 && holds[2] > 40 && holds[3] > 10);
    eprintln!("ARM_CARRIAGE none_left_right_both={holds:?}");
    eprintln!(
        "FORM mean calm/brisk toe-off rad, clearance/stature and contact fraction: {:?} {:?}",
        calm.map(|x| x / 256.),
        brisk.map(|x| x / 256.)
    );
}

#[test]
fn current_and_archived_walks_share_the_room_route_and_use_their_own_recipes() {
    let mut room =
        IndoorManifest::generate_with_humans(93002, IndoorLayout::Hallway, 0.65, 0, 0.85).unwrap();
    let policy = HumanMotionConfig {
        locomotion_fraction: 1.,
        ..policy()
    };
    stage(&mut room, &policy);
    let mut old = room.clone();
    old.generator_version = 373;
    select(&mut old, &policy);
    select(&mut room, &policy);
    let old = old.fast_human_motion.unwrap();
    let mut current = room.fast_human_motion.clone().unwrap();
    assert!(current.actors.iter().any(|a| a.walking_form.is_some()));
    assert_eq!(current.actors.len(), old.actors.len());
    for (now, previous) in current.actors.iter().zip(&old.actors) {
        assert_eq!(now.walking_form.is_some(), now.action == Action::Walk);
        assert!(!serde_json::to_value(previous)
            .unwrap()
            .as_object()
            .unwrap()
            .contains_key("walking_form"));
        let mut stripped = now.clone();
        verify_and_strip_face(&room, &mut stripped, current.frames);
        stripped.walking_form = None;
        if stripped.action == Action::Walk {
            stripped.gestures = None;
        }
        assert_eq!(&stripped, previous);
    }
    let i = current
        .actors
        .iter()
        .position(|t| t.walking_form.is_some())
        .unwrap();
    current.actors[i].walking_form.as_mut().unwrap().toe_off_rad = f32::NAN;
    assert!(current.validate(&room).is_err());
    current.actors[i].walking_form.as_mut().unwrap().toe_off_rad = 0.3;
    current.validate(&room).unwrap();
    current.actors[i].action = Action::Look;
    current.actors[i].gaze_lead_seconds = 0.;
    current.actors[i].route.clear();
    assert!(current.validate(&room).is_err());
}

#[test]
fn steps_vary_at_a_steady_route_speed_and_gather_smoothly_at_stops() {
    let h = sample_person(
        18,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingWalking,
        None,
        false,
    );
    let body = build_human(&h);
    let mut take = walk(&h, 329);
    let end = Vec2::new(0., -12.);
    take.step_m = 0.46;
    take.route = [(0, Vec2::ZERO), (20, Vec2::ZERO), (340, end), (359, end)]
        .map(|(frame, position)| RouteKey {
            frame,
            position,
            yaw: 0.,
            distance_m: position.length(),
        })
        .into();
    let program = gait::Walk::fit(
        &take,
        take.walking_form.unwrap(),
        &h,
        &body,
        bevy_zeroverse_capture::GENERATOR_VERSION,
    );
    let mut steps = Vec::new();
    let mut previous_phase = 0.;
    let mut extreme = 0;
    let clip = take.clip(360, &h, &body);
    // A carried forearm can rest ahead of the opposite one. Measure swing
    // around this walker's resting carriage at each stride reversal.
    let rest_separation = clip.0[0].joints[7].z - clip.0[0].joints[11].z;
    for (i, f) in clip.0.iter().enumerate() {
        let g = program.sample(&take, &h, i);
        if i == 21 || i == 339 {
            assert!((g.root.z - if i == 21 { 0. } else { -12. }).abs() < 0.015);
        }
        if (40..320).contains(&i) {
            if (g.phase >= PI) != (previous_phase >= PI) {
                steps.push(i);
            }
            let feet = f.joints[15].z - f.joints[19].z;
            if feet.abs() > 0.36 {
                let wrists = f.joints[7].z - f.joints[11].z - rest_separation;
                assert!(
                    feet * wrists < 0.,
                    "frame {i} foot separation {feet}, wrist separation {wrists}"
                );
                extreme += 1;
            }
        }
        previous_phase = g.phase;
    }
    let intervals: Vec<_> = steps.windows(2).map(|s| s[1] - s[0]).collect();
    let min = *intervals.iter().min().unwrap();
    let max = *intervals.iter().max().unwrap();
    assert!(
        extreme > 40 && steps.len() > 18 && min + 2 <= max,
        "{steps:?}"
    );
    eprintln!(
        "STRIDE at steady 0.75 m/s: {} complete step intervals, {min}..{max} frames at 20 Hz",
        intervals.len()
    );
}

#[test]
fn travelling_gestures_leave_the_route_and_support_foot_intact() {
    let mut hand_clearance = f32::INFINITY;
    let mut maximum_hand_speed = 0.0_f32;
    let mut smallest_twist = f32::INFINITY;
    let mut smallest_wave = f32::INFINITY;
    let mut min_elbow = f32::INFINITY;
    let mut max_passing_arc = 0.0_f32;
    let mut max_arm_step = 0.0_f32;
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
        let mut a = walk(&h, seed);
        let ordinary = a.clip(180, &h, &body);
        let mut previous = a.clone();
        previous.walking_form.as_mut().unwrap().carriage = None;
        let archived = previous.clip(180, &h, &body);
        let right = seed.is_multiple_of(2);
        let k = if right { 9 } else { 5 };
        a.sample_gestures(seed, &h, 180, 399);
        let g = a.gestures.as_mut().unwrap();
        g.strokes = vec![Stroke {
            kind: StrokeKind::Greeting,
            start_s: 0.65,
            duration_s: 2.45,
            peak_fraction: 0.40,
            hold_fraction: 0.24,
            right_lead: right,
            width: 0.68,
            height: 0.65,
            wave_arc: None,
            carry_into_next: 0.,
            other_hand: 0.,
        }];
        let replay: Take = serde_json::from_slice(&serde_json::to_vec(&a).unwrap()).unwrap();
        let clip = a.clip(180, &h, &body);
        let recovered = replay.clip(180, &h, &body);
        let mut twist = [f32::INFINITY, f32::NEG_INFINITY];
        let mut wave = [f32::INFINITY, f32::NEG_INFINITY];
        let mut last_wrist_x = None;
        let mut last_direction = 0.0_f32;
        let mut reversals = 0;
        for (i, f) in clip.0.iter().enumerate() {
            let plain = &ordinary.0[i];
            assert_eq!(f.bones, recovered.0[i].bones);
            for b in [0, 13, 14, 15, 16, 17, 18, 19, 20] {
                assert_eq!(f.joints[b], plain.joints[b]);
            }
            let mut support_delta = f32::INFINITY;
            for ankle in [15, 19] {
                let delta = f.joints[ankle] - archived.0[i].joints[ankle];
                support_delta = support_delta.min(delta.length());
                max_passing_arc = max_passing_arc.max(delta.xz().length());
                assert!(delta.y.abs() < 0.0002);
                assert_eq!(
                    f.bones[ankle].to_scale_rotation_translation().1,
                    archived.0[i].bones[ankle].to_scale_rotation_translation().1
                );
            }
            assert!(support_delta < 0.0002);
            for side in [5, 9] {
                let [shoulder, elbow, wrist, hand] = std::array::from_fn(|n| f.joints[side + n]);
                min_elbow =
                    min_elbow.min((shoulder - elbow).angle_between(wrist - elbow).to_degrees());
                for b in side..side + 3 {
                    if i > 0 {
                        let previous = clip.0[i - 1].bones[b].to_scale_rotation_translation().1;
                        let next = f.bones[b].to_scale_rotation_translation().1;
                        let delta = previous.angle_between(next);
                        assert!(
                            delta < 0.90,
                            "walker {seed}, bone {b}, frame {i}, {delta} rad"
                        );
                        max_arm_step = max_arm_step.max(delta);
                    }
                    assert!(
                        (f.joints[b].distance(f.joints[b + 1])
                            - body.local_joints[b].distance(body.local_joints[b + 1]))
                        .abs()
                            < 0.0003
                    );
                }
                let direction = hand - wrist;
                let u = ((f.joints[4] - wrist).dot(direction) / direction.length_squared())
                    .clamp(0., 1.);
                hand_clearance = hand_clearance.min(f.joints[4].distance(wrist + u * direction));
                if i > 0 {
                    maximum_hand_speed = maximum_hand_speed
                        .max(20. * wrist.distance(clip.0[i - 1].joints[side + 2]));
                }
            }
            // Straight section of the route. Shoulder and hip rotations are
            // measured relative to each other, independent of the starting pose.
            if (20..59).contains(&i) {
                let hip = f.bones[0].transform_vector3(Vec3::X);
                let shoulders = f.joints[9] - f.joints[5];
                let yaw = (-shoulders.z).atan2(shoulders.x) - (-hip.z).atan2(hip.x);
                twist = [twist[0].min(yaw), twist[1].max(yaw)];
            }
            if (30..=48).contains(&i) {
                let wrist = f.joints[k + 2] - f.joints[k];
                assert!(wrist.y > 0.02 && f.joints[k + 2].distance(plain.joints[k + 2]) > 0.28);
                wave = [wave[0].min(wrist.x), wave[1].max(wrist.x)];
                if let Some(last) = last_wrist_x {
                    let dx: f32 = wrist.x - last;
                    if dx.abs() > 0.002 {
                        reversals += usize::from(last_direction * dx < 0.);
                        last_direction = dx;
                    }
                }
                last_wrist_x = Some(wrist.x);
                let other = if right { 7 } else { 11 };
                assert_eq!(f.joints[other], plain.joints[other]);
            }
            if !(13..=62).contains(&i) {
                assert_eq!(f.bones, plain.bones);
            }
        }
        smallest_twist = smallest_twist.min((twist[1] - twist[0]).to_degrees());
        smallest_wave = smallest_wave.min(wave[1] - wave[0]);
        assert!(
            reversals >= 2,
            "walker {seed} has only {reversals} lateral hand reversals"
        );
    }
    eprintln!("TRAVELLING bodies=8 frames=1440 least_shoulder_hip_excursion_deg={smallest_twist:.2} least_wave_width_m={smallest_wave:.3} hand_to_head_m={hand_clearance:.3} min_elbow_deg={min_elbow:.2} max_wrist_mps={maximum_hand_speed:.2} max_arm_step_rad={max_arm_step:.3} max_passing_arc_m={max_passing_arc:.4}");
    assert!(smallest_twist > 6. && smallest_wave > 0.07 && hand_clearance > 0.16);
    assert!(min_elbow > 28. && maximum_hand_speed < 4.);
    assert!((0.007..0.032).contains(&max_passing_arc));
}

#[test]
fn walking_phrase_distribution_respects_policy_and_replays_archived_gaits() {
    let mut room =
        IndoorManifest::generate_with_humans(93002, IndoorLayout::Hallway, 0.65, 0, 0.85).unwrap();
    let h = &room.humans[0];
    let mut expressive = 0;
    let mut strokes = [0; 10];
    let mut sides = [0; 2];
    for seed in 0..512 {
        assert!(!gesture::walking_gestures(seed, h, 0., 4.));
        if !gesture::walking_gestures(seed, h, 1., 4.) {
            continue;
        }
        expressive += 1;
        let mut a = walk(h, seed);
        a.sample_gestures(seed, h, 180, 399);
        let g = a.gestures.as_ref().unwrap();
        assert!(g.valid(&a, 180, &room));
        for s in &g.strokes {
            strokes[s.kind as usize] += 1;
            sides[usize::from(s.right_lead)] += 1;
            assert_eq!(s.other_hand, 0.);
        }
    }
    eprintln!("WALK_PHRASES expressive={expressive}/512 strokes={strokes:?} leads={sides:?}");
    assert!((180..285).contains(&expressive) && sides.iter().all(|&n| n > 80));
    for k in [
        StrokeKind::Beat,
        StrokeKind::OfferPalm,
        StrokeKind::Sweep,
        StrokeKind::Greeting,
        StrokeKind::Point,
    ] {
        assert!(strokes[k as usize] > 24);
    }
    let mut cfg = HumanMotionConfig {
        locomotion_fraction: 1.,
        ..policy()
    };
    cfg.prompt_sampling.gesture = 0.;
    stage(&mut room, &cfg);
    select(&mut room, &cfg);
    let new = room.fast_human_motion.take().unwrap();
    room.generator_version = 397;
    select(&mut room, &cfg);
    let archived = room.fast_human_motion.take().unwrap();
    assert!(new.actors.iter().any(|a| a.action == Action::Walk));
    for (a, b) in new.actors.iter().zip(&archived.actors) {
        if let Some(mut form) = a.walking_form {
            assert!(a.gestures.is_none() && form.carriage.take().is_some());
            assert_eq!(b.walking_form, Some(form));
            assert_eq!(a.route, b.route);
            let json = serde_json::to_string(b).unwrap();
            assert!(!json.contains("carriage"));
            assert_eq!(*b, serde_json::from_str(&json).unwrap());
        }
    }
}

#[test]
fn fitted_crossing_accepts_only_time_separated_walkers() {
    use crate::scene::procedural_indoor::{humans::body, motion, preparation::SceneGeometry};
    let mut room =
        IndoorManifest::generate_with_humans(93000, IndoorLayout::Cafeteria, 0.65, 0, 0.).unwrap();
    room.objects.clear();
    room.humans = [Vec3::Z, Vec3::X]
        .into_iter()
        .enumerate()
        .map(|(i, axis)| {
            sample_person(
                115 + i as u64,
                i,
                axis * 3.,
                i as f32 * PI * 0.5,
                HumanPoseKind::StandingWalking,
                None,
                false,
            )
        })
        .collect();
    // Endpoints are three metres away from the crossing. Only the timing
    // changes. Fitting the two clothed bodies must still reject a collision.
    for (version, staggered, expected) in [
        (457, true, 1),
        (458, false, 1),
        (458, true, 2),
        (459, false, 1),
        (459, true, 2),
        (460, false, 1),
        (460, true, 2),
    ] {
        room.generator_version = version;
        let actors = room
            .humans
            .iter()
            .map(|h| {
                let mut t = walk_version(h, h.seed, version);
                t.actor_id = h.id;
                let delayed = staggered && h.id == 1;
                let keys = if delayed {
                    [(0, 0.), (79, 0.), (179, 6.)]
                } else {
                    [(0, 0.), (100, 6.), (179, 6.)]
                };
                t.route = keys
                    .into_iter()
                    .map(|(frame, distance_m)| RouteKey {
                        frame,
                        distance_m,
                        yaw: h.yaw,
                        position: h.position.xz() * (1. - distance_m / 3.),
                    })
                    .collect();
                t
            })
            .collect();
        room.fast_human_motion = Some(FastHumanMotion {
            frames: 180,
            strict: false,
            selected: vec![0, 1],
            clearance_fallbacks: Vec::new(),
            actors,
        });
        let mut geometry = SceneGeometry {
            architecture: default(),
            objects: vec![],
            humans: room
                .humans
                .iter()
                .map(|h| body::build_for_scene(&room, h))
                .collect(),
        };
        motion::prepare_world(&mut room, &mut geometry);
        let m = room.fast_human_motion.as_ref().unwrap();
        m.validate(&room).unwrap();
        assert_eq!(
            m.actors.len(),
            expected,
            "generator {version} staggered={staggered}"
        );
        if expected == 2 {
            for key in 0..=358 {
                let at = |i: usize| {
                    room.humans[i].transform().transform_point(
                        geometry.humans[i]
                            .fast_clip
                            .as_ref()
                            .unwrap()
                            .normalized(key as f32 / 358.)
                            .joints[0],
                    )
                };
                assert!(at(0).distance(at(1)) > 2.5);
            }
        }
    }
}

#[test]
fn diagonal_walk_encloses_every_fitted_surface_including_between_keys() {
    let h = sample_person(
        241,
        0,
        Vec3::new(1.9, 0., -1.3),
        0.79,
        HumanPoseKind::StandingWalking,
        None,
        false,
    );
    let body = crate::scene::procedural_indoor::humans::body::build_gesturing(&h);
    let skin = body.activity_skin.as_ref().unwrap();
    let mut t = walk_version(&h, 241, 459);
    t.sample_gestures(88, &h, 180, 459);
    let clip = t.clip(180, &h, &body);
    let tf = h.transform();
    let mut tested = 0;
    for (block, (lo, hi)) in skin.pose_sweeps(&clip, Some(tf.to_matrix())).enumerate() {
        // Include the holds, diagonal turn, shared endpoints and final partial block.
        if !matches!(block, 0 | 8 | 16 | 22 | 27 | 35) {
            continue;
        }
        let mut probes = 0;
        let (min, max) = skin
            .fit_walk_sweep(&clip, block, tf.to_matrix(), |local, direct| {
                probes += 1;
                if probes == 2 {
                    assert_eq!(local, skin.blended_sweep(&clip, block));
                }
                Some(direct)
            })
            .unwrap();
        assert_eq!(probes, 2);
        assert!(skin
            .fit_walk_sweep(&clip, block, tf.to_matrix(), |_, _| None)
            .is_none());
        for half in block * 10..=((block + 1) * 10).min(358) {
            let pose = clip.normalized(half as f32 / 358.);
            let matrices: Vec<_> = skin.palette.iter().map(|b| b.matrix(&pose)).collect();
            for (&surface, part) in &body.parts {
                let ids = &skin.parts[&surface];
                assert_eq!(part.positions.len(), ids.len());
                for (&v, &i) in part.positions.iter().zip(ids) {
                    let p = tf.transform_point(matrices[i as usize].transform_point3(v.into()));
                    assert!(
                        (lo.max(min) - 0.00002).cmple(p).all()
                            && (hi.min(max) + 0.00002).cmpge(p).all(),
                        "block {block} at {half}/358 {surface:?} {p:?}"
                    );
                    tested += 1;
                }
            }
        }
    }
    eprintln!("WALK_FITTED vertices_at_keys_and_half_keys={tested}");
    assert!(tested > 100_000);
}

#[test]
fn a_short_bout_shares_the_distance_between_advancing_steps() {
    let mut legacy_lunges = 0;
    let mut cases = 0;
    let mut lead = [0; 2];
    for seed in [13, 82, 241, 422, 773, 1950] {
        let person = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingWalking,
            None,
            false,
        );
        let body = build_human(&person);
        for (metres, travel_frames) in [
            (0.28, 11),
            (0.84, 14),
            (0.95, 16),
            (1.3, 20),
            (2.6, 43),
            (4.8, 96),
        ] {
            let last = travel_frames + 10;
            let mut take = walk_version(&person, seed, 549);
            take.step_m = 0.57;
            take.route = [(0, 0.), (10, 0.), (last, metres), (last + 9, metres)]
                .map(|(frame, d)| RouteKey {
                    frame,
                    position: Vec2::new(0., -d),
                    distance_m: d,
                    yaw: 0.,
                })
                .into();
            let old = take.clip_at_version(last + 10, &person, &body, 548);
            let clip = take.clip_at_version(last + 10, &person, &body, 549);
            let program = gait::Walk::fit(&take, take.walking_form.unwrap(), &person, &body, 549);
            let height = person.stature;
            let max_span = |clip: &Clip| {
                clip.0
                    .iter()
                    .map(|f| (f.joints[19].z - f.joints[15].z).abs())
                    .fold(0., f32::max)
            };
            let span = max_span(&clip);
            legacy_lunges += usize::from(max_span(&old) > 0.45 * height);
            assert!(
                span < 0.45 * height,
                "{seed} {metres}m span {span} height {height}"
            );
            if metres > 0.7 {
                assert!(span > 0.25, "{seed} {metres}m span {span}");
            }
            let first = &clip.0[0].joints;
            let mut landing = None;
            for (frame, f) in clip.0.iter().enumerate() {
                let phase = program.sample(&take, &person, frame);
                if frame <= 10 || frame >= last {
                    let distance = if frame <= 10 { 0. } else { metres };
                    assert!((phase.root.z + distance).abs() < 1e-5);
                    for foot in [15, 19] {
                        let p = f.joints[foot] - first[foot] + Vec3::Z * distance;
                        assert!(
                            p.length() < 0.001,
                            "{seed} frame {frame} gathered foot drift {p:?}"
                        );
                    }
                }
                if frame > 10 && landing.is_none() {
                    for (i, k) in [(0, 15), (1, 19)] {
                        if (f.joints[k].z - first[k].z).abs() > 0.05 {
                            landing = Some(i);
                            break;
                        }
                    }
                }
                assert!(
                    first[0].y - f.joints[0].y < 0.055 * height,
                    "{seed} {metres}m frame {frame} hip drop {}",
                    first[0].y - f.joints[0].y
                );
            }
            lead[landing.unwrap()] += 1;
            cases += 1;
        }
    }
    assert_eq!(cases, 36);
    assert!(lead.into_iter().all(|n| n > 0));
    assert!(
        legacy_lunges > 0,
        "fixture no longer exercises the original lunge"
    );
}

#[test]
fn fast_walk_uses_the_unused_holds_to_start_and_stop() {
    let h = sample_person(
        148,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingWalking,
        None,
        false,
    );
    let mut take = walk_version(&h, 329, 549);
    let segment = |frame: usize, d: f32| RouteKey {
        frame,
        position: Vec2::new(0., -d),
        yaw: 0.,
        distance_m: d,
    };
    // Matched to the short walk in 8328020. Keep the interior pause and
    // destination, and preserve the duration of the whole take.
    take.route = [
        (0, 0.),
        (53, 0.),
        (65, 0.63),
        (85, 0.63),
        (98, 1.26),
        (179, 1.26),
    ]
    .map(|(time, d)| segment(time, d))
    .into();
    let authored = take.route.clone();
    gait::pace_route(&mut take, h.stature);
    assert_eq!(authored.len(), take.route.len());
    for (a, b) in authored.iter().zip(&take.route) {
        assert_eq!(
            (a.position, a.yaw, a.distance_m),
            (b.position, b.yaw, b.distance_m)
        );
    }
    let k = &take.route;
    assert_eq!(
        (k[0].frame, k[5].frame, k[3].frame - k[2].frame),
        (0, 179, 20)
    );
    assert!(k[2].frame - k[1].frame >= 20 && k[4].frame - k[3].frame >= 20);
    assert!(k[1].frame < 53 && k[4].frame > 98);
    // All spare time can be consumed, without duplicated boundaries.
    for n in 0..20 {
        let mut exact = take.clone();
        exact.route = vec![segment(0, 0.), segment(12, 0.63)];
        if n > 0 {
            exact.route.push(segment(12 + n, 0.63));
        }
        gait::pace_route(&mut exact, h.stature);
        assert_eq!(exact.route[0].frame, 0);
        assert_eq!(exact.route.last().unwrap().frame, 12 + n);
        assert!(exact.route.windows(2).all(|w| w[0].frame < w[1].frame));
        assert_eq!(exact.route.last().unwrap().distance_m, 0.63);
    }
}

#[test]
fn sharp_bend_follows_the_straight_approach_until_the_turn() {
    let h = sample_person(
        29,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingWalking,
        None,
        false,
    );
    let mut take = walk_version(&h, 133, 549);
    for sign in [-1., 1.] {
        take.route = vec![
            RouteKey {
                frame: 0,
                position: Vec2::ZERO,
                yaw: 0.,
                distance_m: 0.,
            },
            RouteKey {
                frame: 50,
                position: Vec2::new(0., -2.),
                yaw: sign * PI * 0.25,
                distance_m: 2.,
            },
            RouteKey {
                frame: 60,
                position: Vec2::new(0., -2.),
                yaw: sign * PI * 0.25,
                distance_m: 2.,
            },
            RouteKey {
                frame: 110,
                position: Vec2::new(-sign * 2., -2.),
                yaw: sign * PI * 0.5,
                distance_m: 4.,
            },
        ];
        let original = take.route.clone();
        gait::pace_route(&mut take, h.stature);
        for frame in 0..=110 {
            let at = |keys: &[RouteKey]| gait::at(keys, frame as f32, |k| k.frame as f32);
            let (p, y, d) = at(&take.route);
            let (before, _, travel) = at(&original);
            assert!(p.distance(before) < 1e-5 && (d - travel).abs() < 1e-5);
            if frame < 36 {
                assert!(y.sin().abs() < 0.01);
            }
            if frame > 74 {
                assert!(y.cos().abs() < 0.01);
            }
        }
        for pair in take.route.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let yaw = b.yaw - a.yaw;
            let speed = yaw.sin().atan2(yaw.cos()).abs() * 20. / (b.frame - a.frame) as f32;
            assert!(speed.is_finite() && speed < 2.62);
        }
    }
}
