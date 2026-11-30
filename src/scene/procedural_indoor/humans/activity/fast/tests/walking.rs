use super::*;
use crate::scene::procedural_indoor::humans::activity::binding::shoe_side;

pub(super) fn walk(h: &IndoorHuman, seed: u64) -> Take {
    let mut t = take(Action::Walk);
    let mut r = stream(seed, 23);
    t.phase = r.random_range(0.0..TAU);
    t.walking_form = Some(WalkingForm::sample(seed.is_multiple_of(2), &mut r));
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
        let a = walk(&h, seed);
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
    eprintln!("SHOES bodies=8 samples=2872 worst_penetration_m={penetration:.7} highest_support_m={highest_support:.7} contact_slip_m={slip:.7} contact_pairs={contacts} min_knee_deg={min_knee_deg:.2} min_peak_toe_heel_deg={:?} peak_clearance_m={clearance:?}",pitch_range.map(f32::to_degrees));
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
fn gait_distribution_replays_and_responds_to_effort() {
    let mut calm = [0.; 3];
    let mut brisk = [0.; 3];
    let mut widths = std::collections::HashSet::new();
    for seed in 0..256 {
        for (energetic, sum) in [(false, &mut calm), (true, &mut brisk)] {
            let a = WalkingForm::sample(energetic, &mut stream(seed, 11));
            assert!(a.valid());
            assert_eq!(a, WalkingForm::sample(energetic, &mut stream(seed, 11)));
            sum[0] += a.toe_off_rad;
            sum[1] += a.clearance_fraction;
            sum[2] += a.contact_fraction;
            widths.insert((a.track_fraction * 1000.).round() as i32);
        }
    }
    assert!(
        widths.len() > 28
            && brisk[0] > 1.20 * calm[0]
            && brisk[1] > 1.13 * calm[1]
            && brisk[2] < 0.92 * calm[2]
    );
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
    for (now, previous) in current.actors.iter().zip(&old.actors) {
        assert_eq!(now.walking_form.is_some(), now.action == Action::Walk);
        assert!(!serde_json::to_value(previous)
            .unwrap()
            .as_object()
            .unwrap()
            .contains_key("walking_form"));
        let mut stripped = now.clone();
        stripped.walking_form = None;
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
    let program = gait::Walk::fit(&take, take.walking_form.unwrap(), &h, &body);
    let mut steps = Vec::new();
    let mut previous_phase = 0.;
    let mut extreme = 0;
    let clip = take.clip(360, &h, &body);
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
                let wrists = f.joints[7].z - f.joints[11].z;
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
