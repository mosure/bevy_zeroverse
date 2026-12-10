use super::*;

#[test]
fn seated_styles_follow_the_fitted_elbow_and_respect_each_hand_contact() {
    let mut max_link_error = 0.0_f32;
    let mut max_reach = [0.0_f32; 4];
    for seed in 115..123 {
        let mut h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::SeatedTalking,
            None,
            false,
        );
        h.chair = Some(0);
        let body = build_human(&h);
        let j = &body.local_joints;
        let mut a = SupportedActivity::sample(&h, 1.).unwrap();
        a.start_cycle = 0.37;
        let mut signatures = Vec::new();
        for (i, style) in [
            SeatedGesture::Nod,
            SeatedGesture::DeskGlance,
            SeatedGesture::Explain,
            SeatedGesture::Indicate,
        ]
        .into_iter()
        .enumerate()
        {
            a.seated_gesture = Some(style);
            for lead in [-1., 1.] {
                a.lead = lead;
                for (still, free) in [
                    (SeatedHandMotion::Still, SeatedHandMotion::Arm),
                    (SeatedHandMotion::Wrist, SeatedHandMotion::Arm),
                ] {
                    // Alternate the supported hand as well as the lead hand.
                    let hands = if seed % 2 == 0 {
                        [still, free]
                    } else {
                        [free, still]
                    };
                    a.action = SupportedAction::Seated { hands };
                    let clip = Clip::new(&a, &h, &body);
                    let first = clip.at(a.phase(0.));
                    assert!(first.head.angle_between(body.local_head_rotation) > 0.02);
                    assert_eq!(clip.0[0].joints, clip.0.last().unwrap().joints);
                    assert_eq!(clip.0[0].head, clip.0.last().unwrap().head);
                    if lead > 0. && still == SeatedHandMotion::Still {
                        let direction = first.head * Vec3::NEG_Z;
                        assert!(signatures
                            .iter()
                            .all(|p: &Vec3| p.distance(direction) > 0.01));
                        signatures.push(direction);
                    }
                    for f in &clip.0 {
                        assert!(f
                            .bones
                            .iter()
                            .all(|m| m.is_finite() && m.determinant() > 0.99));
                        assert_eq!(f.joints[0], j[0]);
                        assert_eq!(&f.joints[13..], &j[13..]);
                        for (k, hand) in [5, 9].into_iter().zip(hands) {
                            for b in k..k + 3 {
                                max_link_error = max_link_error.max(
                                    (j[b].distance(j[b + 1])
                                        - f.joints[b].distance(f.joints[b + 1]))
                                    .abs(),
                                );
                            }
                            let bend = |j: &[Vec3]| {
                                (j[k + 1] - j[k])
                                    .angle_between(j[k + 2] - j[k + 1])
                                    .to_degrees()
                            };
                            let angle = bend(&f.joints);
                            assert!(
                                (bend(j).min(8.) - 0.02..=bend(j).max(145.) + 0.02)
                                    .contains(&angle),
                                "{style:?} {angle}"
                            );
                            match hand {
                                SeatedHandMotion::Still => {
                                    assert_eq!(&f.joints[k..k + 4], &j[k..k + 4])
                                }
                                SeatedHandMotion::Wrist => {
                                    assert_eq!(&f.joints[k..k + 3], &j[k..k + 3])
                                }
                                SeatedHandMotion::Forearm => {
                                    assert_eq!(&f.joints[k..k + 2], &j[k..k + 2])
                                }
                                SeatedHandMotion::Arm => {
                                    max_reach[i] =
                                        max_reach[i].max(f.joints[k + 3].distance(j[k + 3]))
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(max_link_error < 0.0001 && max_reach.iter().all(|v| *v > 0.015));
    eprintln!(
        "SEATED_FIT {}",
        serde_json::json!({"bodies":8,"clips":128,"max_link_error_m":max_link_error,"max_hand_travel_m":max_reach})
    );
}

#[test]
fn walker_anticipates_both_turn_directions_without_slipping_across_the_yaw_seam() {
    let h = sample_person(
        415,
        0,
        Vec3::ZERO,
        3.0,
        HumanPoseKind::StandingWalking,
        None,
        false,
    );
    let body = build_human(&h);
    for sign in [-1., 1.] {
        let mut take = take(Action::Walk);
        take.route = [
            (0, 0., 3.02),
            (40, 1.6, 3.02),
            (60, 2.35, -2.60),
            (159, 5.8, -2.60),
        ]
        .map(|(frame, distance_m, yaw)| RouteKey {
            frame,
            position: Vec2::new(0., distance_m),
            yaw: sign * yaw,
            distance_m,
        })
        .into();
        let control = take.clip(160, &h, &body);
        take.gaze_lead_seconds = 0.65;
        let looking = take.clip(160, &h, &body);
        let anticipation = |i: usize| {
            (looking.0[i].head * control.0[i].head.inverse())
                .to_euler(EulerRot::YXZ)
                .0
        };
        assert!(anticipation(36) * sign > 0.15);
        assert!(anticipation(0).abs() < 1e-5 && anticipation(75).abs() < 1e-5);
        for (a, b) in looking.0.iter().zip(&control.0) {
            assert!(a.head.angle_between(b.head) < 0.68);
            assert_eq!(a.joints[0], b.joints[0]);
            assert_eq!(&a.joints[5..], &b.joints[5..]);
        }
    }
}

#[test]
fn older_station_and_route_recipes_replay_without_a_new_phase_or_gesture() {
    let mut room =
        IndoorManifest::generate_with_humans(93000, IndoorLayout::YogaStudio, 0.65, 0, 1.).unwrap();
    room.generator_version = 371;
    select(&mut room, &policy());
    for a in room
        .supported_activities
        .iter()
        .filter(|a| a.action == SupportedAction::Stretch)
    {
        assert!(matches!(
            a.mat_flow,
            Some(MatFlow::OverheadReach | MatFlow::SideBend | MatFlow::TrunkTurn)
        ));
        assert!(a.start_cycle > 0.);
    }
    room.generator_version = 370;
    select(&mut room, &policy());
    let mut a = room
        .supported_activities
        .iter()
        .find(|a| a.action == SupportedAction::Stretch)
        .unwrap()
        .clone();
    let h = room.humans.iter().find(|h| h.id == a.actor_id).unwrap();
    let json = serde_json::to_value(&a).unwrap();
    assert!(json.get("start_cycle").is_none() && json.get("seated_gesture").is_none());
    assert_eq!(
        serde_json::from_value::<SupportedActivity>(json).unwrap(),
        a
    );
    assert_eq!(a.phase(0.), 0.);
    assert!(a.fits_actor(h));
    for phase in [-0.01, 1., f32::NAN] {
        a.start_cycle = phase;
        assert!(!a.fits_actor(h));
    }
    a.start_cycle = 0.21;
    a.seated_gesture = Some(SeatedGesture::Explain);
    assert!(!a.fits_actor(h));
    let json = serde_json::to_value(take(Action::Walk)).unwrap();
    assert!(json.get("gaze_lead_seconds").is_none());
    assert_eq!(
        serde_json::from_value::<Take>(json)
            .unwrap()
            .gaze_lead_seconds,
        0.
    );
}

#[test]
fn mat_weight_bearing_moves_the_fitted_body_and_keeps_both_shoes_planted() {
    let mut bodies = 0;
    let mut max_link_error = 0.0_f32;
    let mut drops = [(f32::INFINITY, 0.0_f32); 3];
    for seed in 93000..93008 {
        let room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::YogaStudio, 0.65, 0, 1.)
                .unwrap();
        for h in room
            .humans
            .iter()
            .filter(|h| h.pose == HumanPoseKind::StandingStretching)
            .take(3)
        {
            let body = build_human(h);
            let rest = &body.local_joints;
            let mut activity = SupportedActivity::sample(h, 1.).unwrap();
            bodies += 1;
            for (i, flow) in [
                MatFlow::ChairPose,
                MatFlow::HipHinge,
                MatFlow::LateralWeightShift,
            ]
            .into_iter()
            .enumerate()
            {
                activity.mat_flow = Some(flow);
                for amp in [0.64, 1.] {
                    activity.amplitude = amp;
                    let clip = Clip::new(&activity, h, &body);
                    assert_eq!(clip.0[0].joints, clip.0.last().unwrap().joints);
                    let peak = clip.normalized(if i == 2 { 0.25 } else { 0.5 });
                    let drop = rest[0].y - peak.joints[0].y;
                    assert!(drop > 0.035 && drop < 0.26, "{seed} {flow:?} drop {drop}");
                    drops[i].0 = drops[i].0.min(drop);
                    drops[i].1 = drops[i].1.max(drop);
                    let hold = clip.normalized(if i == 2 { 0.27 } else { 0.54 });
                    assert!(hold.joints[0].distance(peak.joints[0]) < 1e-5);
                    if i == 2 {
                        let other = clip.normalized(0.75).joints[0].x;
                        assert!((other - rest[0].x) * (peak.joints[0].x - rest[0].x) < 0.);
                        assert!((other - peak.joints[0].x).abs() > 0.04);
                    }
                    let mut previous_knees = [rest[14], rest[18]];
                    for n in 0..=192 {
                        let f = clip.normalized(n as f32 / 192.);
                        assert!(f.bones.iter().all(|m| m.is_finite()));
                        for (side, k) in [13, 17].into_iter().enumerate() {
                            let hip = f.joints[k];
                            let knee = f.joints[k + 1];
                            let ankle = f.joints[k + 2];
                            assert_eq!(ankle, rest[k + 2]);
                            assert_eq!(f.joints[k + 3], rest[k + 3]);
                            assert_eq!(f.bones[k + 2], Mat4::IDENTITY);
                            let bend =
                                (knee - hip).reject_from_normalized((ankle - hip).normalize());
                            assert!(bend.dot(Vec3::NEG_Z) > 0., "{seed} {flow:?} inverted knee");
                            assert!(
                                knee.distance(previous_knees[side]) < 0.035,
                                "{seed} {flow:?} knee snap"
                            );
                            previous_knees[side] = knee;
                        }
                        for (j, &parent) in HUMAN_BONE_PARENTS
                            .iter()
                            .enumerate()
                            .skip(1)
                            .filter(|(j, _)| *j != 4)
                        {
                            let parent = parent as usize;
                            max_link_error = max_link_error.max(
                                (f.joints[j].distance(f.joints[parent])
                                    - rest[j].distance(rest[parent]))
                                .abs(),
                            );
                        }
                    }
                }
            }
        }
    }
    assert!(bodies >= 16);
    assert!(max_link_error < 0.0015, "{max_link_error} m");
    eprintln!(
        "MAT_FIT {}",
        serde_json::json!({"bodies": bodies, "clips":6*bodies,"drop_m":drops,"max_interpolated_link_error_m":max_link_error})
    );
}

#[test]
fn mat_hip_and_knee_motion_is_checked_against_furnished_geometry() {
    use crate::scene::procedural_indoor::{materials::Surface, motion, preparation::SceneGeometry};
    let mut room =
        IndoorManifest::generate_with_humans(93000, IndoorLayout::YogaStudio, 0.65, 0, 1.).unwrap();
    let i = room
        .humans
        .iter()
        .position(|h| h.pose == HumanPoseKind::StandingStretching)
        .unwrap();
    let h = &room.humans[i];
    let mut a = SupportedActivity::sample(h, 1.).unwrap();
    a.mat_flow = Some(MatFlow::ChairPose);
    a.amplitude = 1.;
    let tf = h.transform();
    room.supported_activities = vec![a.clone()];
    let (mut g, _) = bevy::tasks::block_on(SceneGeometry::build(&room));
    motion::prepare(&mut room, &mut g);
    assert_eq!(room.supported_activities.len(), 1);
    let clip = g.humans[i].fast_clip.take().unwrap();
    let stance = &clip.0[0].joints;
    let loaded = clip.normalized(0.5);
    let knee = [14, 18]
        .into_iter()
        .max_by(|&a, &b| {
            loaded.joints[a]
                .distance_squared(stance[a])
                .total_cmp(&loaded.joints[b].distance_squared(stance[b]))
        })
        .unwrap();
    assert!(loaded.joints[knee].distance(stance[knee]) > 0.10);
    // Place an obstruction in the loaded knee's path. The carrier and mat are
    // identical to the admitted control, as are the other room occupants.
    g.architecture
        .part(Surface::Wood, "mat_knee_obstruction")
        .cuboid(
            Vec3::splat(0.06),
            0.,
            Transform::from_translation(tf.transform_point(loaded.joints[knee])),
        );
    room.supported_activities = vec![a];
    motion::prepare(&mut room, &mut g);
    assert!(room.supported_activities.is_empty());
    assert!(g.humans[i].fast_clip.is_none());
}
