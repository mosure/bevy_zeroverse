use super::*;
use crate::scene::procedural_indoor::layout::IndoorLayout;
#[cfg(not(target_arch = "wasm32"))]
mod capture;
mod cardio;
mod encounters;
mod gestures;
mod hands;
mod idle;
mod lowering;
mod meeting;
mod phrasing;
mod qualification;
mod rhythm;
mod stations;
mod surface;
mod temporal_face;
mod terrace;
mod transitions;
mod walking;

pub(crate) fn walking_fixture(h: &IndoorHuman, mesh: &HumanAssembly) -> Clip {
    walking::walk_version(h, h.seed, bevy_zeroverse_capture::GENERATOR_VERSION).clip(180, h, mesh)
}

fn policy() -> HumanMotionConfig {
    HumanMotionConfig {
        engine: HumanMotionEngine::Procedural,
        fraction: 1.,
        max_actors: 8,
        ..default()
    }
}
/// Generators 373–376 predate the independent facial clock. Check its
/// provenance before comparing the rest of each take to the old recipe.
fn verify_and_strip_face(scene: &IndoorManifest, take: &mut Take, frames: usize) {
    let h = scene.humans.iter().find(|h| h.id == take.actor_id).unwrap();
    let seconds = (frames - 1) as f32 / crate::human_motion::POSE_HZ;
    assert_eq!(
        take.facial_motion.take().unwrap(),
        FacialMotion::sample(h, scene, seconds, take.action == Action::Converse).unwrap()
    );
}

fn take(action: Action) -> Take {
    Take {
        actor_id: 0,
        action,
        lead: 1.,
        amplitude: 0.95,
        frequency_hz: 0.25,
        phase: 0.,
        step_m: 0.46,
        gaze_lead_seconds: 0.,
        walking_form: None,
        gestures: None,
        facial_motion: None,
        floor_motion: None,
        route: vec![],
        pickup: None,
        proposed: None,
        swept_bounds: Vec::new(),
    }
}

#[test]
fn fast_policy_is_explicit_and_round_trips_without_model_support() {
    assert_eq!(
        HumanMotionConfig::parse("{}").unwrap().engine,
        HumanMotionEngine::Ardy
    );
    let cfg = HumanMotionConfig::parse(r#"{"engine":"fast","frames":240}"#).unwrap();
    assert_eq!(cfg.engine, HumanMotionEngine::Procedural);
    cfg.check_runtime().unwrap();
    assert_eq!(serde_json::to_value(cfg).unwrap()["engine"], "procedural");
    assert!(HumanMotionConfig::parse(r#"{"engine":"unknown"}"#).is_err());
}

#[test]
fn all_free_actions_preserve_bone_lengths_floor_contacts_and_finite_skin_matrices() {
    let mut lowest_pick = 1.0_f32;
    for seed in [13, 115, 241] {
        let h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.6,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        let body = build_human(&h);
        let j = &body.local_joints;
        for action in [
            Action::Look,
            Action::Converse,
            Action::Reach,
            Action::Wave,
            Action::Stretch,
            Action::Bend,
            Action::FloorReach,
            Action::Sway,
        ] {
            let clip = take(action).clip(160, &h, &body);
            let mut head_turn = 0.0_f32;
            let mut hand_travel = 0.0_f32;
            for f in &clip.0 {
                assert!(f
                    .bones
                    .iter()
                    .all(|m| m.is_finite() && m.determinant() > 0.98));
                for k in [5, 9, 13, 17] {
                    for b in k..k + 3 {
                        assert!(
                            (f.joints[b].distance(f.joints[b + 1]) - j[b].distance(j[b + 1])).abs()
                                < 0.0003
                        );
                    }
                }
                for k in [15, 19] {
                    assert!(f.joints[k].distance(j[k]) < 0.0003);
                }
                hand_travel = hand_travel.max(f.joints[12].distance(clip.0[0].joints[12]));
                head_turn = head_turn.max(f.head.angle_between(clip.0[0].head));
                if action == Action::FloorReach {
                    lowest_pick = lowest_pick.min(f.joints[12].y);
                }
            }
            assert!(head_turn > 0.12);
            if action != Action::Look {
                assert!(hand_travel > 0.045, "{action:?} {hand_travel}");
            }
        }
    }
    assert!(lowest_pick < 0.28, "pickup hand stayed at {lowest_pick} m");
    eprintln!("Lowest pickup hand {lowest_pick:.3} m");
}

#[test]
fn two_handed_pickups_fit_real_bodies_before_the_ball_leaves_the_floor() {
    let mut feasible = 0;
    let mut peak_error = 0.0_f32;
    for seed in 20..36 {
        let h = sample_person(
            seed,
            1,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingWalking,
            None,
            false,
        );
        let body = build_human(&h);
        let prop = Pickup {
            object_id: 0,
            center: Vec3::new(0., 0.115, -0.455),
            radius: 0.115,
            lift_m: 0.40 * h.stature,
        };
        let mut a = take(Action::PickUp);
        a.phase = seed as f32 * 0.71;
        a.pickup = Some(prop);
        let clip = a.clip(160, &h, &body);
        // Reach arcs change only the transition to and from a grip.
        // Preserve exact contact, support and head animation across versions.
        let prior = a.clip_at_version(160, &h, &body, PICKUP_ARC_VERSION - 1);
        let mut changed = 0;
        for (i, (before, after)) in prior.0.iter().zip(&clip.0).enumerate() {
            let (grip, _, _) = prop.movement(i as f32 / 20., a.frequency_hz);
            assert_eq!(&before.joints[..5], &after.joints[..5]);
            assert_eq!(&before.joints[13..], &after.joints[13..]);
            if grip == 0. || grip == 1. {
                assert_eq!(before.joints, after.joints);
                assert_eq!(before.bones, after.bones);
            } else if before.joints != after.joints {
                changed += 1;
            }
        }
        assert!(changed > 0);
        let clear = prop.clears_body(&clip, a.frequency_hz);
        feasible += usize::from(clear);
        if !clear {
            let mut closest = (f32::INFINITY, 0, 0);
            for (i, f) in clip.0.iter().enumerate() {
                let lift = prop.movement(i as f32 / 20., a.frequency_hz).2;
                let center = prop.center + Vec3::Y * lift;
                for (start, d2, clearance) in prop.body_distances(center, &f.joints) {
                    let gap = d2.sqrt() - clearance;
                    if gap < closest.0 {
                        closest = (gap, start, i);
                    }
                }
            }
            eprintln!("Body {seed} minimum ball separation/landmark/frame {closest:?}");
        }
        for (i, f) in clip.0.iter().enumerate() {
            let (grip, _, lift) = prop.movement(i as f32 / 20., a.frequency_hz);
            if lift > 0. {
                assert_eq!(grip, 1.);
                for (k, side) in [(8, -1.), (12, 1.)] {
                    let target = prop.center + Vec3::Y * lift + Vec3::X * prop.radius * side;
                    peak_error = peak_error.max(f.joints[k].distance(target));
                }
            }
        }
    }
    eprintln!(
        "Fitted pickup body clearance {feasible}/16, peak lifted hand error {peak_error:.5} m"
    );
    assert!(feasible >= 12 && peak_error < 0.012);
}

#[test]
fn curved_walk_plants_the_stance_foot_in_room_space_and_seeks_reversibly() {
    let h = sample_person(
        422,
        0,
        Vec3::new(1.2, 0., -1.5),
        0.8,
        HumanPoseKind::StandingWalking,
        None,
        false,
    );
    let body = build_human(&h);
    let p = h.position.xz();
    let mut program = take(Action::Walk);
    program.route = [
        (0, p, 0., 0.),
        (20, p, 0., 0.),
        (65, p + Vec2::new(0., -2.), -0.25, 2.),
        (82, p + Vec2::new(0., -2.), -0.25, 2.),
        (120, p + Vec2::new(0.8, -3.), -0.68, 2. + 1.28),
        (159, p + Vec2::new(0.8, -3.), -0.68, 2. + 1.28),
    ]
    .into_iter()
    .map(|(frame, position, yaw, distance_m)| RouteKey {
        frame,
        position,
        yaw,
        distance_m,
    })
    .collect();
    let clip = program.clip(160, &h, &body);
    let mut lift = [0.0_f32; 2];
    let mut peak_slip = 0.0_f32;
    for (i, w) in clip.0.windows(2).enumerate() {
        let mut best = f32::INFINITY;
        for (side, k) in [15, 19].into_iter().enumerate() {
            best = best.min(w[0].joints[k].distance(w[1].joints[k]));
            lift[side] = lift[side].max(w[0].joints[k].y - body.local_joints[k].y);
            for b in k - 2..k {
                assert!(
                    (w[1].joints[b + 1].distance(w[1].joints[b])
                        - body.local_joints[b + 1].distance(body.local_joints[b]))
                    .abs()
                        < 0.0001
                );
            }
        }
        peak_slip = peak_slip.max(best);
        if i < 19 || (66..81).contains(&i) || i > 121 {
            for k in [15, 19] {
                assert!(w[0].joints[k].distance(w[1].joints[k]) < 0.0001);
                assert!((w[0].joints[k].y - body.local_joints[k].y).abs() < 0.0001);
            }
        }
    }
    assert!(
        peak_slip < 0.001,
        "both stance feet moved {peak_slip} m per frame"
    );
    assert!(lift.iter().all(|&h| h > 0.04));
    assert!(clip.0[0].joints[0].distance(clip.0[159].joints[0]) > 3.);
    let reference = clip.normalized(0.63);
    assert_ne!(clip.normalized(0.14).joints, reference.joints);
    assert_eq!(clip.normalized(0.63).joints, reference.joints);
    eprintln!("Peak stance displacement {peak_slip:.6} m, foot lifts {lift:?}");
}

#[test]
fn heel_strikes_have_contralateral_arm_swing() {
    let h = sample_person(
        422,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingWalking,
        None,
        false,
    );
    let body = build_human(&h);
    let mut a = take(Action::Walk);
    a.route = vec![
        RouteKey {
            frame: 0,
            position: Vec2::ZERO,
            yaw: 0.,
            distance_m: 0.,
        },
        RouteKey {
            frame: 159,
            position: Vec2::new(0., -5.),
            yaw: 0.,
            distance_m: 5.,
        },
    ];
    let clip = a.clip(160, &h, &body);
    let mut strikes = 0;
    for f in &clip.0[22..137] {
        let feet = f.joints[15].z - f.joints[19].z;
        if feet.abs() > 0.30 {
            let wrists = f.joints[7].z - f.joints[11].z;
            assert!(feet * wrists < 0., "feet {feet} wrists {wrists}");
            strikes += 1;
        }
    }
    assert!(strikes > 20);
}

#[test]
fn long_gestures_vary_their_beats_and_keep_both_feet_grounded() {
    let h = sample_person(
        31,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingRelaxed,
        None,
        false,
    );
    let body = build_human(&h);
    let a = take(Action::Wave);
    let clip = a.clip(1200, &h, &body);
    let wrist: Vec<_> = clip.0.iter().step_by(80).map(|f| f.joints[11].y).collect();
    let low = wrist.iter().copied().fold(f32::INFINITY, f32::min);
    let high = wrist.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert!(high - low > 0.16);
    let soles = [15, 19].map(|k| {
        body.parts[&HumanSurface::Sole]
            .positions
            .iter()
            .map(|p| Vec3::from(*p))
            .filter(|p| {
                (p.x - body.local_joints[k].x).abs() < (p.x - body.local_joints[34 - k].x).abs()
            })
            .min_by(|a, b| a.y.total_cmp(&b.y))
            .unwrap()
    });
    for f in &clip.0 {
        assert!(f.joints.iter().all(|j| j.is_finite()));
        for (k, rest) in [15, 19].into_iter().zip(soles) {
            assert!((f.bones[k].transform_point3(rest).y - rest.y).abs() < 0.0003);
        }
    }
}

#[test]
fn all_three_mat_flows_move_the_upper_body_over_fixed_foot_contacts() {
    let room =
        IndoorManifest::generate_with_humans(93000, IndoorLayout::YogaStudio, 0.65, 0, 1.).unwrap();
    let h = room
        .humans
        .iter()
        .find(|h| {
            matches!(
                h.exercise_support(),
                Some(exercise::ExerciseSupport::Mat { .. })
            )
        })
        .unwrap();
    let body = build_human(h);
    let mut a = SupportedActivity::sample(h, 1.).unwrap();
    a.cycles = 9.5;
    assert_eq!(a.cycles_at(0.37), 0.37 * a.cycles);
    a.cadence_variation = 0.20;
    let elapsed: Vec<_> = (0..=100).map(|i| a.cycles_at(i as f32 / 100.)).collect();
    assert_eq!((elapsed[0], elapsed[100]), (0., 9.5));
    assert!(elapsed.windows(2).all(|w| w[0] < w[1]));
    assert!(elapsed
        .iter()
        .enumerate()
        .any(|(i, c)| (c - 0.095 * i as f32).abs() > 0.1));
    let mut signatures = Vec::new();
    for flow in [
        MatFlow::OverheadReach,
        MatFlow::SideBend,
        MatFlow::TrunkTurn,
    ] {
        a.mat_flow = Some(flow);
        let clip = Clip::new(&a, h, &body);
        let rest = &clip.0[0];
        let middle = clip.at(0.5 * PI);
        for f in &clip.0 {
            for k in [15, 16, 19, 20] {
                assert!(f.joints[k].distance(rest.joints[k]) < 0.0001);
            }
            assert!(f.bones.iter().all(|b| b.is_finite()));
        }
        assert_eq!(rest.joints, clip.0.last().unwrap().joints);
        assert!(
            middle.joints[8]
                .distance(rest.joints[8])
                .max(middle.joints[12].distance(rest.joints[12]))
                > 0.025
        );
        let signature = middle.joints[8];
        assert!(signatures
            .iter()
            .all(|p: &Vec3| p.distance(signature) > 0.008));
        signatures.push(signature);
    }
}

#[test]
fn seeded_cast_covers_actions_and_stations_and_replays_without_rng_coupling() {
    use std::collections::{BTreeMap, BTreeSet};
    let mut actions = BTreeSet::new();
    let mut sides = BTreeSet::new();
    let mut distinct = BTreeSet::new();
    let mut starts = BTreeMap::<_, [u32; 4]>::new();
    let mut seated = BTreeMap::new();
    let mut mat_flows = BTreeMap::new();
    for kind in [
        IndoorLayout::Coworking,
        IndoorLayout::Hallway,
        IndoorLayout::FitnessRoom,
        IndoorLayout::YogaStudio,
        IndoorLayout::CyclingStudio,
    ] {
        for seed in 93000..93028 {
            let mut room = IndoorManifest::generate_with_humans(seed, kind, 0.65, 0, 1.).unwrap();
            let mut copy = room.clone();
            let c = HumanMotionConfig {
                locomotion_fraction: 0.45,
                ..policy()
            };
            stage(&mut room, &c);
            stage(&mut copy, &c);
            select(&mut room, &c);
            select(&mut copy, &c);
            assert_eq!(room.fast_human_motion, copy.fast_human_motion);
            assert_eq!(room.supported_activities, copy.supported_activities);
            let m = room.fast_human_motion.as_ref().unwrap();
            m.validate(&room).unwrap();
            assert!(m.selected.len() <= c.max_actors);
            for a in &m.actors {
                actions.insert(format!("{:?}", a.action));
                sides.insert(a.lead as i8);
                distinct.insert(a.phase.to_bits());
                if a.action == Action::Walk {
                    assert!((0.24..0.8).contains(&a.gaze_lead_seconds));
                    assert!((1.2 - 1e-4..=15.001).contains(&a.route.last().unwrap().distance_m));
                    assert!(a.route.windows(2).all(|w| w[0].frame < w[1].frame));
                }
            }
            let mut phases = BTreeSet::new();
            for a in &room.supported_activities {
                let role = match a.action {
                    SupportedAction::Seated { .. } => {
                        if let Some(gesture) = a.seated_gesture {
                            *seated.entry(format!("{gesture:?}")).or_insert(0_u32) += 1;
                        } else {
                            assert!(a.seated_phrases.as_ref().is_some_and(SeatedPhrases::valid));
                        }
                        "Seated"
                    }
                    SupportedAction::Pedal { .. } => "Cycle",
                    SupportedAction::BeltWalk => "Treadmill",
                    SupportedAction::Stretch => {
                        *mat_flows
                            .entry(format!("{:?}", a.mat_flow.unwrap()))
                            .or_insert(0_u32) += 1;
                        "Yoga"
                    }
                };
                actions.insert(role.into());
                starts.entry(role).or_default()[(4. * a.start_cycle) as usize] += 1;
                assert!(
                    phases.insert(a.start_cycle.to_bits()),
                    "two cast members share their phase in room {seed}"
                );
            }
            select(
                &mut copy,
                &HumanMotionConfig {
                    fraction: 0.,
                    ..policy()
                },
            );
            assert!(copy.fast_human_motion.unwrap().selected.is_empty());
        }
    }
    assert_eq!(actions.len(), 13, "{actions:?}");
    assert_eq!(sides.len(), 2);
    assert!(distinct.len() > 100);
    assert_eq!(starts.len(), 4);
    for (kind, bins) in &starts {
        assert!(bins.iter().all(|n| *n > 0), "{kind}: {bins:?}");
    }
    assert_eq!(seated.len(), 4);
    assert_eq!(mat_flows.len(), 6);
    eprintln!(
        "STATION_SAMPLING {}",
        serde_json::json!({"phase_quartiles":starts, "chair_gestures":seated,"mat_flows":mat_flows})
    );
    eprintln!(
        "140 seeded rooms, actions {actions:?}, {} distinct free-actor phases",
        distinct.len()
    );
}

#[test]
fn malformed_manifest_motion_never_reaches_skin_or_route_indexing() {
    let mut room =
        IndoorManifest::generate_with_humans(93000, IndoorLayout::Conference, 0.65, 0, 1.).unwrap();
    select(&mut room, &policy());
    let mut m = room.fast_human_motion.clone().unwrap();
    m.frames = 0;
    assert!(m.validate(&room).is_err());
    m.frames = 160;
    let mut t = take(Action::Walk);
    t.actor_id = m.selected[0];
    room.supported_activities.clear();
    m.actors = vec![t.clone()];
    assert!(m.validate(&room).is_err());
    t.action = Action::Look;
    m.actors = vec![t.clone(), t];
    assert!(m.validate(&room).is_err());
    m.actors.clear();
    m.strict = true;
    room.fast_human_motion = Some(m.clone());
    assert!(m.acceptance(&room).is_err());
    assert_eq!(m.report(&room).rejected.len(), m.selected.len());
}

#[test]
fn zero_weight_standing_actions_are_also_excluded_from_clearance_fallbacks() {
    let mut room =
        IndoorManifest::generate_with_humans(93002, IndoorLayout::Hallway, 0.65, 0, 1.).unwrap();
    let mut cfg = policy();
    cfg.prompt_sampling.gesture = 0.;
    cfg.prompt_sampling.idle = 0.;
    select(&mut room, &cfg);
    let recipe = room.fast_human_motion.unwrap();
    assert!(recipe.clearance_fallbacks.is_empty());
    assert!(recipe.actors.iter().all(|a| !matches!(
        a.action,
        Action::Converse | Action::Reach | Action::Wave | Action::Look
    )));
}
