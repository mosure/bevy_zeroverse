use super::*;
use crate::scene::procedural_indoor::{
    layout::IndoorLayout,
    motion::{self, IndoorMotionConfig, IndoorMotionReport},
    objects,
    preparation::SceneGeometry,
};

fn participant(layout: IndoorLayout, kind: HumanPoseKind) -> (IndoorManifest, usize) {
    for seed in 93000..93128 {
        let scene = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 1.).unwrap();
        if let Some(i) = scene.humans.iter().position(|h| h.pose == kind) {
            return (scene, i);
        }
    }
    panic!("no {kind:?} participants found in {layout:?}")
}
#[test]
fn fitted_participants_keep_contacts_lengths_and_repeatable_phases() {
    for (layout, pose) in [
        (IndoorLayout::CyclingStudio, HumanPoseKind::Cycling),
        (IndoorLayout::FitnessRoom, HumanPoseKind::TreadmillWalking),
        (IndoorLayout::YogaStudio, HumanPoseKind::StandingStretching),
        (IndoorLayout::Conference, HumanPoseKind::SeatedListening),
    ] {
        let (scene, i) = participant(layout, pose);
        let h = &scene.humans[i];
        let body = build_human(h);
        let mut a = SupportedActivity::sample(h, 1.).unwrap();
        assert!(fit_pedals(&mut a, h, &body.local_joints));
        let clip = Clip::new(&a, h, &body.local_joints, body.local_head_rotation);
        let j = &body.local_joints;
        let mut joint_error = 0.0_f32;
        let mut excursion = [0.0_f32; 21];
        let mut pedal_error = 0.0_f32;
        for k in 0..=384 {
            let p = TAU * k as f32 / 384.;
            let f = clip.at(p);
            let q = &f.joints;
            for (v, &parent) in HUMAN_BONE_PARENTS.iter().enumerate().skip(1) {
                let error =
                    (q[v].distance(q[parent as usize]) - j[v].distance(j[parent as usize])).abs();
                if v != 4 {
                    joint_error = joint_error.max(error);
                }
                excursion[v] = excursion[v].max(q[v].distance(j[v]));
            }
            for side in 0..2 {
                let foot = 15 + side * 4;
                if matches!(
                    pose,
                    HumanPoseKind::Cycling | HumanPoseKind::TreadmillWalking
                ) {
                    let k = foot - 2;
                    let axis = (q[foot] - q[k]).normalize();
                    let bend = (q[k + 1] - q[k]).reject_from_normalized(axis);
                    assert!(bend.z < 0., "{pose:?} backwards knee at phase {p}");
                }
                match h.exercise_support() {
                    Some(exercise::ExerciseSupport::Cycle { contacts, .. }) => {
                        let v = (contacts.pedals[side]
                            - (contacts.pedals[0] + contacts.pedals[1]) * 0.5)
                            .with_x(0.);
                        let d = Quat::from_rotation_x(-a.crank_angle(p)) * v - v;
                        pedal_error = pedal_error.max((q[foot] - j[foot]).distance(d));
                        assert_eq!(q[7 + 4 * side], j[7 + 4 * side]);
                        assert_eq!(q[0], j[0]);
                    }
                    Some(exercise::ExerciseSupport::Mat { .. }) => assert_eq!(q[foot], j[foot]),
                    Some(exercise::ExerciseSupport::Treadmill { usable_m, .. }) => {
                        let d = q[foot] - j[foot];
                        assert!(d.y >= -0.0001 && d.y < 0.07);
                        assert!(q[foot].z.abs() + 0.26 * h.stature / 1.75 < usable_m.y * 0.5);
                        assert!((q[15].y - j[15].y).min(q[19].y - j[19].y).abs() < 0.0001);
                    }
                    None => {
                        assert_eq!(q[0], j[0]);
                        assert_eq!(q[foot], j[foot]);
                    }
                }
            }
        }
        assert!(
            joint_error < 0.0025,
            "{pose:?} link length error {joint_error}"
        );
        assert!(pedal_error < 0.0008, "foot/pedal error {pedal_error}");
        assert_eq!(clip.at(0.).joints.as_slice(), j);
        assert!(clip
            .at(TAU)
            .joints
            .iter()
            .zip(j)
            .all(|(a, b)| a.distance(*b) < 1e-6));
        if matches!(
            pose,
            HumanPoseKind::Cycling | HumanPoseKind::TreadmillWalking
        ) {
            assert!(excursion[15] > 0.055, "{pose:?}: {excursion:?}");
        } else {
            assert!(excursion[8].max(excursion[12]) > 0.035);
        }
        eprintln!("{layout:?} {} actor {}, {:?}, wrist {:.3} m, ankle {:.3} m, worst link {:.6} m, pedal {:.6} m",scene.seed,h.id,a.action,excursion[8].max(excursion[12]),excursion[15],joint_error,pedal_error);
    }
}
#[test]
fn full_and_partial_crank_strokes_keep_each_shoe_on_its_moving_pedal() {
    use crate::scene::procedural_indoor::objects::public::cardio;
    let mut seen = [false; 2];
    for seed in 93000..93006 {
        let mut room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::CyclingStudio, 0.65, 0, 1.)
                .unwrap();
        for h in &room.humans {
            if h.pose != HumanPoseKind::Cycling {
                continue;
            }
            let body = build_human(h);
            let mut a = SupportedActivity::sample(h, 1.).unwrap();
            if !fit_pedals(&mut a, h, &body.local_joints) {
                continue;
            }
            let full = matches!(a.action, SupportedAction::Pedal { rocking_angle: 0. });
            if seen[usize::from(full)] {
                continue;
            }
            let o = &room.objects[a.support_id];
            let cardio::Equipment::Cycle(fit) = cardio::parameters(o) else {
                panic!("bike")
            };
            let (_, pedals, _) = fit.contacts(o.size);
            let clip = Clip::new(&a, h, &body.local_joints, body.local_head_rotation);
            for start_cycle in [0., 0.37, 0.72] {
                a.start_cycle = start_cycle;
                a.cadence_variation = if start_cycle == 0. { 0. } else { 0.10 };
                room.supported_activities = vec![a.clone()];
                for (side, tag) in [
                    "fitness_equipment#drive_pedal_l",
                    "fitness_equipment#drive_pedal_r",
                ]
                .into_iter()
                .enumerate()
                {
                    let drive = equipment::DrivePart::new(&room, o, tag).unwrap();
                    let foot = 15 + 4 * side;
                    for i in 0..=384 {
                        let t = i as f32 / (384. * a.cycles);
                        let f = clip.at(a.phase(t));
                        let pedal = drive.transform(t);
                        let delta = o.transform().rotation
                            * (pedal.transform_point(pedals[side]) - pedals[side]);
                        let shoe =
                            h.transform().rotation * (f.joints[foot] - body.local_joints[foot]);
                        assert!(
                            delta.distance(shoe) < 0.0008,
                            "{seed} full={full} side={side} t={t}"
                        );
                        assert_eq!(pedal.rotation, Quat::IDENTITY);
                        assert_eq!(f.joints[7 + side * 4], body.local_joints[7 + side * 4]);
                    }
                }
            }
            seen[usize::from(full)] = true;
            if seen == [true, true] {
                return;
            }
        }
    }
    panic!("missing crank fit: {seen:?}");
}

#[test]
fn stance_shoe_travels_with_the_treadmill_belt_and_a_supported_palm_stays_planted() {
    use crate::scene::procedural_indoor::objects::public::cardio;
    let (mut room, i) = participant(IndoorLayout::FitnessRoom, HumanPoseKind::TreadmillWalking);
    let h = &room.humans[i];
    let a = SupportedActivity::sample(h, 1.).unwrap();
    let o = &room.objects[a.support_id];
    let cardio::Equipment::Treadmill(fit) = cardio::parameters(o) else {
        panic!("treadmill")
    };
    let (belt, _) = fit.belt(o.size);
    room.supported_activities = vec![a.clone()];
    let drive = equipment::DrivePart::new(&room, o, "fitness_equipment#drive_belt").unwrap();
    let body = build_human(h);
    let clip = Clip::new(&a, h, &body.local_joints, body.local_head_rotation);
    let mid = clip.at(PI * 0.5);
    let ankle = [15, 19]
        .into_iter()
        .min_by(|&i, &j| {
            (mid.joints[i].y - body.local_joints[i].y)
                .total_cmp(&(mid.joints[j].y - body.local_joints[j].y))
        })
        .unwrap();
    // The splice stays on the upper run during this stance phase.
    for i in 0..=96 {
        let t = i as f32 / (192. * a.cycles);
        let p = drive.transform(t).transform_point(belt.translation);
        let seam = o.transform().rotation * (p - belt.translation);
        let step_m = (body.local_joints[15].z - body.local_joints[19].z).abs();
        let expected =
            o.transform().rotation * belt.rotation * Vec3::NEG_Z * step_m * (i as f32 / 96.);
        assert!(
            seam.distance(expected) < 1e-5,
            "belt speed changed during stance"
        );
        let shoe =
            h.transform().rotation * (clip.at(a.phase(t)).joints[ankle] - body.local_joints[ankle]);
        assert!(
            shoe.distance(seam) < 0.0008,
            "stance slip {} m",
            shoe.distance(seam)
        );
    }
    let (room, i) = participant(IndoorLayout::Conference, HumanPoseKind::SeatedListening);
    let h = &room.humans[i];
    let mut a = SupportedActivity::sample(h, 1.).unwrap();
    a.action = SupportedAction::Seated {
        hands: [SeatedHandMotion::Still, SeatedHandMotion::Arm],
    };
    let b = build_human(h);
    let clip = Clip::new(&a, h, &b.local_joints, b.local_head_rotation);
    let f = clip.at(PI * 0.5);
    for k in 5..9 {
        assert_eq!(f.joints[k], b.local_joints[k]);
    }
    assert!(f.head.angle_between(b.local_head_rotation) > 0.08);
    assert!(f.joints[12].distance(b.local_joints[12]) > 0.01);
    a.action = SupportedAction::Seated {
        hands: [SeatedHandMotion::Still, SeatedHandMotion::Wrist],
    };
    let wave = Clip::new(&a, h, &b.local_joints, b.local_head_rotation).at(PI);
    assert_eq!(&wave.joints[9..12], &b.local_joints[9..12]);
    assert!(wave.joints[12].distance(b.local_joints[12]) > 0.012);
}

#[test]
fn offset_treadmill_clock_keeps_each_stance_shoe_at_the_speed_of_the_inclined_belt() {
    use crate::scene::procedural_indoor::objects::public::cardio;
    let (mut room, i) = participant(IndoorLayout::FitnessRoom, HumanPoseKind::TreadmillWalking);
    let h = &room.humans[i];
    let mut a = SupportedActivity::sample(h, 1.).unwrap();
    a.start_cycle = 0.685;
    a.cadence_variation = 0.045;
    let o = &room.objects[a.support_id];
    let cardio::Equipment::Treadmill(fit) = cardio::parameters(o) else {
        unreachable!()
    };
    let (belt, _) = fit.belt(o.size);
    room.supported_activities = vec![a.clone()];
    let drive = equipment::DrivePart::new(&room, o, "fitness_equipment#drive_belt").unwrap();
    let body = build_human(h);
    let clip = Clip::new(&a, h, &body.local_joints, body.local_head_rotation);
    let (l, r) = (body.local_joints[15], body.local_joints[19]);
    let mut checked = [0; 2];
    for i in 1..360 {
        let times = [(i - 1) as f32 / 360., i as f32 / 360.];
        let drive_pose = times.map(|t| drive.transform(t));
        if drive_pose.iter().any(|p| p.rotation != Quat::IDENTITY) {
            continue;
        }
        let [b0, b1] = drive_pose.map(|d| d.transform_point(belt.translation));
        let seam = o.transform().rotation * (b1 - b0);
        let elapsed = a.drive_cycles(times[1]) - a.drive_cycles(times[0]);
        let expected = o.transform().rotation
            * belt.rotation
            * Vec3::NEG_Z
            * (2. * elapsed * (l.z - r.z).abs());
        assert!(seam.distance(expected) < 1e-5);
        for (side, ankle) in [15, 19].into_iter().enumerate() {
            let offset = if body.local_joints[ankle].z > l.z.min(r.z) {
                0.5
            } else {
                0.
            };
            if times
                .iter()
                .any(|&t| !(0.02..0.48).contains(&(a.drive_cycles(t) + offset).fract()))
            {
                continue;
            }
            let [s0, s1] = times.map(|t| clip.at(a.phase(t)).joints[ankle]);
            assert!((h.transform().rotation * (s1 - s0)).distance(seam) < 0.0008);
            checked[side] += 1;
        }
    }
    assert!(checked.iter().all(|n| *n >= 10), "{checked:?}");
}

#[test]
fn exercise_selection_respects_operator_models_and_static_controls() {
    let (mut s, i) = participant(IndoorLayout::CyclingStudio, HumanPoseKind::Cycling);
    select(&mut s, &[], None);
    assert!(s.supported_activities.is_empty());
    s.indoor_motion = Some(IndoorMotionReport::new(IndoorMotionConfig {
        supported_person_fraction: 0.,
        ..default()
    }));
    select(&mut s, &[], None);
    assert!(s.supported_activities.is_empty());
    s.indoor_motion = None;
    let ids = [s.humans[i].id];
    let policy = crate::human_motion::HumanMotionConfig {
        fraction: 1.,
        max_actors: 2,
        ..default()
    };
    select(&mut s, &ids, Some(&policy));
    assert_eq!(s.supported_activities.len(), 1);
    assert!(s
        .supported_activities
        .iter()
        .all(|a| !ids.contains(&a.actor_id)));
}

// The real caster, seated clothing and clearance oracle are exercised together.
// Include an overhead obstacle which only the transported person can reach.
#[test]
fn occupied_caster_carries_one_fitted_rider_and_reserves_their_headroom() {
    let (mut scene, i) = participant(IndoorLayout::Conference, HumanPoseKind::SeatedListening);
    let mut h = scene.humans.remove(i);
    h.id = 1;
    h.chair = Some(0);
    h.position = Vec3::ZERO;
    h.yaw = 0.;
    h.worktop_contact = None;
    let mut chair = scene
        .objects
        .iter()
        .find(|o| o.kind == ObjectKind::Chair)
        .unwrap()
        .clone();
    chair.id = 0;
    chair.position = Vec3::ZERO;
    chair.yaw = 0.;
    chair.variant = 0;
    chair.support = None;
    chair.neighbor = false;
    chair.seed = (0..128)
        .find(|seed| {
            chair.seed = *seed;
            objects::chairs::parameters(&chair).casters
        })
        .unwrap();
    scene.objects = vec![chair];
    scene.humans = vec![h];
    scene.envelope = None;
    scene.room_size = Vec3::new(12., 4., 12.);
    scene.cameras.clear();
    scene.indoor_motion = Some(IndoorMotionReport::new(IndoorMotionConfig {
        chair_fraction: 1.,
        supported_person_fraction: 1.,
        ..default()
    }));
    select(&mut scene, &[], None);
    let mut geom = SceneGeometry {
        architecture: default(),
        objects: vec![objects::build_manifest_object(&scene, &scene.objects[0])],
        humans: vec![body::build_for_scene(&scene, &scene.humans[0])],
    };
    motion::prepare(&mut scene, &mut geom);
    let m = &scene.indoor_motion.as_ref().unwrap().mechanisms[0];
    assert_eq!(
        m.rider_id,
        Some(1),
        "{:?}; actions {:?}",
        m.rejection,
        scene.supported_activities
    );
    assert!(m.translation_m.length() > 0.12);
    let head = geom.humans[0].local_joints[4];
    for t in [0., 0.2, 0.5, 0.85, 1.] {
        let p = m.rigid_transform_at(t).unwrap().transform_point(head);
        assert!(m
            .swept_bounds
            .iter()
            .any(|(lo, hi)| lo.cmple(p).all() && hi.cmpge(p).all()));
    }
    let palm = geom.humans[0].local_joints[12];
    geom.architecture.box_part(
        super::super::super::materials::Surface::Wood,
        "obstruction",
        palm,
        Vec3::splat(0.033),
        0.,
    );
    select(&mut scene, &[], None);
    motion::prepare(&mut scene, &mut geom);
    assert!(
        matches!(
            scene.supported_activities.first().map(|a| a.action),
            Some(SupportedAction::Seated {
                hands: [SeatedHandMotion::Arm, SeatedHandMotion::Still]
            })
        ),
        "obstructed palm: {:?}",
        scene.supported_activities
    );
    geom.architecture.box_part(
        super::super::super::materials::Surface::Wood,
        "wall",
        head,
        Vec3::splat(0.22),
        0.,
    );
    select(&mut scene, &[], None);
    motion::prepare(&mut scene, &mut geom);
    assert!(scene
        .indoor_motion
        .as_ref()
        .unwrap()
        .mechanisms
        .iter()
        .all(|m| m.rider_id.is_none() && m.rejection.is_some()));
}

#[cfg(not(target_arch = "wasm32"))]
mod capture;
mod sampling;
#[cfg(not(target_arch = "wasm32"))]
mod visibility;
