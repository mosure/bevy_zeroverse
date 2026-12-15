use super::*;
use crate::scene::procedural_indoor::{
    envelope::ray_triangle,
    motion::{self as playback, IndoorMotionConfig, IndoorMotionReport, MotionKind},
    preparation::SceneGeometry,
};

fn policy(probability: f32) -> IndoorMotionConfig {
    IndoorMotionConfig {
        door_fraction: probability,
        operation_return_fraction: 1.,
        max_mechanisms: 1,
        ..default()
    }
}

fn resting_meshes(assembly: Assembly) -> Assembly {
    let mut rest = Assembly::default();
    for ((surface, label), mesh) in assembly.parts {
        let key = playback::tag(&label).map_or_else(
            || label.clone(),
            |i| label.replace(&format!("#joint{i}"), ""),
        );
        rest.part(surface, &key).append(mesh);
    }
    rest
}

fn assert_same_mesh(a: &Assembly, b: &Assembly) {
    assert!(a.parts.keys().eq(b.parts.keys()));
    for (key, first) in &a.parts {
        let other = &b.parts[key];
        assert!(
            first.positions == other.positions && first.indices == other.indices,
            "{key:?}"
        );
        assert!(
            first.normals == other.normals && first.uvs == other.uvs,
            "{key:?}"
        );
    }
}

#[test]
fn elevator_motion_sampling_preserves_rest_finishes_tracks_and_the_hall_indicator() {
    let (mut eligible, mut selected_half, mut opening, mut closing) = (0, 0, 0, 0);
    let mut banks = [0; 4]; // center 2/4, side 2/3
    for seed in 0..96 {
        let mut car = audit::fixture(ObjectKind::Elevator, seed);
        if seed % 2 == 0 {
            car.variant = Levels::sample(seed + 77).core_variant();
            car.size.y = 3.2;
        }
        let installed = parameters(&car);
        let (hall, _) = installation(&car);
        let old = build_object_at_version(&car, Some(&policy(1.)), DOOR_MOTION_VERSION - 1);
        let off = build_object_at_version(&car, None, DOOR_MOTION_VERSION);
        let zero = build_object_at_version(&car, Some(&policy(0.)), DOOR_MOTION_VERSION);
        let half = build_object_at_version(&car, Some(&policy(0.5)), DOOR_MOTION_VERSION);
        let full = build_object_at_version(&car, Some(&policy(1.)), DOOR_MOTION_VERSION);
        assert!(old.joints.is_empty() && zero.joints.is_empty() && off.joints.is_empty());
        assert_same_mesh(&off, &old);
        assert_same_mesh(&off, &zero);
        let at_landing = hall.displayed_floor == hall.levels.floor && hall.registered.is_none();
        assert_eq!(!full.joints.is_empty(), at_landing);
        if at_landing {
            eligible += 1;
            let car_width = car_size(&car).x;
            let rest = leaf_bounds(&installed);
            assert_eq!(full.joints.len(), rest.len());
            let mut zero_gap = installed.clone();
            zero_gap.opening = 0.;
            let mut open_gap = installed.clone();
            open_gap.opening = 1.;
            let closed = leaf_bounds(&zero_gap);
            let open = leaf_bounds(&open_gap);
            let to_x = |i: usize| rest[i].0[0] + full.joints[i].translation.x / car_width;
            let opens = (to_x(0) - open[0].0[0]).abs() < 1e-5;
            if opens {
                opening += 1
            } else {
                closing += 1
            }
            banks[if installed.centered {
                installed.leaves_per_side - 1
            } else {
                installed.leaves_per_side
            }] += 1;
            for (i, j) in full.joints.iter().enumerate() {
                let end = if opens { open[i] } else { closed[i] };
                assert!((to_x(i) - end.0[0]).abs() < 1e-5);
                assert_eq!(j.translation.yz(), Vec2::ZERO);
                assert!(j.coupled && j.kind == MotionKind::Door && j.angle == 0.);
                assert_eq!(j.parts.len(), 2);
                assert!(j
                    .parts
                    .iter()
                    .all(|(_, key)| part_label(key) == "door" && playback::tag(key) == Some(i)));
                let skin = j
                    .parts
                    .iter()
                    .find(|(surface, _)| *surface == installed.doors)
                    .unwrap();
                let (lo, hi) = full.parts[skin]
                    .positions
                    .iter()
                    .map(|p| Vec3::from_array(*p))
                    .fold(
                        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                        |(lo, hi), p| (lo.min(p), hi.max(p)),
                    );
                let center = Vec3::from_array(rest[i].0) * car_size(&car);
                let half = Vec3::from_array(rest[i].1) * car_size(&car) * 0.5;
                assert!(lo.abs_diff_eq(center - half, 1e-6) && hi.abs_diff_eq(center + half, 1e-6));
            }
        }
        if !half.joints.is_empty() {
            selected_half += 1;
            assert!(half
                .joints
                .iter()
                .map(|j| j.translation)
                .eq(full.joints.iter().map(|j| j.translation)));
        }
        // Rejoining moving parts restores every rest vertex, triangle, material key and UV.
        assert_same_mesh(&off, &resting_meshes(full));
    }
    eprintln!("96 installed elevators: {eligible} eligible, {selected_half} at 50%, {opening} opening, {closing} closing, banks {banks:?}");
    assert!(
        (50..96).contains(&eligible) && (eligible / 4..3 * eligible / 4).contains(&selected_half)
    );
    assert!(opening > 12 && closing > 12 && banks.into_iter().all(|n| n >= 3));
}

#[test]
fn elevator_motion_opens_the_aperture_and_respects_one_track_obstructions() {
    // A rotated four-panel core with a closed bank and the car at this landing.
    let car = (0..256)
        .map(|seed| {
            let mut o = audit::fixture(ObjectKind::Elevator, seed);
            o.variant = Levels::sample(42).core_variant();
            o.position = Vec3::new(1.3, 0., -0.8);
            o.yaw = 0.73;
            o
        })
        .find(|o| {
            let p = parameters(o);
            let (s, _) = installation(o);
            p.centered
                && p.leaves_per_side == 2
                && p.opening == 0.
                && s.displayed_floor == s.levels.floor
                && s.registered.is_none()
        })
        .expect("an idle closed four-panel core");
    let mut scene =
        IndoorManifest::generate_with_humans(95500, IndoorLayout::ElevatorLanding, 0.5, 0, 0.)
            .unwrap();
    scene.objects = vec![car.clone()];
    scene.indoor_motion = Some(IndoorMotionReport::new(policy(1.)));
    let mut geometry = SceneGeometry {
        architecture: Assembly::default(),
        objects: vec![build_object_at_version(
            &car,
            Some(&policy(1.)),
            DOOR_MOTION_VERSION,
        )],
        humans: vec![],
    };
    playback::prepare(&mut scene, &mut geometry);
    let record = &scene.indoor_motion.as_ref().unwrap().mechanisms[0];
    assert_eq!(
        (
            record.object_id,
            record.linked_slides.len(),
            &record.rejection,
            &record.adaptation
        ),
        (Some(0), 3, &None, &None)
    );
    assert_eq!(record.semantic_labels, ["door"]);
    let cycle = record.operation_cycle.unwrap();
    let tf = car.transform();
    let size = car_size(&car);
    let p = parameters(&car);
    let doors = &geometry.objects[0];
    for t in [
        1.,
        cycle.leaves_stop_at,
        cycle.reaches_stop_at,
        cycle.starts_at,
        0.5,
        0.,
    ] {
        for (id, joint) in doors.joints.iter().enumerate() {
            let scene_delta = record.rigid_transform_for_joint_at(id, t).unwrap();
            let local_delta = joint.transform(joint.amount(t));
            for key in &joint.parts {
                for v in &doors.parts[key].positions {
                    let v = Vec3::from_array(*v);
                    assert!(
                        tf.transform_point(local_delta.transform_point(v))
                            .distance(scene_delta.transform_point(tf.transform_point(v)))
                            < 2e-6
                    );
                }
            }
        }
    }
    let first_hit = |t: f32, origin: Vec3, ray: Vec3| {
        let mut front = (f32::INFINITY, "");
        for ((_, label), mesh) in &doors.parts {
            let delta = playback::tag(label).map_or(Transform::IDENTITY, |id| {
                let j = &doors.joints[id];
                j.transform(j.amount(t))
            });
            for ix in mesh.indices.as_chunks::<3>().0 {
                let points =
                    ix.map(|i| delta.transform_point(Vec3::from(mesh.positions[i as usize])));
                if let Some(d) = ray_triangle(origin, ray, points) {
                    if d < front.0 {
                        front = (d, part_label(label));
                    }
                }
            }
        }
        front
    };
    for angle in [-0.07, 0.09] {
        let eye = Vec3::new(p.portal_right * 0.29, 0.62, 0.80) * size;
        let ray = Vec3::new(angle, 0., -1.).normalize();
        let closed = first_hit(0., eye, ray);
        let open = first_hit(cycle.reaches_stop_at, eye, ray);
        assert_eq!((closed.1, open.1), ("door", "elevator"));
        assert!(open.0 - closed.0 > 0.65 * size.z);
        assert_eq!(first_hit(cycle.leaves_stop_at, eye, ray), open);
        assert_eq!(first_hit(1., eye, ray), closed);
    }
    let (pos, bounds) = leaf_bounds(&p)[0];
    let travel = doors.joints[0].translation.x;
    let edge = (pos[0] + travel.signum() * bounds[0] * 0.5) * size.x;
    let obstruction = |gap: f32| {
        Vec3::new(
            edge + travel.signum() * (gap + 0.01),
            size.y * 0.60,
            pos[2] * size.z,
        )
    };
    for (gap, shortened) in [(travel.abs() * 0.39, true), (0.001, false)] {
        geometry.objects[0].box_part(
            Surface::Wood,
            "obstacle",
            obstruction(gap),
            Vec3::splat(0.02),
            0.,
        );
        playback::prepare(&mut scene, &mut geometry);
        let m = &scene.indoor_motion.as_ref().unwrap().mechanisms[0];
        assert!(geometry.objects[0]
            .joints
            .iter()
            .all(|j| j.accepted == shortened));
        if shortened {
            assert_eq!(m.adaptation.as_deref(), Some("shortened"));
            let scale = m.translation_m.length() / m.requested_translation_m.length();
            assert!(scale < 0.39 && scale > 0.);
            assert!(m.linked_slides.iter().all(|s| (s.translation_m.length()
                / s.requested_translation_m.length()
                - scale)
                .abs()
                < 1e-5));
        } else {
            assert_eq!(m.rejection.as_deref(), Some("static_geometry"));
            assert!(m.swept_bounds.is_empty() && m.rigid_transform_for_joint_at(1, 0.5).is_none());
        }
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn elevator_motion_in_furnished_landings_uses_one_report_per_car() {
    let mut accepted = 0;
    let mut parked = 0;
    for seed in 95500..95508 {
        let mut scene = IndoorManifest::generate_with_humans(
            seed,
            IndoorLayout::ElevatorLanding,
            0.65,
            3,
            0.35,
        )
        .unwrap();
        scene.indoor_motion = Some(IndoorMotionReport::new(IndoorMotionConfig {
            max_mechanisms: 64,
            ..policy(1.)
        }));
        let (mut geometry, _) = bevy::tasks::block_on(SceneGeometry::build(&scene));
        playback::prepare(&mut scene, &mut geometry);
        let mechanisms = &scene.indoor_motion.as_ref().unwrap().mechanisms;
        for car in scene
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::Elevator)
        {
            let (hall, _) = installation(car);
            let mut reports = mechanisms
                .iter()
                .filter(|m| m.object_id == Some(car.id) && m.kind == MotionKind::Door);
            if hall.registered.is_some() || hall.displayed_floor != hall.levels.floor {
                assert!(reports.next().is_none());
                parked += 1;
                continue;
            }
            let m = reports.next().unwrap();
            assert!(reports.next().is_none());
            let p = parameters(car);
            assert_eq!(m.linked_slides.len() + 1, leaf_bounds(&p).len());
            if m.rejection.is_none() {
                accepted += 1;
                assert!(!m.swept_bounds.is_empty() && m.operation_cycle.is_some());
            }
            eprintln!("landing {seed} car {}: {} leaves, initial opening {:.2}, requested {:.3} m, accepted {:.3} m, {:?}", car.id, m.linked_slides.len()+1, p.opening, m.requested_translation_m.length(), m.rigid_transform_at(m.operation_cycle.map_or(1., |c| c.reaches_stop_at)).map_or(0., |t| t.translation.length()), m.rejection);
        }
    }
    assert!(
        accepted >= 4 && parked >= 1,
        "{accepted} admitted, {parked} parked by station"
    );
}
