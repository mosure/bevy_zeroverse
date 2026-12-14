use super::*;
use crate::scene::procedural_indoor::geometry::Geometry as EyeMesh;
use crate::scene::procedural_indoor::humans::{
    appearance::FaceProgram, body, sample_person, HumanOutfit, HumanSurface,
};

/// Recover U's physical gradient from the constructed eyeball triangles.
/// The chart's iris diameter occupies 1/CHART_EXTENT of its texture width.
pub(crate) fn mesh_iris_diameter(eye: &EyeMesh) -> f32 {
    use bevy::math::{DMat3, DVec3};
    let first = Vec3::from_array(eye.positions[0]);
    let mut gram = DMat3::ZERO;
    let mut rhs = DVec3::ZERO;
    for t in eye.indices.as_chunks::<3>().0 {
        let p = t.map(|i| Vec3::from_array(eye.positions[i as usize]));
        let u = t.map(|i| eye.uvs[i as usize][0] as f64);
        if p[0].distance_squared(first) > 0.030_f32.powi(2) || (u[0] == u[1] && u[1] == u[2]) {
            continue;
        }
        for j in [1, 2] {
            let dp = (p[j] - p[0]).as_dvec3();
            gram += DMat3::from_cols(dp * dp.x, dp * dp.y, dp * dp.z);
            rhs += dp * (u[j] - u[0]);
        }
    }
    ((gram.inverse() * rhs).length() as f32 * CHART_EXTENT).recip()
}

#[test]
fn adult_iris_scale_survives_retargeting_and_archived_charts_retain_rest_units() {
    for seed in [12, 43, 61] {
        let mut human = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingReading,
            None,
            false,
        );
        let optics = human.eye_optics().unwrap();
        let mut raw = serde_json::to_value(optics).unwrap();
        raw.as_object_mut().unwrap().remove("metric_iris");
        let old: EyeOptics = serde_json::from_value(raw).unwrap();
        assert!(!old.metric_iris);
        let origins = [Vec3::X * -0.031, Vec3::X * 0.031];
        for scale in [0.84, 1., 1.15] {
            let chart = EyeCharts::new(old, fixation(seed, human.pose), [0, 1], origins, scale);
            let diameter = scale / (chart.charts[0].u.length() * CHART_EXTENT);
            assert!((diameter - 2. * scale * old.iris_radius_m).abs() < 1e-6);
        }
        for height in [1.50, 1.75, 1.95] {
            human.stature = height;
            // Re-solve the skeleton for this stature before measuring the final surface.
            let posed = super::super::standing_at(&human, Vec3::ZERO, 0., false);
            let mesh = body::build(&posed);
            let actual = mesh_iris_diameter(&mesh.parts[&HumanSurface::Eye]);
            assert!(
                (actual - 2. * optics.iris_radius_m).abs() < 0.00007,
                "{seed}/{height}: {actual}"
            );
            #[cfg(feature = "human_motion")]
            {
                let (rest, _) = body::build_rest(&posed);
                let moving = mesh_iris_diameter(&rest.parts[&HumanSurface::Eye]);
                assert!((moving - actual).abs() < 0.00007);
            }
        }
    }
}

#[test]
fn rest_chart_faces_forward_and_preserves_every_geometric_attribute() {
    let chart = EyeChart {
        origin: Vec3::new(0.031, 1.6, -0.03),
        forward: Vec3::NEG_Z,
        u: Vec3::X * 50.,
        v: Vec3::NEG_Y * 50.,
    };
    for z in [-0.012, 0.012] {
        let offsets = [
            Vec2::new(-0.002, -0.002),
            Vec2::new(0.002, -0.002),
            Vec2::splat(0.002),
            Vec2::new(-0.002, 0.002),
        ];
        let before = offsets.map(|xy| GarmentVertex {
            rest: chart.origin + xy.extend(z),
            position: (xy * 2.).extend(z + 0.2),
            normal: Vec3::X,
            uv: Vec2::splat(0.1),
            skin_field: 0.75,
            binding: None,
        });
        let mut after = before;
        chart.map_face(&mut after);
        for (i, vertex) in after.iter().enumerate() {
            assert_eq!(vertex.position, before[i].position);
            assert_eq!(vertex.rest, before[i].rest);
            assert_eq!(vertex.normal, before[i].normal);
            if z > 0. {
                assert_eq!(vertex.uv, Vec2::ZERO);
            } else {
                let expected = Vec2::splat(0.5) + offsets[i] * Vec2::new(50., -50.);
                assert!(vertex.uv.distance(expected) < 0.00001);
            }
        }
    }
}

#[test]
fn both_eyes_converge_in_metric_head_space_across_poses_and_body_scales() {
    let mut left = 0;
    let mut right = 0;
    for seed in 0..256 {
        let optics = EyeOptics::sample(seed);
        for pose in [
            HumanPoseKind::SeatedWorking,
            HumanPoseKind::StandingReading,
            HumanPoseKind::StandingRelaxed,
        ] {
            let offset = fixation(seed, pose);
            let near = pose != HumanPoseKind::StandingRelaxed;
            assert!(if near {
                (0.39..0.95).contains(&offset.length())
            } else {
                (1.09..5.51).contains(&offset.length())
            });
            assert!(offset.z < 0. && offset.y.abs() < 0.25 * offset.length());
            if !near {
                left += usize::from(offset.x < -0.03);
                right += usize::from(offset.x > 0.03);
            }
            for scale in [0.84, 1.0, 1.15] {
                let origins = [
                    Vec3::new(-0.030, 1.61, -0.04),
                    Vec3::new(0.031, 1.61, -0.04),
                ];
                let charts = EyeCharts::new(optics, offset, [17, 19], origins, scale);
                assert!(charts.for_bone(18).is_none());
                let target = (origins[0] + origins[1]) * 0.5 + offset / scale;
                for chart in &charts.charts {
                    let ray = target - chart.origin;
                    assert!((ray - chart.forward * ray.dot(chart.forward)).length() < 2e-6);
                    assert!(chart.forward.dot(chart.u).abs() < 3e-5);
                }
                assert!(charts.charts[0].forward.x > charts.charts[1].forward.x);
            }
        }
    }
    assert!(left > 70 && right > 70);
}

#[test]
fn saved_faces_without_optics_keep_the_partitioned_mesh_and_current_eyes_keep_anny_topology() {
    fn area(g: &super::super::Geometry) -> f64 {
        g.indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| Vec3::from_array(g.positions[i as usize]).as_dvec3());
                (b - a).cross(c - a).length() * 0.5
            })
            .sum()
    }
    for seed in [28, 36, 51] {
        let mut h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingReading,
            None,
            false,
        );
        h.outfit = HumanOutfit::Tee;
        let current = body::build(&h);
        let eye = &current.parts[&HumanSurface::Eye];
        assert!(!current.parts.contains_key(&HumanSurface::Iris));
        assert!(!current.parts.contains_key(&HumanSurface::Detail));
        assert!(eye
            .uvs
            .iter()
            .any(|p| (Vec2::from_array(*p) - 0.5).length() < 0.20));
        assert!(eye.uvs.contains(&[0., 0.]));
        #[cfg(feature = "human_motion")]
        {
            let (rest, _) = body::build_rest(&h);
            // Splitting a shading normal can append duplicate vertices after
            // the original face corners. The pigment field follows those corners.
            let rest_eye = &rest.parts[&HumanSurface::Eye];
            let count = eye.indices.len();
            assert_eq!(count, rest_eye.indices.len());
            assert_eq!(&eye.uvs[..count], &rest_eye.uvs[..count]);
        }

        let face = &mut h.appearance.as_mut().unwrap().face;
        let mut old = serde_json::to_value(&*face).unwrap();
        old.as_object_mut().unwrap().remove("optics");
        *face = serde_json::from_value::<FaceProgram>(old).unwrap();
        assert!(face.optics.is_none());
        let archived = body::build(&h);
        let old_parts = [HumanSurface::Eye, HumanSurface::Iris, HumanSurface::Detail]
            .map(|s| &archived.parts[&s]);
        let old_area: f64 = old_parts.iter().map(|g| area(g)).sum();
        let old_triangles: usize = old_parts.iter().map(|g| g.indices.len() / 3).sum();
        assert!((area(eye) / old_area - 1.).abs() < 0.001);
        assert!(eye.indices.len() / 3 < old_triangles);
        assert_eq!(current.bounds(), archived.bounds());
        assert_eq!(current.local_joints, archived.local_joints);
    }
}

#[test]
fn hand_gaze_follows_the_posed_task_and_keeps_binocular_convergence() {
    let mut human = sample_person(
        54,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingReading,
        None,
        false,
    );
    let offset = Vec3::new(0., 0.046, -0.077);
    let focus = HandFixation {
        right_hand_weight: 0.65,
        engagement: 0.95,
    };
    human.pose_program.as_mut().unwrap().hand_fixation = Some(focus);
    let rot = super::super::rig::head_rotation(&human.joints, &human);
    let midpoint = human.joints[4] - Vec3::Y * 0.055 + rot * offset;
    let eyes = [Vec3::NEG_X * 0.032, Vec3::X * 0.032];
    for side in [-1., 1.] {
        let aimed = Vec3::new(0.27 * side, -0.45, -0.53);
        human.joints[8] = midpoint + rot * (aimed - Vec3::X * 0.065);
        human.joints[12] = midpoint + rot * (aimed + Vec3::X * 0.035);
        let (target, lid) = posed_fixation(&human, offset, 1.);
        assert!(side * target.x > 0.17 && target.y < -0.26);
        assert!((0.08..=0.105).contains(&lid));
        let usual = fixation(human.seed, human.pose);
        assert!(aimed.angle_between(target) < aimed.angle_between(usual));
        let charts = EyeCharts::new(human.eye_optics().unwrap(), target, [7, 8], eyes, 1.);
        for (i, chart) in charts.charts.iter().enumerate() {
            assert!(chart.forward.cross((target - eyes[i]).normalize()).length() < 1e-6);
        }
        human.position += Vec3::splat(2.);
        human.yaw += 1.4;
        assert_eq!(posed_fixation(&human, offset, 1.), (target, lid));
    }
    human.joints[8] = midpoint + rot * Vec3::Z;
    human.joints[12] = human.joints[8];
    assert_eq!(
        posed_fixation(&human, offset, 1.),
        (fixation(human.seed, human.pose), 0.)
    );
}

#[test]
fn hand_fixation_sampling_varies_with_the_activity_and_allows_looking_away() {
    for (pose, expected) in [
        (HumanPoseKind::StandingReading, 0.84),
        (HumanPoseKind::StandingPreparing, 0.77),
        (HumanPoseKind::SeatedWorking, 0.44),
        (HumanPoseKind::StandingWalking, 0.0),
        (HumanPoseKind::SeatedTalking, 0.0),
    ] {
        let active: Vec<_> = (0..2048)
            .filter_map(|s| HandFixation::sample(s, pose))
            .collect();
        assert!((active.len() as f64 / 2048. - expected).abs() < 0.035);
        assert!(active.iter().all(|p| p.valid()));
        if expected > 0. {
            assert!(
                active.iter().any(|p| p.right_hand_weight < 0.28)
                    && active.iter().any(|p| p.right_hand_weight > 0.72)
            );
        } else {
            assert!(active.is_empty());
        }
        println!("hand fixation {pose:?} {}/2048", active.len());
    }
}

#[test]
fn near_tasks_share_the_turn_and_keep_the_hand_target_in_view() {
    use super::super::rig::head_rotation;
    for activity in [
        HumanPoseKind::StandingReading,
        HumanPoseKind::StandingPreparing,
        HumanPoseKind::SeatedWorking,
        HumanPoseKind::SeatedTalking,
    ] {
        let mut count = 0;
        let mut errors = [0.; 2];
        for seed in 0..256 {
            let original = sample_person(
                seed,
                0,
                Vec3::ZERO,
                0.,
                activity,
                activity.seated().then_some(0),
                false,
            );
            let mut legacy = original.clone();
            legacy.appearance.as_mut().unwrap().face.portrait = None;
            let mut settled = original.clone();
            attend_to_hands(&mut settled);
            assert_eq!(settled.joints, original.joints);
            let Some(fixation) = original.pose_program.as_ref().unwrap().hand_fixation else {
                assert_eq!(original, settled);
                continue;
            };
            if original == settled {
                continue;
            }
            let task = original.joints[8].lerp(original.joints[12], fixation.right_hand_weight);
            for (i, person) in [&legacy, &settled].into_iter().enumerate() {
                let frame = head_rotation(&person.joints, person);
                let eye = Vec3::new(0., 0.046, -0.077);
                let scale = person.stature / 1.75;
                let ray = frame * posed_fixation(person, eye, scale).0;
                let centre = person.joints[4] + (frame * eye - Vec3::Y * 0.055) * scale;
                errors[i] += ray.angle_between(task - centre).to_degrees();
            }
            let before = legacy.clone();
            attend_to_hands(&mut legacy);
            assert_eq!(legacy, before);
            count += 1;
        }
        if activity == HumanPoseKind::SeatedTalking {
            assert_eq!(count, 0);
        } else {
            assert!(count > 64);
            let means = errors.map(|e| e / count as f32);
            println!("{activity:?} hand fixation over {count} people, mean angular error {means:.2?} deg");
            assert!(means[1] < means[0], "{activity:?} {means:.2?}");
        }
    }
}

#[test]
fn a_close_partner_and_a_distant_display_keep_their_own_gaze_behavior() {
    // The old near-work heuristic split targets at 1.1 m. A partner can be
    // closer than that, and a large external display can be farther away.
    for (activity, distance, work) in [
        (HumanPoseKind::SeatedListening, 0.82, false),
        (HumanPoseKind::SeatedTalking, 0.92, false),
        (HumanPoseKind::SeatedWorking, 1.35, true),
    ] {
        let mut h = sample_person(17, 0, Vec3::ZERO, 0., activity, Some(0), false);
        let pose = h.pose_program.as_mut().unwrap();
        pose.hand_fixation = None;
        pose.seated_focus_m = Some(distance);
        let encoded = serde_json::to_string(pose).unwrap();
        h.pose_program = Some(serde_json::from_str(&encoded).unwrap());
        let rig = body::build_expressive(&h).facial_rig.unwrap();
        let (_, target) = rig.optics.unwrap();
        assert_eq!(rig.work_focus.is_some(), work);
        assert!((target.length() - distance).abs() < 1e-5);
        assert!(
            target
                .normalize()
                .distance(fixation(h.seed, activity).normalize())
                < 1e-5
        );
    }
}
