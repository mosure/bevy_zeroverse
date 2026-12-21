use super::*;
use crate::scene::procedural_indoor::{
    humans::{build_human, sample_person, HumanPoseKind, HumanSurface},
    layout::ObjectKind,
    layout::GENERATOR_VERSION,
    objects::{audit, chairs},
};

#[test]
fn an_upright_sitter_uses_their_own_thigh_reach_and_keeps_both_toes_grounded() {
    let mut shifted = 0;
    let mut raised = 0;
    let mut flat = 0;
    let mut paired = 0;
    for seed in 0..256 {
        let mut chair = audit::fixture(ObjectKind::Chair, seed);
        chair.variant = (seed % 6) as u32;
        chair.size.z = if seed % 5 <= 1 { 0.74 } else { 0.56 };
        let pan = chairs::installed_seat_height(&chair, GENERATOR_VERSION).unwrap();
        let size = chairs::upright_pan(&chair);
        let rendered = chairs::parameters(&chair);
        let depth = (rendered.seat_depth_fraction * chair.size.z).min(0.55);
        assert_eq!(size.depth, depth);
        assert_eq!(
            size.front,
            depth * 0.5
                + if rendered.formed_seat.is_some() {
                    0.
                } else {
                    0.015
                }
        );
        let mut h = sample_person(
            seed,
            1,
            Vec3::ZERO,
            0.,
            HumanPoseKind::SeatedListening,
            Some(0),
            false,
        );
        let pose = h.pose_program.as_mut().unwrap();
        pose.chair_seat_height_m = Some(pan);
        let skeleton = pose.solve(h.stature, h.build, h.shoulder_width, true);
        h.joints = skeleton.clone();
        let support = PanPosture::fit(&h, pan, size);
        assert!(support.valid());
        assert_eq!(support, PanPosture::fit(&h, pan, size));
        let pose = h.pose_program.as_mut().unwrap();
        pose.pan_posture = Some(support);
        let q = pose.solve(h.stature, h.build, h.shoulder_width, true);
        for hip in [13, 17] {
            for i in hip..hip + 3 {
                let d = |p: &[Vec3]| p[i].distance(p[i + 1]);
                assert!((d(&q) - d(&skeleton)).abs() < 1e-5);
            }
            assert!((q[hip + 3].y - skeleton[hip + 3].y).abs() < 1e-5);
            assert!(q[hip + 1].y >= skeleton[hip + 1].y - 1e-5);
        }
        assert!((q[0].z - skeleton[0].z + support.forward_m).abs() < 1e-5);
        shifted += usize::from(support.forward_m > 0.012);
        raised += usize::from(support.heel_pitch_rad > 0.17);
        flat += usize::from(support.heel_pitch_rad < 0.03);
        if support.forward_m > 0.02 && support.heel_pitch_rad > 0.19 && paired < 8 {
            h.joints = q;
            let mesh = build_human(&h);
            let sole = &mesh.parts[&HumanSurface::Sole];
            for (foot, opposite) in [(15, 19), (19, 15)] {
                let ankle = mesh.local_joints[foot];
                let floor = sole
                    .positions
                    .iter()
                    .map(|&p| Vec3::from_array(p))
                    .filter(|p| {
                        p.distance_squared(ankle) < p.distance_squared(mesh.local_joints[opposite])
                    })
                    .map(|p| p.y)
                    .fold(f32::INFINITY, f32::min);
                assert!(floor.abs() < 0.003, "seed {seed} foot {foot}, gap {floor}");
            }
            paired += 1;
        }
    }
    assert!(
        flat > 34 && raised > 28 && shifted > 12 && paired == 8,
        "{flat} flat {raised} raised {shifted} forward {paired} soles"
    );
}

#[test]
fn missing_pan_data_retains_the_flat_foot_solve_and_invalid_fits_do_not_replay() {
    use crate::scene::procedural_indoor::{
        humans::validate,
        layout::{IndoorLayout, IndoorManifest},
    };
    let mut scene =
        IndoorManifest::generate_with_humans(156, IndoorLayout::Mixed, 0.7, 0, 0.7).unwrap();
    let id = scene
        .humans
        .iter()
        .position(|h| {
            h.pose_program
                .as_ref()
                .and_then(|p| p.pan_posture)
                .is_some()
        })
        .unwrap();
    let h = &scene.humans[id];
    let program = h.pose_program.as_ref().unwrap();
    let mut record = serde_json::to_value(program).unwrap();
    record.as_object_mut().unwrap().remove("pan_posture");
    let earlier: PoseProgram = serde_json::from_value(record).unwrap();
    let legacy = earlier.solve(h.stature, h.build, h.shoulder_width, true);
    assert!(earlier.pan_posture.is_none());
    for i in [15, 19] {
        assert!((legacy[i].y - 0.105).abs() < 1e-5);
    }
    let fit = program.pan_posture.unwrap();
    for bad in [
        PanPosture {
            front_m: fit.front_m * 0.9,
            ..fit
        },
        PanPosture {
            forward_m: -0.04,
            ..fit
        },
        PanPosture {
            min_ankle_reach_m: Some([f32::NAN, 0.2]),
            ..fit
        },
        PanPosture {
            heel_pitch_rad: f32::NAN,
            ..fit
        },
    ] {
        scene.humans[id].pose_program.as_mut().unwrap().pan_posture = Some(bad);
        assert!(validate(&scene).is_err());
    }
    scene.humans[id].pose_program.as_mut().unwrap().pan_posture = Some(fit);
    validate(&scene).unwrap();
}

mod sections;

#[test]
fn lounge_occupants_can_reach_the_lip_without_stretching_their_legs() {
    let mut cleared = 0;
    let mut adjustments = std::collections::BTreeSet::new();
    for seed in 0..128 {
        let mut chair = audit::fixture(ObjectKind::Chair, seed);
        chair.variant = 8;
        chair.size = Vec3::new(0.85, 0.90, 0.77 + 0.25 * (seed % 11) as f32 / 10.);
        let height = chairs::installed_seat_height(&chair, GENERATOR_VERSION).unwrap();
        let bearing = chairs::occupied_pan(&chair, GENERATOR_VERSION).unwrap();
        let mut h = sample_person(
            seed,
            1,
            Vec3::ZERO,
            0.,
            HumanPoseKind::SeatedListening,
            Some(0),
            false,
        );
        let pose = h.pose_program.as_mut().unwrap();
        pose.chair_seat_height_m = Some(height);
        h.joints = pose.solve(h.stature, h.build, h.shoulder_width, true);
        let posture = PanPosture::fit(&h, height, bearing);
        assert!(posture.valid());
        adjustments.insert((1000. * posture.forward_m).round() as u32);
        let pose = h.pose_program.as_mut().unwrap();
        pose.pan_posture = Some(posture);
        let fitted = pose.solve(h.stature, h.build, h.shoulder_width, true);
        for hip in [13, 17] {
            let knee = hip + 1;
            assert!(-fitted[knee + 1].z > bearing.front + 0.065, "{seed} heel");
            if -fitted[knee].z > bearing.front + 0.040 {
                cleared += 1;
            }
            for k in hip..hip + 3 {
                let length = |j: &[Vec3]| j[k + 1].distance(j[k]);
                assert!((length(&fitted) - length(&h.joints)).abs() < 1e-5);
            }
            assert!((fitted[hip + 3].y - h.joints[hip + 3].y).abs() < 1e-5);
        }
    }
    assert!(
        cleared > 228 && adjustments.len() > 48,
        "cleared {cleared}/256 on {} distinct perches",
        adjustments.len()
    );
}

#[test]
fn open_stars_allow_asymmetric_heel_placement_and_still_replay() {
    let mut independent = 0;
    let mut tucked = 0;
    let mut adjusted = 0;
    for seed in 0..384 {
        let mut chair = audit::fixture(ObjectKind::Chair, seed);
        chair.variant = [0, 1, 5, 9][seed as usize % 4];
        chair.size = Vec3::new(0.63, 0.94, 0.64);
        let pan = chairs::upright_pan(&chair);
        let limits = chairs::heel_limits(&chair, GENERATOR_VERSION, 0.127, 0.087);
        let p = PanPosture {
            front_m: pan.front,
            forward_m: 0.,
            heel_pitch_rad: 0.,
            min_ankle_reach_m: Some(limits),
        };
        let q: PanPosture = serde_json::from_value(serde_json::to_value(p).unwrap()).unwrap();
        assert_eq!(p, q);
        assert!(q.valid());
        independent += usize::from((limits[0] - limits[1]).abs() > 0.045);
        for (foot, r) in limits.into_iter().enumerate() {
            let target = -0.285;
            let depth = q.ankle_z(foot, target, 1., 1.);
            assert!(depth <= target && -depth >= r);
            assert_eq!(q.ankle_z(foot, -0.52, 1., 1.), -0.52);
            tucked += usize::from(depth == target);
            adjusted += usize::from(depth < target - 0.02);
        }
    }
    assert!(
        independent > 90 && tucked > 90 && adjusted > 90,
        "{independent} independent, {tucked} tucked, {adjusted} advanced"
    );
}

#[test]
fn translating_the_chair_leaves_both_ankle_goals_planted_across_resolves() {
    let support = PanPosture {
        front_m: 0.242,
        forward_m: 0.009,
        heel_pitch_rad: 0.12,
        min_ankle_reach_m: Some([0.39, 0.31]),
    };
    for delta in [0.009, 0.025, 0.060] {
        let next = support.pulled_back(delta).unwrap();
        for foot in 0..2 {
            for reach_mm in [440, 409, 340, 318, 267] {
                let z = -(reach_mm as f32) / 1_000.;
                let start = support.ankle_z(foot, z, 1., 1.);
                let resolved = next.ankle_z(foot, z - delta, 1., 1.);
                assert!((resolved + delta - start).abs() < 1e-6);
            }
        }
        assert!((support.forward_m + delta - next.forward_m).abs() < 1e-6);
    }
    assert!(support.pulled_back(-0.04).is_none());
    assert!(support.pulled_back(0.07).is_none());
    let lounge = PanPosture {
        front_m: 0.4,
        min_ankle_reach_m: None,
        ..support
    };
    assert!(lounge.pulled_back(0.02).is_none());
}
