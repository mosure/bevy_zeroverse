use super::*;
use crate::scene::procedural_indoor::{
    cameras::CameraSettings, layout::IndoorLayout, validation::validate_layout,
};

#[test]
fn alternate_reference_never_changes_the_requested_role_or_graph() {
    let mut scene =
        IndoorManifest::generate_with_humans(4, IndoorLayout::Mixed, 0.65, 0, 0.25).unwrap();
    scene.camera_diagnostics.person_framing_camera = Some(2);
    assert_eq!(peer_slot(&scene), Some(2));
    let version = scene.generator_version;
    scene.generator_version = 553;
    assert_eq!(peer_slot(&scene), None);
    scene.generator_version = version;
    for role in [None, Some(0)] {
        scene.camera_diagnostics.person_framing_camera = role;
        assert_eq!(peer_slot(&scene), None);
    }
    scene.camera_diagnostics.person_framing_camera = Some(2);
    let mut connected = CameraSettings::default();
    connected.multiview.as_mut().unwrap().graph = OverlapGraph::Connected;
    for custom in [
        connected,
        CameraSettings {
            overlap_mixture: Some(default()),
            ..default()
        },
        CameraSettings {
            handheld: Some(default()),
            ..default()
        },
        CameraSettings {
            primary_room: false,
            ..default()
        },
        CameraSettings::parse(r#"{"ceiling_mount":{"probability":1}}"#).unwrap(),
    ] {
        scene.camera_settings = custom;
        assert_eq!(peer_slot(&scene), None);
    }
}

#[test]
fn occupied_aisles_preserve_people_and_the_complete_moving_rig() {
    // A mezzanine stair splits the primary room. The only eligible person
    // is on the narrow side, away from most independently clear starts.
    for (seed, density, count, role) in [(847, 0.25, 8, 6), (7_320_268, 0.45, 4, 1)] {
        let mut scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, density)
                .unwrap();
        let before = scene.humans.clone();
        let settings = CameraSettings::default();
        let policy = settings.multiview.as_ref().unwrap();
        scene.resample_cameras(count, settings.clone(), 1.).unwrap();
        validate_layout(&scene).unwrap();
        assert_eq!(scene.humans, before);
        assert_eq!(scene.camera_settings, settings);
        assert_eq!(scene.cameras.len(), count);
        assert_eq!(scene.camera_diagnostics.person_framing_camera, Some(role));
        assert!(scene.accepts_camera_geometry());
        assert!(scene
            .camera_overlap()
            .iter()
            .all(|edge| policy.accepts(&edge.samples)));
        let coverage = Coverage::new(&scene);
        for (index, c) in scene.cameras.iter().enumerate() {
            assert!(scene.camera_curve_clear(c));
            // These default samplers have continuous FOV and target variation.
            // Recovery must not simply copy the one usable camera down an aisle.
            assert!(scene.cameras[..index]
                .iter()
                .all(|other| c.fov_degrees != other.fov_degrees || c.target != other.target));
            assert!(settings.accepts_motion(seed, index, c));
            assert!(coverage.suitable(c, index == role));
        }
        // Both furnished rooms now admit a second sightline naturally.
        assert_eq!(scene.camera_diagnostics.shared_subject_candidates, 0);
        if seed == 7_320_268 {
            let (target, _) = coverage
                .person_in_view(&coverage.frustum_at(&scene.cameras[role], 0.))
                .unwrap();
            let shared = scene
                .cameras
                .iter()
                .filter(|c| {
                    CHECK_TIMES
                        .iter()
                        .all(|&t| coverage.sees_body_patch(&coverage.frustum_at(c, t), target))
                })
                .count();
            assert!(shared >= 2);
        }
        let replay = (scene.cameras.clone(), scene.camera_diagnostics.clone());
        scene.resample_cameras(count, settings, 1.).unwrap();
        assert_eq!((scene.cameras, scene.camera_diagnostics), replay);
    }
}

// Preserve the original obstructed aisle, where one view has to move.
#[test]
fn obstructed_aisle_preserves_the_initial_budget_when_sharing_the_subject() {
    let mut scene = IndoorManifest::furnished_557(7_320_268, IndoorLayout::Mixed, 0.65, 0.45);
    scene
        .resample_cameras(4, CameraSettings::default(), 1.)
        .unwrap();
    crate::scene::procedural_indoor::validation::validate_layout_for_generator(&scene, 557)
        .unwrap();
    assert_eq!(scene.camera_diagnostics.person_framing_camera, Some(1));
    assert_shared_aisle(&scene, &Coverage::new(&scene), 1);
}

fn assert_shared_aisle(scene: &IndoorManifest, coverage: &Coverage, role: usize) {
    let mut prior = scene.clone();
    prior.generator_version = 554;
    prior
        .resample_cameras(scene.cameras.len(), scene.camera_settings.clone(), 1.)
        .unwrap();
    let cameras = &scene.cameras;
    let (target, _) = coverage
        .person_in_view(&coverage.frustum_at(&cameras[role], 0.))
        .unwrap();
    let sees = |camera: &IndoorCamera| {
        CHECK_TIMES
            .iter()
            .all(|&t| coverage.sees_body_patch(&coverage.frustum_at(camera, t), target))
    };
    assert_eq!(prior.cameras.iter().filter(|c| sees(c)).count(), 1);
    assert!(sees(&cameras[role]));
    assert_eq!(cameras.iter().filter(|c| sees(c)).count(), 2);
    let stats = &scene.camera_diagnostics;
    assert!((1..=4).contains(&stats.shared_subject_candidates));
    assert_eq!(stats.shared_subject_updates, 1);
    assert_eq!(
        stats.reference_proposals,
        prior.camera_diagnostics.reference_proposals
    );
    assert_eq!(
        stats.peer_proposals,
        prior.camera_diagnostics.peer_proposals
    );
    let mut changed = 0;
    for (i, (old, new)) in prior.cameras.iter().zip(cameras).enumerate() {
        if old == new {
            continue;
        }
        changed += 1;
        assert_ne!(i, 0);
        assert_ne!(i, role);
        let eye = cameras[0].start;
        assert!((eye.distance(old.start) - eye.distance(new.start)).abs() < 1e-5);
        assert_eq!(old.start.y, new.start.y);
        assert_eq!(old.target, new.target);
        assert_eq!(old.fov_degrees, new.fov_degrees);
        assert_eq!(old.fisheye, new.fisheye);
        let delta = new.start - old.start;
        for t in CHECK_TIMES {
            let shift = new.transform_at(t).translation - old.transform_at(t).translation;
            assert!(shift.distance(delta) < 1e-4);
        }
    }
    assert_eq!(changed, 1);
}
