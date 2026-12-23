use super::*;
use crate::scene::procedural_indoor::{
    cameras::{diagnostics::CameraSamplingDiagnostics, CameraSettings},
    layout::{stream, IndoorLayout},
};

impl IndoorManifest {
    /// Exercise the last search independently of whether ordinary placement succeeded.
    pub(in crate::scene::procedural_indoor) fn force_group_recovery(&mut self) {
        let count = self.cameras.len();
        self.cameras.clear();
        self.camera_diagnostics = CameraSamplingDiagnostics {
            person_framing_camera: self.camera_diagnostics.person_framing_camera,
            ..default()
        };
        assert!(self.recover_moving_group(count), "seed {}", self.seed);
    }
}

#[test]
fn empty_person_roles_fixed_and_handheld_views_are_never_substituted() {
    let mut scene =
        IndoorManifest::generate_with_humans(762, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    assert!(scene.humans.is_empty());
    let mut rng = stream(scene.seed, 3);
    let settings = CameraSettings {
        motion_fraction: 1.,
        path_length_min: 2.,
        path_length_max: 2.,
        ..default()
    };
    for (person, fixed, handheld) in [
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        scene.camera_settings = settings.clone();
        scene.camera_diagnostics.person_framing_camera = person.then_some(0);
        if fixed {
            scene.camera_settings.motion_fraction = 0.;
        }
        if handheld {
            scene.camera_settings.handheld = Some(default());
        }
        let coverage = Coverage::new(&scene);
        assert!(scene.recover_single_path(&mut rng, &coverage).is_none());
        assert_eq!(scene.camera_diagnostics.recovery_path_proposals, 0);
    }
}

#[test]
fn impossible_travel_preserves_the_rejection_and_never_shortens_a_path() {
    let mut scene = IndoorManifest::generate(762, IndoorLayout::Mixed, 0.65, 0).unwrap();
    let settings = CameraSettings {
        multiview: None,
        motion_fraction: 1.,
        path_length_min: 100.,
        path_length_max: 100.,
        ..default()
    };
    for count in [1, 2] {
        // The public transactional API rolls diagnostics back on
        // rejection. Inspect the failed attempt before that rollback.
        scene.camera_settings = settings.clone();
        let error = scene.sample_camera_placement(count).unwrap_err();
        assert!(error.contains("unable to place camera"), "{error}");
        assert_eq!(scene.camera_diagnostics.reference_proposals, 2048);
        assert_eq!(scene.camera_diagnostics.recovery_path_proposals, 0);
        assert!(scene.cameras.is_empty());
    }
}

#[test]
fn group_recovery_never_overwrites_rigs_with_incompatible_policies() {
    let mut room = IndoorManifest::generate(762, IndoorLayout::Mixed, 0.65, 1).unwrap();
    let original = room.cameras.clone();
    for case in 0..8 {
        let mut policy = CameraSettings {
            motion_fraction: 1.,
            path_length_min: 2.,
            path_length_max: 2.,
            ..default()
        };
        match case {
            0 => policy.multiview = None,
            1 => policy.multiview.as_mut().unwrap().trajectory_variation = 0.,
            2 => policy.multiview.as_mut().unwrap().target_variation = 0.,
            3 => policy.motion_fraction = 0.,
            4 => policy.handheld = Some(default()),
            5 => policy.overlap_mixture = Some(default()),
            6 => {
                policy
                    .ceiling_mount
                    .get_or_insert_with(Default::default)
                    .probability = 1.
            }
            _ => {
                policy.path_length_min = 100.;
                policy.path_length_max = 100.;
            }
        }
        room.camera_settings = policy;
        let before = room.camera_diagnostics.clone();
        assert!(!room.recover_moving_group(3));
        assert_eq!(room.camera_diagnostics, before);
        assert_eq!(room.cameras, original);
    }
}
