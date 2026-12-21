//! Exercise the same fitted, moving rooms and logical camera slots as Studio.
use super::*;
use crate::scene::procedural_indoor::{
    cameras::coverage::Coverage, preparation::geometry::FittedRoom,
};

// These specific openings and sightlines are part of the regression cases.
// Construct the recorded room *before* motion fitting. A new furnishing
// sampler can put these occupants in another room or clear the aisle.
const FIXTURE_VERSION: u32 = 516;

fn validate_fixture(scene: &IndoorManifest) -> Result<(), CaptureError> {
    validation::validate_layout_for_generator(scene, FIXTURE_VERSION)
        .map_err(|error| failure(scene.seed, "validation", error))
}

fn request(seed: u64, config: &BevyZeroverseConfig) -> Request {
    let settings = ZeroverseSceneSettings {
        num_cameras: config.num_cameras,
        rotation_augmentation: config.rotation_augmentation,
        ..default()
    };
    Request::new(seed, config, &settings, default())
}

fn fitted(
    seed: u64,
    config: &BevyZeroverseConfig,
) -> (IndoorManifest, IndoorManifest, rig::RigRequest) {
    let request = request(seed, config);
    let inputs = Inputs::parse(&request).unwrap();
    let started = bevy::platform::time::Instant::now();
    let furnished = IndoorManifest::furnished_fixture(
        FIXTURE_VERSION,
        seed,
        request.layout,
        f32::from_bits(request.density),
        f32::from_bits(request.humans),
    )
    .unwrap();
    fit_and_solve(plan_furnished(&request, inputs, furnished, started, validate_fixture).unwrap())
}

fn fit_and_solve(plan: Plan) -> (IndoorManifest, IndoorManifest, rig::RigRequest) {
    let Plan {
        mut scene,
        moving_humans,
        late_rig,
        ..
    } = plan;
    let seed = scene.seed;
    bevy::tasks::block_on(FittedRoom::build(&mut scene, &moving_humans)).unwrap();
    let rig = late_rig.unwrap();
    let mut room = scene.clone();
    rig.solve(&mut room)
        .unwrap_or_else(|error| panic!("seed {seed} {error}"));
    (room, scene, rig)
}

#[test]
fn kiosk_recovers_clear_two_metre_paths_after_the_independent_budget() {
    let config = BevyZeroverseConfig {
        width: 384.,
        height: 216.,
        ..BevyZeroverseConfig::kiosk_preset()
    };
    let arcs = [
        10509, 20194, 21750, 22626, 23753, 39043, 50241, 99140, 99268,
    ];
    for seed in [762, 1067, 1381, 1766, 1895, 2576, 3034, 3774, 7209, 7282]
        .into_iter()
        .chain(arcs)
    {
        let (room, mut scene, rig) = fitted(seed, &config);
        let camera = &room.cameras[0];
        let diagnostics = &room.camera_diagnostics;
        assert_eq!(diagnostics.reference_proposals, 2048);
        assert!((1..=1024).contains(&diagnostics.recovery_path_proposals));
        let person = matches!(seed, 1381 | 1766 | 3774 | 7209 | 7282) || arcs.contains(&seed);
        if arcs.contains(&seed) {
            assert!(camera.start.distance(camera.end) < 2., "seed {seed}");
        }
        assert_eq!(diagnostics.person_framing_camera, person.then_some(0));
        let coverage = Coverage::new(&room);
        assert!(coverage.suitable(camera, person), "seed {seed}");
        rig.solve(&mut scene).unwrap();
        assert_eq!(room.cameras, scene.cameras);
        assert!(room.camera_curve_clear(camera));
        assert!((camera.path_length() - 2.).abs() < 1e-4);
        validate_fixture(&room).unwrap();
    }
}

#[test]
fn narrow_aspects_keep_the_occupant_visible_along_the_full_two_metre_track() {
    let config = BevyZeroverseConfig {
        width: 1024.,
        height: 768.,
        ..BevyZeroverseConfig::kiosk_preset()
    };
    for (seed, fisheye) in [
        (168352, false),
        (186439, false),
        (188637, true),
        (195804, true),
        (196640, false),
    ] {
        let (room, mut scene, rig) = fitted(seed, &config);
        let camera = &room.cameras[0];
        assert_eq!(camera.fisheye.is_some(), fisheye, "seed {seed}");
        assert_eq!(room.camera_diagnostics.reference_proposals, 2048);
        assert_eq!(room.camera_diagnostics.person_framing_camera, Some(0));
        assert!((1..=1024).contains(&room.camera_diagnostics.recovery_path_proposals));
        assert!(room.camera_settings.intrinsics.contains(camera.fov_degrees));
        assert!((camera.path_length() - 2.).abs() < 1e-4);
        assert!(camera.start.distance(camera.end) >= 0.5);
        assert!(room.camera_curve_clear(camera));
        assert!(Coverage::new(&room).suitable(camera, true));
        if seed == 186439 {
            // Both directions around the divider are clear. In the wrong
            // direction the occupant opens 55 degrees off axis and then moves.
            let forward = (camera.target - camera.start).normalize();
            assert!(room.humans.iter().filter(|h| !h.neighbor).any(|h| {
                let body = h.transform().transform_point(h.joints[2]);
                forward.dot((body - camera.start).normalize()) > 15f32.to_radians().cos()
            }));
        }
        validate_fixture(&room).unwrap();
        rig.solve(&mut scene).unwrap();
        assert_eq!(room.cameras, scene.cameras);
    }
}

#[test]
fn dense_moving_groups_keep_person_lens_and_overlap_after_recovery() {
    for (seed, count, person) in [
        (4725, 3, None),
        (4782, 3, Some(0)),
        (5271, 3, Some(2)),
        (923, 4, Some(3)),
    ] {
        check_group(seed, count, person, 1);
    }
}

#[test]
fn wider_anchors_and_following_peers_replay_in_their_logical_slots() {
    for (seed, person) in [
        (5054, 1),
        (5820, 1),
        (7209, 0),
        (7441, 1),
        (7540, 0),
        (7553, 0),
        (8035, 0),
    ] {
        check_group(seed, 3, Some(person), 3);
    }
}

#[test]
fn small_rigs_share_the_same_budget_across_different_peer_distances() {
    for (seed, person) in [
        (8525, 2),
        (8714, 0),
        (9517, 2),
        (10531, 2),
        (11617, 0),
        (13110, 2),
        (13966, 2),
    ] {
        check_group(seed, 3, Some(person), 3);
    }
}

#[test]
fn four_view_recovery_preserves_both_the_reference_and_the_person_view() {
    for (seed, person) in [(1002, 2), (1058, 1), (1666, 3)] {
        check_group(seed, 4, Some(person), 3);
    }
}

fn check_group(seed: u64, count: usize, person: Option<usize>, max_passes: usize) {
    let config = BevyZeroverseConfig {
        width: 640.,
        height: 360.,
        num_cameras: count,
        indoor_density: 0.95,
        indoor_human_density: 0.85,
        ..BevyZeroverseConfig::kiosk_preset()
    };
    let (room, mut replay, rig) = fitted(seed, &config);
    assert_eq!(rig.count, count);
    let budget = max_passes * 12_288;
    let proposals = room.camera_diagnostics.recovery_path_proposals;
    assert!(proposals <= 16_384 + budget, "seed {seed}: {proposals}");
    check_views(&room, &rig, person);
    validate_fixture(&room).unwrap();
    rig.solve(&mut replay).unwrap();
    assert_eq!(room.camera_diagnostics, replay.camera_diagnostics);
    assert_eq!(room.cameras, replay.cameras);

    // A borderline view can pass ordinary placement on one target and
    // require recovery on another. Always test the fallback on the fitted
    // room, without counting any earlier mixed-lens search against it.
    replay.force_group_recovery();
    let proposals = replay.camera_diagnostics.recovery_path_proposals;
    assert!(
        (1..=budget).contains(&proposals),
        "seed {seed}: {proposals}"
    );
    check_views(&replay, &rig, person);
    validate_fixture(&replay).unwrap();
}

fn check_views(room: &IndoorManifest, rig: &rig::RigRequest, person: Option<usize>) {
    let seed = room.seed;
    assert_eq!(room.camera_settings, rig.settings);
    assert_eq!(room.cameras.len(), rig.count);
    assert_eq!(room.camera_diagnostics.person_framing_camera, person);
    let coverage = Coverage::new(room);
    for (slot, camera) in room.cameras.iter().enumerate() {
        assert_eq!(camera.fisheye, rig.settings.lens_for(seed, slot));
        assert_eq!(camera.output_extent, rig.settings.slot_extent(slot));
        assert!(rig.settings.accepts_motion(seed, slot, camera));
        assert!(room.camera_curve_clear(camera));
        assert!(coverage.suitable(camera, person == Some(slot)));
    }
    assert!(room.accepts_camera_geometry());
    assert!(room.accepts_camera_visibility());
}

#[test]
fn current_fitted_workshop_keeps_the_occupant_visible_on_a_compact_track() {
    let config = BevyZeroverseConfig {
        width: 1024.,
        height: 768.,
        ..BevyZeroverseConfig::kiosk_preset()
    };
    let (room, mut replay, rig) = fit_and_solve(plan(&request(168352, &config)).unwrap());
    let camera = &room.cameras[0];
    assert_eq!(room.camera_diagnostics.person_framing_camera, Some(0));
    assert!(room.camera_diagnostics.recovery_path_proposals <= 1024);
    assert!(camera.fisheye.is_none());
    assert!(room.camera_settings.accepts_motion(room.seed, 0, camera));
    assert!(room.camera_curve_clear(camera));
    assert!(Coverage::new(&room).suitable(camera, true));
    validate(&room).unwrap();
    rig.solve(&mut replay).unwrap();
    assert_eq!(room.cameras, replay.cameras);
    assert_eq!(room.camera_diagnostics, replay.camera_diagnostics);
}

#[test]
fn current_fitted_groups_preserve_logical_slots_and_clearance_within_budget() {
    for (seed, count, person) in [(1002, 4, 2), (11617, 3, 0)] {
        let config = BevyZeroverseConfig {
            width: 640.,
            height: 360.,
            num_cameras: count,
            indoor_density: 0.95,
            indoor_human_density: 0.85,
            ..BevyZeroverseConfig::kiosk_preset()
        };
        let (room, _, rig) = fit_and_solve(plan(&request(seed, &config)).unwrap());
        assert_eq!(rig.count, count);
        assert!(room.camera_diagnostics.recovery_path_proposals <= 16_384 + 3 * 12_288);
        check_views(&room, &rig, Some(person));
        validate(&room).unwrap();
    }
}
