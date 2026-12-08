use super::{CameraSettings, IndoorManifest};
use crate::sample::failure::{CaptureError, SceneRejectionKind};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    policy: serde_json::Value,
    rooms: Vec<Receipt>,
}

#[derive(Deserialize)]
struct Receipt {
    room: IndoorManifest,
    rejection: Option<String>,
}

#[test]
#[ignore = "full 16-camera connected rig with an occupant behind a hallway door"]
fn side_office_occupant_keeps_connected_mixed_calibrations() {
    use super::super::{layout::IndoorLayout, validation::validate_layout};
    use super::coverage::Coverage;
    let bytes = include_bytes!("../../../../tests/fixtures/stage41_camera_admission_g293.json.zst");
    let reader = ruzstd::decoding::StreamingDecoder::new(&bytes[..]).unwrap();
    let fixture: Fixture = serde_json::from_reader(reader).unwrap();
    let settings = CameraSettings::parse(&fixture.policy.to_string()).unwrap();
    let seed = 910093;
    let scene =
        IndoorManifest::generate_with_humans(seed, IndoorLayout::Hallway, 0.65, 0, 0.25).unwrap();
    assert!(scene.humans.iter().any(|h| !h.neighbor));
    assert!(scene
        .humans
        .iter()
        .all(|h| h.neighbor || !scene.in_primary_room(h.position, 0.)));
    let mut rig = scene.clone();
    rig.resample_cameras(16, settings.clone(), 224. / 176.)
        .unwrap();
    let slot = rig.camera_diagnostics.person_framing_camera.unwrap();
    assert!(rig.cameras[0].is_ceiling_mounted());
    assert!(!rig.cameras[slot].is_ceiling_mounted());
    assert!(Coverage::for_ceiling_search(&rig).suitable(&rig.cameras[slot], true));
    assert!(rig.accepts_camera_geometry() && rig.accepts_camera_visibility());
    for (index, camera) in rig.cameras.iter().enumerate() {
        assert_eq!(camera.fisheye, settings.lens_for(seed, index));
        assert!(settings.accepts_motion(seed, index, camera));
        assert!(rig.camera_curve_clear(camera));
    }
    assert_eq!(scene.objects, rig.objects);
    assert_eq!(scene.humans, rig.humans);
    validate_layout(&rig).unwrap();
}

/// Frozen 0.75.0 training rooms include the original furniture, people and
/// optics. Regenerating just their seeds would test a different furnished room.
#[test]
#[ignore = "full 16-camera CPU replay of accepted rooms and expensive production rejections"]
fn stage41_replays_published_camera_decisions_and_proposals() {
    let bytes = include_bytes!("../../../../tests/fixtures/stage41_camera_admission_g293.json.zst");
    let reader = ruzstd::decoding::StreamingDecoder::new(&bytes[..]).unwrap();
    let fixture: Fixture = serde_json::from_reader(reader).unwrap();
    let settings = CameraSettings::parse(&fixture.policy.to_string()).unwrap();
    assert_eq!(
        fixture
            .rooms
            .iter()
            .map(|r| r.room.seed)
            .collect::<Vec<_>>(),
        [
            614_440_196,
            614_440_199,
            614_440_200,
            614_449_168,
            614_449_169
        ]
    );

    for Receipt {
        mut room,
        rejection,
    } in fixture.rooms
    {
        assert_eq!(room.generator_version, 293);
        let cameras = std::mem::take(&mut room.cameras);
        let diagnostics = std::mem::take(&mut room.camera_diagnostics);
        let result = room.resample_cameras_typed(16, settings.clone(), 1.0);
        match (result, rejection) {
            (Ok(()), None) => assert_eq!(room.cameras.len(), 16),
            (Err(CaptureError::Rejected { rejection, .. }), Some(expected)) => {
                assert_eq!(rejection.kind, SceneRejectionKind::CameraPlacement);
                assert_eq!(rejection.seed, room.seed);
                // Includes the number of placed views and each rejection counter.
                assert_eq!(rejection.reason, expected);
            }
            (actual, expected) => {
                panic!("room {} expected {expected:?}, got {actual:?}", room.seed)
            }
        }
        assert_eq!(
            room.cameras, cameras,
            "camera/optics replay for {}",
            room.seed
        );
        assert_eq!(
            room.camera_diagnostics, diagnostics,
            "proposal counters for {}",
            room.seed
        );
    }
}
