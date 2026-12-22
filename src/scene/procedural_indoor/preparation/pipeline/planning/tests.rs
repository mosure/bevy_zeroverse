use super::*;
use crate::sample::failure::SceneRejectionKind;
use bevy::tasks::block_on;

fn kiosk() -> (
    BevyZeroverseConfig,
    ZeroverseSceneSettings,
    gi::IndoorGiSettings,
) {
    let config = BevyZeroverseConfig {
        width: 384.,
        height: 216.,
        indoor_quality: IndoorQuality::Portable,
        indoor_gpu_materials: false,
        ..BevyZeroverseConfig::kiosk_preset()
    };
    let settings = ZeroverseSceneSettings {
        num_cameras: config.num_cameras,
        rotation_augmentation: config.rotation_augmentation,
        ..default()
    };
    (
        config,
        settings,
        gi::IndoorGiSettings {
            enabled: false,
            ..default()
        },
    )
}

#[derive(Default)]
struct Stores {
    images: Assets<Image>,
    materials: Assets<StandardMaterial>,
    meshes: Assets<Mesh>,
}

impl Stores {
    fn commit(&mut self, room: PreparedIndoor) {
        room.images.commit(&mut self.images);
        room.materials.commit(&mut self.materials);
        room.meshes.commit(&mut self.meshes);
    }
}

#[test]
fn inspecting_then_resuming_preserves_the_rig_and_committed_assets() {
    let (config, settings, gi) = kiosk();
    let plan = block_on(plan_indoor(231, &config, &settings, gi)).unwrap();
    let planning = plan.planning_seconds();
    let search = plan.cameras_seconds();
    assert!(planning >= search && search > 0.);
    let rig = plan.manifest().cameras.clone();
    assert_eq!(rig.len(), 1);
    let mut a = Stores::default();
    let resumed = block_on(plan.prepare(
        StagedAssets::new(&a.images),
        StagedAssets::new(&a.materials),
        StagedAssets::new(&a.meshes),
    ))
    .unwrap();
    assert_eq!(resumed.timings.cameras_seconds, search);
    assert!(resumed.timings.wall.total_seconds >= planning);
    assert!(resumed.timings.wall.other_seconds >= 0.);
    assert_eq!(resumed.manifest.cameras, rig);

    let mut b = Stores::default();
    let direct = block_on(prepare_indoor_typed(
        231,
        &config,
        &settings,
        gi,
        StagedAssets::new(&b.images),
        StagedAssets::new(&b.materials),
        StagedAssets::new(&b.meshes),
    ))
    .unwrap();
    assert!(
        serde_json::to_vec(&resumed.manifest).unwrap()
            == serde_json::to_vec(&direct.manifest).unwrap()
    );
    a.commit(resumed);
    b.commit(direct);
    assert!(!a.images.is_empty() && !a.meshes.is_empty() && !a.materials.is_empty());
    assert_eq!(a.images.len(), b.images.len());
    assert_eq!(a.meshes.len(), b.meshes.len());
    assert_eq!(a.materials.len(), b.materials.len());
    for (id, image) in a.images.iter() {
        let other = b.images.get(id).unwrap();
        assert_eq!(image.texture_descriptor, other.texture_descriptor);
        assert!(image.data == other.data, "image {id:?}");
    }
    for (id, mesh) in a.meshes.iter() {
        let other = b.meshes.get(id).unwrap();
        assert_eq!(mesh.primitive_topology(), other.primitive_topology());
        assert!(
            mesh.indices()
                .map(|v| v.iter())
                .into_iter()
                .flatten()
                .eq(other.indices().map(|v| v.iter()).into_iter().flatten()),
            "mesh {id:?} indices"
        );
        assert!(
            mesh.attributes()
                .map(|(k, v)| (k.id, v.get_bytes()))
                .eq(other.attributes().map(|(k, v)| (k.id, v.get_bytes()))),
            "mesh {id:?} attributes"
        );
    }
}

#[test]
fn occupied_landscape_triples_keep_the_fitted_room_and_all_camera_gates() {
    use crate::scene::procedural_indoor::validation::validate_layout;

    // These rooms exhausted both the usual search and the original retry.
    // Include both person slots and a narrow stair landing needing the last
    // independent stream. Exercise the same fitting path as dataset capture.
    for (width, height, seeds) in [
        (320., 240., &[4875, 6354, 20663, 23672, 24319, 29780][..]),
        (1920., 1080., &[5007, 7527, 10270][..]),
    ] {
        let config = BevyZeroverseConfig {
            scene_type: crate::scene::ZeroverseSceneType::ProceduralIndoor,
            headless: true,
            num_cameras: 3,
            width,
            height,
            ..default()
        };
        let settings = ZeroverseSceneSettings {
            num_cameras: config.num_cameras,
            rotation_augmentation: config.rotation_augmentation,
            ..default()
        };
        for &seed in seeds {
            let plan = block_on(plan_indoor(seed, &config, &settings, default())).unwrap();
            let room = plan.manifest();
            assert_eq!(room.seed, seed);
            assert_eq!(room.cameras.len(), 3);
            // With all occupants in adjoining bays, the primary-only
            // request must not fabricate a person role. Keep the original
            // occupied workshop as an explicit framing regression too.
            if seed == 5007 {
                use crate::scene::procedural_indoor::{layout::IndoorLayout, validation};
                assert!(room.camera_settings.primary_room);
                assert!(room.humans.iter().any(|h| !h.neighbor));
                assert!(room
                    .humans
                    .iter()
                    .all(|h| h.neighbor || !room.in_primary_room(h.position, 0.)));
                assert_eq!(room.camera_diagnostics.person_framing_camera, None);
                let mut occupied =
                    IndoorManifest::furnished_557(seed, IndoorLayout::Mixed, 0.65, 0.25);
                occupied
                    .resample_cameras(3, room.camera_settings.clone(), width / height)
                    .unwrap();
                assert!(matches!(
                    occupied.camera_diagnostics.person_framing_camera,
                    Some(1 | 2)
                ));
                validation::validate_layout_for_generator(&occupied, 557).unwrap();
            } else {
                assert!(matches!(
                    room.camera_diagnostics.person_framing_camera,
                    Some(1 | 2)
                ));
            }
            validate_layout(room).unwrap();
            let policy = room.camera_settings.multiview.as_ref().unwrap();
            assert!(room.camera_group_geometry().unwrap().accepts(policy));
            assert!(room
                .camera_overlap()
                .iter()
                .all(|pair| policy.accepts(&pair.samples)));
            assert!(room.cameras.iter().all(|c| room.camera_curve_clear(c)));

            let mut replay = room.clone();
            replay
                .resample_cameras(3, room.camera_settings.clone(), width / height)
                .unwrap();
            assert_eq!(replay.cameras, room.cameras, "seed {seed}");
            assert_eq!(replay.camera_diagnostics, room.camera_diagnostics);
            assert_eq!(replay.objects, room.objects);
            assert_eq!(replay.humans, room.humans);
        }
    }
}

#[test]
fn only_valid_but_infeasible_plans_are_rejected() {
    let (mut config, settings, gi) = kiosk();
    for height in [0., 216.5, 16385., f32::NAN, f32::INFINITY] {
        config.height = height;
        assert!(config.base_camera_extent().is_err());
        assert!(matches!(
            block_on(plan_indoor(762, &config, &settings, gi)),
            Err(CaptureError::Failed(_))
        ));
    }
    config.height = 216.;
    config.indoor_camera =
        Some(r#"{"motion_fraction":1.0,"path_length_min":100.0,"path_length_max":100.0}"#.into());
    let Err(CaptureError::Rejected {
        rejection,
        retired: false,
    }) = block_on(plan_indoor(762, &config, &settings, gi))
    else {
        panic!("expected a seed-specific camera rejection")
    };
    assert_eq!(rejection.seed, 762);
    assert_eq!(rejection.kind, SceneRejectionKind::CameraPlacement);
}
