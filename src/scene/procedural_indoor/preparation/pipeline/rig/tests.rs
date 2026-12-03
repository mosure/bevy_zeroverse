use super::*;
use crate::scene::procedural_indoor::preparation::AssetStore;
use std::hash::{DefaultHasher, Hash, Hasher};

// Fingerprint actual mesh data and fitted animation keys, independent of Bevy asset IDs.
fn fingerprints(room: &PreparedIndoor) -> (u64, u64, usize) {
    let mut mesh = DefaultHasher::new();
    for g in &room.groups {
        g.name.hash(&mut mesh);
        mesh.write(bytemuck::bytes_of(&g.transform.to_matrix().to_cols_array()));
        for p in &g.parts {
            let data = room.meshes.get(&p.mesh).unwrap();
            for (attribute, values) in data.attributes() {
                attribute.name.hash(&mut mesh);
                mesh.write(values.get_bytes());
            }
            if let Some(indices) = data.indices() {
                for i in indices.iter() {
                    i.hash(&mut mesh);
                }
            }
        }
    }
    let mut poses = DefaultHasher::new();
    let mut frames = 0;
    for (id, actor) in &room.participants {
        id.hash(&mut poses);
        for frame in &actor.fitted_clip().0 {
            frames += 1;
            for m in frame
                .bones
                .iter()
                .chain(frame.fingers.iter().flatten().flat_map(|h| h.iter()))
            {
                poses.write(bytemuck::bytes_of(&m.to_cols_array()));
            }
            for j in frame.joints {
                poses.write(bytemuck::bytes_of(&j.to_array()));
            }
            poses.write(bytemuck::bytes_of(&frame.head.to_array()));
        }
    }
    (mesh.finish(), poses.finish(), frames)
}

fn remove_rig(scene: &mut IndoorManifest) {
    scene.cameras.clear();
    scene.camera_settings = default();
    scene.camera_aspect_ratio = 1.;
    scene.camera_diagnostics = default();
}

#[test]
fn finalized_geometry_and_motion_are_seeded_independently_of_the_rig() {
    use layout::IndoorLayout::{Hallway, OpenOffice};
    let mut total_frames = 0;
    let mut total_mechanisms = 0;
    for (seed, layout, dynamic) in [
        (93002, Hallway, true),
        (93003, OpenOffice, true),
        (93000, OpenOffice, false),
    ] {
        let mut control = None;
        for (count, policy, aspect) in [
            (
                1,
                r#"{"baseline":0.3,"motion_fraction":0,"intrinsics":{"fov_y_min_degrees":60,"fov_y_max_degrees":60}}"#,
                1.0_f32,
            ),
            (
                4,
                r#"{"motion_fraction":1,"intrinsics":{"bias":0.65},"roll":{"max_degrees":22}}"#,
                1.5,
            ),
            (
                2,
                r#"{"ceiling_mount":{"probability":1,"motion_fraction":1,"travel_m":[0.1,0.6]}}"#,
                0.8,
            ),
        ] {
            let config = BevyZeroverseConfig {
                dynamic_scene: dynamic,
                indoor_layout: layout,
                indoor_human_density: 0.85,
                indoor_quality: IndoorQuality::Portable,
                indoor_camera: Some(policy.into()),
                ..default()
            };
            let settings = ZeroverseSceneSettings {
                num_cameras: count,
                ..default()
            };
            let mut request = Request::new(seed, &config, &settings, default());
            request.aspect = aspect.to_bits();
            if count == 4 {
                use bevy_zeroverse_capture::formats::CameraExtent;
                request.camera_extents = Some(
                    (0..count)
                        .map(|i| CameraExtent {
                            width: if i % 2 == 0 { 320 } else { 192 },
                            height: 224,
                        })
                        .collect(),
                );
            }
            let room = bevy::tasks::block_on(request.prepare(
                StagedAssets::new(&Assets::<Image>::default()),
                StagedAssets::new(&Assets::<StandardMaterial>::default()),
                StagedAssets::new(&Assets::<Mesh>::default()),
            ))
            .unwrap_or_else(|e| panic!("room {seed}, {count} cameras: {e}"));
            assert_eq!(room.manifest.cameras.len(), count);
            assert!(room
                .manifest
                .cameras
                .iter()
                .all(|c| room.manifest.camera_curve_clear(c)));
            if count == 2 {
                assert!(room
                    .manifest
                    .cameras
                    .iter()
                    .all(|c| c.ceiling_mount.is_some() && c.fisheye.is_some() && c.start != c.end));
            }
            if count == 4 {
                assert!(room
                    .manifest
                    .cameras
                    .iter()
                    .all(|c| c.output_extent.is_some() && c.start != c.end));
            }
            let digest = fingerprints(&room);
            let accepted = room
                .manifest
                .indoor_motion
                .iter()
                .flat_map(|m| &m.mechanisms)
                .filter(|m| m.rejection.is_none())
                .count();
            let mut scene = room.manifest;
            let camera = scene.cameras[0].clone();
            remove_rig(&mut scene);
            eprintln!("room {seed} {count} cameras: {} human pose keys, {accepted} accepted mechanisms, mesh {:016x}, poses {:016x}", digest.2, digest.0, digest.1);
            if let Some((world, expected, first)) = &control {
                assert!(
                    world == &scene,
                    "non-camera manifest changed for {seed}, {count} cameras"
                );
                assert_eq!(&digest, expected);
                assert_ne!(&camera, first);
            } else {
                total_frames += digest.2;
                total_mechanisms += accepted;
                control = Some((scene, digest, camera));
            }
        }
    }
    assert!(total_frames > 0 && total_mechanisms > 0);
}

#[test]
fn swept_space_blocks_a_room_lens_and_a_ceiling_mount_without_changing_the_world() {
    use crate::human_motion::planning::ModelMotionSpace;
    let mut room =
        IndoorManifest::generate_with_humans(93003, layout::IndoorLayout::OpenOffice, 0.65, 0, 0.4)
            .unwrap();
    for json in [
        r#"{"motion_fraction":0}"#,
        r#"{"ceiling_mount":{"probability":1,"motion_fraction":1,"travel_m":[0.2,0.8]}}"#,
    ] {
        room.model_motion_space = None;
        let policy = cameras::CameraSettings::parse(json).unwrap();
        room.resample_cameras(1, policy.clone(), 1.).unwrap();
        let original = room.cameras[0].clone();
        assert!(room.camera_curve_clear(&original));
        let hit = original
            .ceiling_mount
            .as_ref()
            .map_or(original.start, |m| m.surface.lerp(original.start, 0.3));
        room.model_motion_space = Some(vec![ModelMotionSpace {
            actor_id: room.humans[0].id,
            bounds: vec![(hit - Vec3::splat(0.06), hit + Vec3::splat(0.06))],
        }]);
        assert!(!room.camera_curve_clear(&original));
        assert!(room.validate_fitted_camera_clearance().is_err());
        let mut world = room.clone();
        remove_rig(&mut world);
        room.resample_cameras(1, policy, 1.).unwrap();
        assert_ne!(room.cameras[0], original);
        assert!(room.camera_curve_clear(&room.cameras[0]));
        assert!(room.validate_fitted_camera_clearance().is_ok());
        if room.cameras[0].ceiling_mount.is_none() {
            let mut closeup = room.clone();
            closeup.cameras[0].target = closeup.cameras[0].start + Vec3::X * 0.2;
            assert!(closeup.validate_fitted_camera_clearance().is_ok());
            assert!(!closeup.camera_curve_clear(&closeup.cameras[0]));
        }
        let mut after = room.clone();
        remove_rig(&mut after);
        assert_eq!(after, world);
    }
}
