use super::*;
use crate::{
    app::BevyZeroverseConfig,
    camera::{pinhole, CaptureCameraIndex, PerspectiveSampler, PlaybackMode, ZeroverseCamera},
    render::{semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::{
            motion::capture_tests::{capture, load, SAMPLER},
            IndoorQuality,
        },
        ZeroverseSceneType,
    },
};

// This carton is visible through two openings from a narrow range of bearings.
// Keep its published calibrated rig as an optical regression fixture.
fn use_archived_furnishing_rig(app: &mut App, scene: &IndoorManifest) {
    let mut archive = scene.clone();
    archive.generator_version = 433;
    archive
        .resample_cameras(
            scene.cameras.len(),
            scene.camera_settings.clone(),
            scene.camera_aspect_ratio,
        )
        .unwrap();
    let world = app.world_mut();
    for (index, mut live, projection) in world
        .query::<(
            &CaptureCameraIndex,
            &mut ZeroverseCamera,
            Option<&mut Projection>,
        )>()
        .iter_mut(world)
    {
        let camera = &archive.cameras[index.0];
        assert!(camera.fisheye.is_none() && live.fisheye.is_none());
        live.trajectory = camera.runtime_trajectory();
        live.perspective_sampler = PerspectiveSampler::exact(camera.fov_degrees);
        live.principal_point_offset = camera.principal_point_offset.unwrap_or_default();
        if let Some(mut projection) = projection {
            *projection = pinhole::projection(
                live.perspective_sampler.sample(),
                live.principal_point_offset,
            );
        }
    }
    world.resource_mut::<IndoorManifest>().cameras = archive.cameras;
}

#[test]
#[ignore = "native archive metadata for a nonpublic room with a mezzanine"]
fn office_capture_exports_the_exact_program_regions_and_connections() {
    let _session = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Mixed,
        indoor_seed: Some(910038),
        indoor_density: 0.65,
        indoor_human_density: 0.25,
        indoor_quality: IndoorQuality::Portable,
        num_cameras: 2,
        width: 96.,
        height: 80.,
        playback_steps: 1,
        playback_mode: PlaybackMode::Still,
        rotation_augmentation: false,
        headless: true,
        initialize_scene: false,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        render_modes: modes.clone(),
        ..default()
    });
    let sample = capture(&mut app, vec![], modes);
    assert!(!scene.layout.is_public());
    assert!(scene.envelope.as_ref().unwrap().mezzanine.is_some());
    let expected = scene.room_topology();
    assert!(expected.regions.len() > 1);
    assert_eq!(
        sample.indoor_render_metadata.unwrap()["region_topology"],
        serde_json::to_value(expected).unwrap()
    );
}

#[test]
#[ignore = "native reciprocal carton visibility through a fitted stockroom door"]
fn stocked_cartons_are_shared_on_real_surfaces_through_the_door() {
    let _session = SAMPLER.lock().unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Position,
        RenderMode::Semantic,
        RenderMode::CoVisibility,
    ];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Mixed,
        indoor_seed: Some(910011),
        indoor_density: 0.65,
        indoor_human_density: 0.25,
        indoor_quality: IndoorQuality::Portable,
        num_cameras: 4,
        width: 320.,
        height: 240.,
        ssaa_factor: 2,
        indoor_camera: Some(r#"{"reconstruction_scope":"main_envelope"}"#.into()),
        playback_steps: 1,
        playback_mode: PlaybackMode::Still,
        rotation_augmentation: false,
        headless: true,
        initialize_scene: false,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        render_modes: modes.clone(),
        ..default()
    });
    use_archived_furnishing_rig(&mut app, &scene);
    let sample = capture(&mut app, vec![], modes);
    let program = scene.program.as_ref().unwrap();
    let storage = program
        .zones
        .iter()
        .find(|z| z.activity == IndoorLayout::Workshop)
        .unwrap();
    let [lo, hi] = sample.aabb.map(Vec3::from_array);
    let label = SemanticLabel::Box.color().to_linear().to_f32_array();
    let mut shared = [[0_usize; 4]; 4];
    assert_eq!(sample.views.len(), shared.len());
    for (i, view) in sample.views.iter().enumerate() {
        let fixture = &app.world().resource::<IndoorManifest>().cameras[i];
        assert!(Mat4::from_cols_array_2d(&view.world_from_view)
            .abs_diff_eq(fixture.transform_at(0.).to_matrix(), 1e-4));
        assert!((view.fovy - fixture.fov_degrees.to_radians()).abs() < 1e-4);
        let positions: &[[f32; 4]] = bytemuck::cast_slice(&view.position);
        let labels: &[[f32; 4]] = bytemuck::cast_slice(&view.semantic);
        let visibility: &[[f32; 4]] = bytemuck::cast_slice(&view.co_visibility);
        for ((p, &class), mask) in positions.iter().zip(labels).zip(visibility) {
            if class != label || p[3] != 1. || mask[2] != 1. {
                continue;
            }
            let xz = (lo + (hi - lo) * Vec3::from_slice(p)).xz();
            if xz.cmpgt(storage.min + Vec2::splat(0.12)).all()
                && xz.cmplt(storage.max - Vec2::splat(0.12)).all()
            {
                for (j, n) in shared[i].iter_mut().enumerate() {
                    *n += usize::from((mask[0] as u16) & (1 << j) != 0);
                }
            }
        }
    }
    assert!(
        (0..4).any(|i| (0..4).any(|j| i != j && shared[i][j] >= 48 && shared[j][i] >= 8)),
        "reciprocal stockroom carton pixels {shared:?}"
    );
}

#[test]
#[ignore = "native lossless optical capture through a furnished hallway frontage"]
fn secondary_desk_and_screen_are_shared_first_surfaces_in_the_sampled_rig() {
    let _session = SAMPLER.lock().unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Position,
        RenderMode::Semantic,
        RenderMode::CoVisibility,
    ];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Hallway,
        // An open frontage with the desk and laptop visible from the hall.
        // The former fixture (912306) now has a closed sliding divider.
        indoor_seed: Some(912418),
        indoor_density: 0.65,
        indoor_human_density: 0.25,
        indoor_quality: IndoorQuality::Portable,
        num_cameras: 4,
        width: 224.,
        height: 176.,
        ssaa_factor: 2,
        indoor_camera: Some(r#"{"reconstruction_scope":"main_envelope"}"#.into()),
        ovoxel_mode: crate::app::OvoxelMode::CpuAsync,
        ovoxel_resolution: 96,
        playback_steps: 1,
        playback_mode: PlaybackMode::Still,
        rotation_augmentation: false,
        headless: true,
        initialize_scene: false,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        render_modes: modes.clone(),
        ..default()
    });
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 4);
    let [lo, hi] = sample.aabb.map(Vec3::from_array);
    let plan = scene.program.as_ref().unwrap();
    let voxels = sample
        .ovoxel
        .as_ref()
        .expect("requested main-envelope volume");
    assert_eq!(voxels.aabb, sample.aabb);
    let desk_id = voxels
        .semantic_labels
        .iter()
        .position(|s| s == "desk")
        .unwrap() as u16;
    let primary = scene.primary_region();
    assert!(
        voxels
            .coords
            .iter()
            .zip(&voxels.semantics)
            .any(|(coord, &label)| {
                let center = (Vec3::from_array(coord.map(|v| v as f32)) + Vec3::splat(0.5))
                    / voxels.resolution as f32;
                let world = lo + (hi - lo) * center;
                label == desk_id && !primary.contains_projection(world.xz(), 0.)
            }),
        "the bay desk must occupy annotated voxels outside the primary room"
    );
    let classes = [
        SemanticLabel::Desk,
        SemanticLabel::Laptop,
        SemanticLabel::Monitor,
    ]
    .map(|class| class.color().to_linear().to_f32_array());
    let mut shared = [0; 3];
    for (i, view) in sample.views.iter().enumerate() {
        let reference = usize::from(i == 0);
        let world: &[[f32; 4]] = bytemuck::cast_slice(&view.position);
        let semantic: &[[f32; 4]] = bytemuck::cast_slice(&view.semantic);
        let visibility: &[[f32; 4]] = bytemuck::cast_slice(&view.co_visibility);
        assert_eq!(world.len(), 224 * 176);
        let rgb: &[[f32; 4]] = bytemuck::cast_slice(&view.color);
        assert_eq!(rgb.len(), world.len());
        assert!(rgb.iter().all(|p| p.iter().all(|v| v.is_finite())));
        assert!(rgb.iter().any(|p| p[0] > 0.05));
        assert_eq!(world.len(), semantic.len());
        assert_eq!(world.len(), visibility.len());
        for ((p, label), bits) in world.iter().zip(semantic).zip(visibility) {
            if p[3] != 1. || bits[2] != 1. || bits[0] as u16 & (1 << reference) == 0 {
                continue;
            }
            let Some(class) = classes.iter().position(|c| c == label) else {
                continue;
            };
            let xz = (lo + (hi - lo) * Vec3::from_slice(p)).xz();
            if plan.zones.iter().enumerate().any(|(j, z)| {
                Some(j) != plan.primary_zone
                    && xz.cmpgt(z.min + Vec2::splat(0.12)).all()
                    && xz.cmplt(z.max - Vec2::splat(0.12)).all()
            }) {
                shared[class] += 1;
            }
        }
    }
    assert!(
        shared[0] >= 24 && shared[1] + shared[2] >= 12,
        "shared desk/laptop/monitor pixels {shared:?}"
    );
}

#[test]
#[ignore = "native lossless position and co-visibility for a sampled hallway rig"]
fn ordinary_rig_captures_shared_surfaces_beyond_the_primary_hallway() {
    let _session = SAMPLER.lock().unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Position,
        RenderMode::CoVisibility,
    ];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Hallway,
        indoor_seed: Some(912304),
        indoor_density: 0.65,
        indoor_human_density: 0.25,
        indoor_quality: IndoorQuality::Portable,
        num_cameras: 4,
        width: 224.,
        height: 176.,
        ssaa_factor: 2,
        indoor_camera: Some(r#"{"baseline":0.5,"reconstruction_scope":"main_envelope"}"#.into()),
        playback_steps: 1,
        playback_mode: PlaybackMode::Still,
        rotation_augmentation: false,
        headless: true,
        initialize_scene: false,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        render_modes: modes.clone(),
        ..default()
    });
    assert!(scene.accepts_camera_geometry() && scene.accepts_camera_visibility());
    let sample = capture(&mut app, vec![], modes);
    let [lo, hi] = sample.aabb.map(Vec3::from_array);
    let plan = scene.program.as_ref().unwrap();
    let mut views_with_shared_bay = 0;
    for (i, view) in sample.views.iter().enumerate() {
        let positions: &[[f32; 4]] = bytemuck::cast_slice(&view.position);
        let visibility: &[[f32; 4]] = bytemuck::cast_slice(&view.co_visibility);
        assert_eq!(positions.len(), 224 * 176);
        assert_eq!(visibility.len(), positions.len());
        let shared = positions
            .iter()
            .zip(visibility)
            .filter(|(p, mask)| {
                if p[3] != 1. || mask[2] != 1. || mask[0] as u16 & !(1 << i) == 0 {
                    return false;
                }
                let xz = (lo + (hi - lo) * Vec3::from_slice(&p[..3])).xz();
                plan.zones.iter().enumerate().any(|(j, zone)| {
                    Some(j) != plan.primary_zone
                        && xz.cmpgt(zone.min + 0.12).all()
                        && xz.cmplt(zone.max - 0.12).all()
                })
            })
            .count();
        views_with_shared_bay += usize::from(shared >= 48);
    }
    assert_eq!(sample.views.len(), 4);
    assert!(
        views_with_shared_bay >= 2,
        "{views_with_shared_bay} supported views"
    );
}

#[test]
#[ignore = "native mixed-optics capture of three synchronized 16-camera exposures"]
fn hallway_occupant_has_another_view_at_each_exposure() {
    let _session = SAMPLER.lock().unwrap();
    let mut policy: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../cameras/ceiling/tests/mixed_training_camera_settings.json"
    ))
    .unwrap();
    policy["multiview"] = serde_json::json!({"graph":"connected","min_overlap":0.2,"min_baseline":0.4,"min_reference_baseline":1.75,"max_baseline":8.,"min_spread":0.25,"trajectory_variation":0.5,"target_variation":0.5});
    policy["reconstruction_scope"] = "main_envelope".into();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Semantic,
        RenderMode::Position,
        RenderMode::CoVisibility,
    ];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Hallway,
        indoor_seed: Some(910093),
        indoor_density: 0.65,
        indoor_human_density: 0.25,
        indoor_quality: IndoorQuality::Portable,
        num_cameras: 16,
        width: 224.,
        height: 176.,
        ssaa_factor: 2,
        indoor_camera: Some(policy.to_string()),
        playback_steps: 3,
        playback_mode: PlaybackMode::Still,
        rotation_augmentation: false,
        headless: true,
        initialize_scene: false,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        render_modes: modes.clone(),
        ..default()
    });
    assert_eq!(scene.humans.iter().filter(|h| !h.neighbor).count(), 1);
    assert!(scene.accepts_camera_geometry() && scene.accepts_camera_visibility());
    assert!(scene.cameras.iter().all(|c| scene.camera_curve_clear(c)));
    assert!(scene.camera_diagnostics.shared_subject_updates <= 1);
    assert!(scene.camera_diagnostics.shared_subject_candidates <= 40);
    for (i, camera) in scene.cameras.iter().enumerate() {
        let settings = &scene.camera_settings;
        assert_eq!(camera.fisheye, settings.lens_for(scene.seed, i));
        assert_eq!(
            camera.is_ceiling_mounted(),
            settings.ceiling_mounted(scene.seed, i)
        );
        assert!(settings.accepts_motion(scene.seed, i, camera));
    }
    let sample = capture(&mut app, vec![0.5, 1.], modes);
    assert_eq!(sample.views.len(), 48);
    crate::scene::procedural_indoor::motion::capture_tests::save_color_gallery(
        &sample,
        16,
        &[0, 1, 2],
        "ZV_HALL_PNG",
    );
    assert_shared_occupant::<16>(&scene, &sample, 224 * 176);
}

#[test]
#[ignore = "three native views, no manual poses, three synchronized exposures"]
fn off_axis_lobby_visitor_has_calibrated_peer_support() {
    use crate::scene::procedural_indoor::{
        cameras::CameraSettings, motion::capture_tests::save_color_gallery,
    };
    let _session = SAMPLER.lock().unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Semantic,
        RenderMode::Position,
        RenderMode::CoVisibility,
    ];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::ElevatorLanding,
        indoor_seed: Some(472290),
        indoor_density: 0.2,
        indoor_human_density: 0.7,
        indoor_camera: Some(serde_json::to_string(&CameraSettings::default()).unwrap()),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        indoor_quality: IndoorQuality::Portable,
        num_cameras: 3,
        width: 320.,
        height: 320.,
        ssaa_factor: 1,
        playback_steps: 3,
        playback_mode: PlaybackMode::Still,
        rotation_augmentation: false,
        headless: true,
        initialize_scene: false,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        render_modes: modes.clone(),
        ..default()
    });
    assert_eq!(scene.humans.iter().filter(|h| !h.neighbor).count(), 1);
    assert!(scene.accepts_camera_geometry() && scene.accepts_camera_visibility());
    assert!(scene.cameras.iter().all(|c| scene.camera_curve_clear(c)));
    assert!(scene
        .camera_diagnostics
        .person_framing_camera
        .is_some_and(|i| i > 0));
    let sample = capture(&mut app, vec![0.5, 1.], modes);
    assert_eq!(sample.views.len(), 9);
    save_color_gallery(&sample, 3, &[0, 1, 2], "ZV_PEER_PNG");
    assert_shared_occupant::<3>(&scene, &sample, 320 * 320);
}

fn assert_shared_occupant<const N: usize>(
    scene: &IndoorManifest,
    sample: &crate::sample::Sample,
    pixels: usize,
) {
    let person = SemanticLabel::Person.color().to_linear().to_f32_array();
    let [lo, hi] = sample.aabb.map(Vec3::from_array);
    let role = scene.camera_diagnostics.person_framing_camera.unwrap();
    for views in sample.views.as_chunks::<N>().0 {
        let mut shared = [0usize; N];
        let mut verified = [0usize; N];
        let peers = views.each_ref().map(|v| {
            let labels: &[[f32; 4]] = bytemuck::cast_slice(&v.semantic);
            let positions: &[[f32; 4]] = bytemuck::cast_slice(&v.position);
            (
                v.calibration.as_ref().unwrap(),
                Mat4::from_cols_array_2d(&v.world_from_view).inverse(),
                labels,
                positions,
            )
        });
        for (i, view) in views.iter().enumerate() {
            let (_, _, labels, positions) = peers[i];
            let visibility: &[[f32; 4]] = bytemuck::cast_slice(&view.co_visibility);
            assert_eq!(labels.len(), pixels);
            assert_eq!(visibility.len(), labels.len());
            assert_eq!(positions.len(), labels.len());
            assert_eq!(view.color.len(), std::mem::size_of_val(labels));
            for ((&label, p), bits) in labels.iter().zip(positions).zip(visibility) {
                let mask = bits[0] as u16 & !(1 << i);
                if label != person || p[3] != 1. || bits[2] != 1. || mask == 0 {
                    continue;
                }
                shared[i] += 1;
                let world = lo + (hi - lo) * Vec3::from_slice(p);
                // Independently check the actual class and first surface in the peer's
                // lossless render at the projected pixel, including its fisheye mask.
                let corroborated =
                    peers
                        .iter()
                        .enumerate()
                        .any(|(j, &(lens, inverse, classes, hits))| {
                            if mask & (1 << j) == 0 {
                                return false;
                            }
                            let Some(uv) = lens
                                .project(inverse.transform_point3(world).to_array())
                                .filter(|&uv| lens.in_image(uv))
                            else {
                                return false;
                            };
                            let pixel =
                                uv[1] as usize * lens.image_size[0] as usize + uv[0] as usize;
                            let hit = hits[pixel];
                            classes[pixel] == person
                                && hit[3] == 1.
                                && world.distance(lo + (hi - lo) * Vec3::from_slice(&hit)) <= 0.12
                        });
                verified[i] += usize::from(corroborated);
            }
        }
        eprintln!(
            "room time={} role={role} shared={shared:?} class_and_surface={verified:?}",
            views[0].time
        );
        assert!(verified[role] > 0 && verified.iter().filter(|&&n| n > 0).count() >= 2);
        assert!(verified.iter().sum::<usize>() >= 48);
    }
}
