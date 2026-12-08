use super::*;
use crate::{
    app::BevyZeroverseConfig,
    camera::PlaybackMode,
    render::{semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::{
            motion::capture_tests::{capture, load, SAMPLER},
            IndoorQuality,
        },
        ZeroverseSceneType,
    },
};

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
        indoor_seed: Some(910093),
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
    let sample = capture(&mut app, vec![0.5, 1.], modes);
    assert_eq!(sample.views.len(), 48);
    let person = SemanticLabel::Person.color().to_linear().to_f32_array();
    for views in sample.views.as_chunks::<16>().0 {
        let mut total = 0;
        let mut cameras = 0;
        for (i, view) in views.iter().enumerate() {
            let labels: &[[f32; 4]] = bytemuck::cast_slice(&view.semantic);
            let visibility: &[[f32; 4]] = bytemuck::cast_slice(&view.co_visibility);
            assert_eq!(labels.len(), 224 * 176);
            assert_eq!(visibility.len(), labels.len());
            assert_eq!(view.color.len(), std::mem::size_of_val(labels));
            let pixels = labels
                .iter()
                .zip(visibility)
                .filter(|(label, bits)| {
                    **label == person && bits[2] == 1. && bits[0] as u16 & !(1u16 << i) != 0
                })
                .count();
            total += pixels;
            cameras += usize::from(pixels > 0);
        }
        assert!(
            total >= 48 && cameras >= 2,
            "shared person pixels {total}, supporting cameras {cameras}"
        );
    }
}
