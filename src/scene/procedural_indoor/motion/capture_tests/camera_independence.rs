//! The same observed exposure from a common pinhole in two independently generated rigs.
use super::*;
use crate::scene::{
    procedural_indoor::{layout::IndoorLayout, reset_indoor_sequence, IndoorQuality},
    ZeroverseSceneType,
};

#[test]
#[ignore = "lossless headless Vulkan capture across two full room regenerations"]
fn changing_camera_count_preserves_observed_dynamic_geometry() {
    let _session = SAMPLER.lock().unwrap();
    let seed = 93003;
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let pinhole = r#"{"motion_fraction":0,"roll":{"max_degrees":0},"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#;
    let config = |count| BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::OpenOffice,
        indoor_seed: Some(seed),
        indoor_human_density: 0.85,
        dynamic_scene: true,
        indoor_camera: Some(pinhole.into()),
        indoor_quality: IndoorQuality::Portable,
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        headless: true,
        initialize_scene: false,
        editor: false,
        gizmos: false,
        keybinds: false,
        rotation_augmentation: false,
        image_copiers: true,
        num_cameras: count,
        width: 160.,
        height: 120.,
        ssaa_factor: 1,
        playback_steps: 3,
        render_modes: modes.clone(),
        ..default()
    };
    let (mut app, room) = load(config(1));
    let pose = room.cameras[0].transform_at(0.);
    let shots = [(pose.translation, pose.translation + *pose.forward())];
    aim(&mut app, &shots, 72.);
    let a = capture(&mut app, vec![0.5, 1.], modes.clone());
    app.insert_resource(config(4));
    reset_indoor_sequence(app.world_mut(), seed);
    let changed = regenerate(&mut app);
    assert_eq!(changed.cameras.len(), 4);
    assert!(!changed.humans.is_empty());
    aim(&mut app, &shots, 72.);
    let b = capture(&mut app, vec![0.5, 1.], modes);
    assert_eq!((a.views.len(), b.views.len()), (3, 12));
    assert_eq!(a.human_instance_ids, b.human_instance_ids);
    assert_eq!(a.human_pose_steps, b.human_pose_steps);
    assert!(!a.human_pose_steps.is_empty() && a.human_pose_steps[0] != a.human_pose_steps[1]);
    for (i, v) in a.views.iter().enumerate() {
        let w = &b.views[i * 4];
        assert_eq!(v.world_from_view, w.world_from_view);
        assert_eq!(v.calibration, w.calibration);
        assert_eq!(v.trajectory_progress, w.trajectory_progress);
        assert!(!v.depth.is_empty() && !v.semantic.is_empty() && !v.color.is_empty());
        assert!(v.depth == w.depth, "depth at instant {i}");
        assert!(v.semantic == w.semantic, "semantic at instant {i}");
        let rgb_a: &[f32] = bytemuck::cast_slice(&v.color);
        let rgb_b: &[f32] = bytemuck::cast_slice(&w.color);
        assert_eq!(rgb_a.len(), rgb_b.len());
        let peak = rgb_a
            .iter()
            .zip(rgb_b)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        eprintln!(
            "matched exposure {i}: {} depth and semantic pixels, RGB peak {peak}",
            v.depth.len() / 16
        );
        assert!(peak <= 1e-5, "RGB at instant {i}: {peak}");
    }
}
