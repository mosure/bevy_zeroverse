use super::{IndoorLayout, PartitionAccess};
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::motion::capture_tests::{
            aim, capture, load, save_color_gallery, SAMPLER,
        },
        ZeroverseSceneType,
    },
};
use bevy::prelude::*;

#[test]
#[ignore = "native RGB, semantic and metric depth through a cased passage and an arch"]
fn camera_captures_see_through_both_shared_workspace_openings() {
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Semantic, RenderMode::Depth];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::OpenOffice,
        indoor_seed: Some(36),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        num_cameras: 2,
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        width: 512.,
        height: 336.,
        ssaa_factor: 2,
        playback_steps: 1,
        rotation_augmentation: false,
        render_modes: modes.clone(),
        z_depth: true,
        depth_format: DepthFormat::Linear,
        ..default()
    });
    let mut openings: Vec<_> = scene
        .program
        .as_ref()
        .unwrap()
        .partitions
        .iter()
        .filter(|p| p.access == PartitionAccess::OpenPassage)
        .collect();
    openings.sort_by(|a, b| a.arch_rise.total_cmp(&b.arch_rise));
    assert_eq!(openings.len(), 2);
    assert!(openings[0].arch_rise == 0. && openings[1].arch_rise > 0.);
    let shots: Vec<_> = openings
        .iter()
        .map(|p| {
            let target = p.position(p.door_center, 1.33);
            let normal = if p.axis == 0 { Vec3::X } else { Vec3::Z };
            let eye = target - normal * p.coordinate.signum() * 2.9 + Vec3::Y * 0.20;
            (eye, target)
        })
        .collect();
    aim(&mut app, &shots, 64.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    assert_eq!(sample.indoor.as_ref().unwrap().program, scene.program);
    let frame = SemanticLabel::DoorFrame.color().to_linear().to_f32_array();
    for (w, view) in openings.iter().zip(&sample.views) {
        let k = view.calibration.as_ref().unwrap();
        let inverse = Mat4::from_cols_array_2d(&view.world_from_view).inverse();
        let semantic = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
        let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
        assert!(semantic.iter().filter(|&&px| px == frame).count() > 50);
        for fraction in [-0.24, 0., 0.24] {
            let point = w.position(w.door_center + w.door_width * fraction, 1.45);
            let projected = inverse.transform_point3(point);
            let pixel = k.project(projected.to_array()).unwrap();
            assert!(k.in_image(pixel));
            let [x, y] = pixel.map(|v| v.floor() as usize);
            let idx = y * k.image_size[0] as usize + x;
            assert_ne!(semantic[idx], frame);
            assert!(
                depth[idx][0].is_finite() && depth[idx][0] > -projected.z + 0.16,
                "passage width={} fraction={fraction} depth={} wall plane={}",
                w.door_width,
                depth[idx][0],
                -projected.z
            );
        }
    }
    save_color_gallery(&sample, 2, &[0], "PARTITION_CAPTURE_GALLERY");
}
