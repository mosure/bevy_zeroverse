//! Exercise the rendered wall planes and the actual sightline from the primary room.
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::{
            layout::IndoorLayout,
            motion::capture_tests::{aim, capture, load, save_color_gallery, SAMPLER},
        },
        ZeroverseSceneType,
    },
};
use bevy::prelude::*;

#[test]
#[ignore = "native RGB, semantics and calibrated depth for a furnished reception alcove"]
fn adjoining_alcove_exposures_measure_both_shoulders_and_the_recessed_wall() {
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Semantic, RenderMode::Depth];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Reception,
        indoor_seed: Some(41),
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
        width: 576.,
        height: 384.,
        ssaa_factor: 2,
        playback_steps: 1,
        rotation_augmentation: false,
        render_modes: modes.clone(),
        z_depth: true,
        depth_format: DepthFormat::Linear,
        ..default()
    });
    let bay = scene.adjoining_space();
    let a = bay.alcove.unwrap();
    let mid = (a.min_x_m + a.max_x_m) * 0.5;
    let shared = scene.room_size.z * 0.5;
    let inner = Vec3::new(mid, 1.65, shared + 0.55);
    let outer = Vec3::new(scene.door_x, 1.60, shared - 1.35);
    aim(
        &mut app,
        &[(inner, inner + Vec3::Z), (outer, outer + Vec3::Z)],
        82.,
    );
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    assert_eq!(sample.indoor.as_ref().unwrap().adjoining, scene.adjoining);
    let label = SemanticLabel::Wall.color().to_linear().to_f32_array();
    let view = &sample.views[0];
    let calibration = view.calibration.as_ref().unwrap();
    let from_world = Mat4::from_cols_array_2d(&view.world_from_view).inverse();
    let semantic = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
    let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
    for (x, extent) in [
        (a.min_x_m - 0.44, bay.depth_m),
        (mid, bay.max_depth()),
        (a.max_x_m + 0.44, bay.depth_m),
    ] {
        let position = from_world.transform_point3(Vec3::new(x, 1.94, shared + extent));
        let pixel = calibration.project(position.to_array()).unwrap();
        assert!(calibration.in_image(pixel));
        let [u, v] = pixel.map(|x| x.floor() as usize);
        let i = v * calibration.image_size[0] as usize + u;
        assert_eq!(semantic[i], label, "plan x={x} at {pixel:?}");
        assert!(
            (depth[i][0] + position.z).abs() < 0.025,
            "plan x={x}, captured={}, wall={}",
            depth[i][0],
            -position.z
        );
    }
    let view = &sample.views[1];
    let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
    let rear_wall = shared + bay.max_depth() - outer.z;
    let wall_pixels = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic)
        .iter()
        .zip(depth)
        .filter(|(s, d)| **s == label && (d[0] - rear_wall).abs() < 0.025)
        .count();
    save_color_gallery(&sample, 2, &[0], "ZEROVERSE_ALCOVE_GALLERY");
    assert!(
        wall_pixels > 50,
        "recessed wall pixels through the entry: {wall_pixels}"
    );
}
