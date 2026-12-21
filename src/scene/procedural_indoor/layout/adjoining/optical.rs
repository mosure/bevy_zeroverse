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

#[test]
#[ignore = "native RGB, semantics and depth across the shared doorway"]
fn panels_and_plaster_share_the_rear_wall_in_both_exposures() {
    use crate::scene::procedural_indoor::{layout::AdjoiningPanels, materials::art::mural::Mural};
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Semantic, RenderMode::Depth];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Mixed,
        indoor_seed: Some(7201972),
        indoor_density: 0.65,
        indoor_human_density: 0.45,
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
    let outline = bay.footprint(scene.room_size);
    let run = AdjoiningPanels::sample(&scene, &outline).unwrap();
    let artwork = Mural::placements(&scene)[1].unwrap();
    let stock = run.at(artwork.edge, &outline).unwrap();
    assert_eq!(stock.height_m, artwork.bottom);
    let shared = scene.room_size.z * 0.5;
    let eye = |offset| Vec3::new(scene.door_x, 1.55, shared + offset);
    let target = eye(bay.depth_m);
    aim(&mut app, &[(eye(-1.24), target), (eye(1.04), target)], 60.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    let wall = SemanticLabel::Wall.color().to_linear().to_f32_array();
    let mut visible = [[false; 2]; 2];
    let mut shared_hits = [0; 2];
    // Project the same physical points on the cladding and on the
    // plaster. Require support on both sides of the shared opening.
    for dx in -8..=8 {
        for y in 0..16 {
            let point = Vec3::new(
                scene.door_x + dx as f32 * 0.146,
                0.46 + 0.15 * y as f32,
                target.z,
            );
            let field = usize::from(point.y > artwork.bottom);
            let mut matched = true;
            for (index, view) in sample.views.iter().enumerate() {
                let calibration = view.calibration.as_ref().unwrap();
                let local = Mat4::from_cols_array_2d(&view.world_from_view)
                    .inverse()
                    .transform_point3(point);
                let pixel = calibration.project(local.to_array()).unwrap();
                assert!(calibration.in_image(pixel));
                let [x, y] = pixel.map(|p| p.floor() as usize);
                let j = y * calibration.image_size[0] as usize + x;
                let class = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic)[j];
                let z = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth)[j][0];
                if (z + local.z).abs() > 0.03 {
                    matched = false;
                    continue;
                }
                assert_eq!(class, wall);
                let max = if field == 0 { stock.joint_depth_m } else { 0. };
                assert!((-0.003..=max + 0.003).contains(&(z + local.z)));
                let rgb = bytemuck::cast_slice::<u8, [f32; 4]>(&view.color)[j];
                assert!(rgb.iter().all(|v| v.is_finite()));
                visible[index][field] |= rgb[..3].iter().any(|&v| v > 0.005);
            }
            shared_hits[field] += usize::from(matched);
        }
    }
    save_color_gallery(&sample, 2, &[0], "ZEROVERSE_ADJOINING_PNG");
    eprintln!("shared wall points {shared_hits:?}");
    assert_eq!(visible, [[true; 2]; 2]);
    assert!(shared_hits.into_iter().all(|n| n > 60));
}
