//! Two junctions that ran into glass in generator 406, measured from the other side of the wall.
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, glass::AnnotationGlass, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::{
            architecture::interior_glazing::{partition_height, shared_facade},
            envelope::construction::SHARED_WALL_THICKNESS_M,
            layout::IndoorLayout,
            motion::capture_tests::{aim, capture, load, save_color_gallery, SAMPLER},
        },
        ZeroverseSceneType,
    },
};
use bevy::prelude::*;

fn rgba(data: &[u8]) -> &[[f32; 4]] {
    bytemuck::cast_slice(data)
}

#[test]
#[ignore = "native lossless RGB, position, semantics and depth at two perimeter wall junctions"]
fn reception_junctions_render_as_solid_wall_beside_their_fitted_glazing() {
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Semantic,
        RenderMode::Position,
        RenderMode::Depth,
    ];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Reception,
        indoor_seed: Some(23),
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
        height: 384.,
        ssaa_factor: 2,
        playback_steps: 1,
        rotation_augmentation: false,
        annotation_glass: AnnotationGlass::Surface,
        render_modes: modes.clone(),
        z_depth: true,
        depth_format: DepthFormat::Linear,
        ..default()
    });
    let envelope = scene.envelope.as_ref().unwrap();
    let shared = (0..envelope.footprint.len())
        .find(|&i| envelope.shared_edge(i, scene.room_size))
        .unwrap();
    let outside = envelope
        .walls
        .iter()
        .find(|w| envelope.footprint[w.edge].distance(Vec2::new(-6.029, 2.789)) < 0.01)
        .unwrap();
    let glazing = shared_facade(&scene, partition_height(&scene));
    let cases = [
        (
            shared,
            Vec2::new(-0.5344, scene.room_size.z * 0.5),
            &glazing,
            SHARED_WALL_THICKNESS_M,
        ),
        (
            outside.edge,
            Vec2::new(-5.97274, 1.80083),
            outside.facade.as_ref().unwrap(),
            envelope.wall_thickness(),
        ),
    ];
    let shots = cases.map(|(edge, at, _, _)| {
        let inward = envelope.wall_transform(edge).rotation * Vec3::Z;
        let target = Vec3::new(at.x, 1.68, at.y);
        (target - 1.6 * inward, target)
    });
    aim(&mut app, &shots, 70.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "ZEROVERSE_JUNCTION_GALLERY");
    let [lo, hi] = sample.aabb.map(Vec3::from_array);
    for ((edge, at, facade, thickness), view) in cases.into_iter().zip(&sample.views) {
        let tf = envelope.wall_transform(edge).to_matrix().inverse();
        let junction_x = tf.transform_point3(Vec3::new(at.x, 0., at.y)).x;
        let glass: Vec<_> = facade
            .openings
            .iter()
            .flat_map(|o| facade.pane_rectangles(o))
            .collect();
        let eye = Mat4::from_cols_array_2d(&view.world_from_view).inverse();
        let wall_color = SemanticLabel::Wall.color().to_linear().to_f32_array();
        let glass_color = SemanticLabel::Window.color().to_linear().to_f32_array();
        let mut wall_hits = 0;
        let mut pane_hits = 0;
        for ((position, semantic), depth) in rgba(&view.position)
            .iter()
            .zip(rgba(&view.semantic))
            .zip(rgba(&view.depth))
        {
            if position[3] != 1. {
                continue;
            }
            let world = lo + (hi - lo) * Vec3::new(position[0], position[1], position[2]);
            let p = tf.transform_point3(world);
            if !(1.41..1.92).contains(&p.y) || (p.x - junction_x).abs() > 1.4 {
                continue;
            }
            if *semantic == wall_color
                && (p.x - junction_x).abs() < 0.07
                && (p.z + thickness).abs() < 0.003
            {
                wall_hits += 1;
            } else if *semantic == glass_color
                && p.z < 0.02
                && p.z > -thickness - 0.02
                && glass.iter().any(|(lo, hi)| {
                    p.xy().cmpgt(*lo + 0.025).all() && p.xy().cmplt(*hi - 0.025).all()
                })
            {
                pane_hits += 1;
            } else {
                continue;
            }
            assert!((depth[0] + eye.transform_point3(world).z).abs() < 0.002);
        }
        eprintln!("edge {edge}: {wall_hits} wall, {pane_hits} pane pixels");
        assert!(
            wall_hits > 100 && pane_hits > 100,
            "edge {edge}: {wall_hits} wall, {pane_hits} pane pixels"
        );
    }
}
