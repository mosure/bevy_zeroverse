use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, RenderMode},
    scene::{
        procedural_indoor::{
            layout::IndoorLayout,
            motion::capture_tests::{
                aim, capture, labeled_depth_errors, load, save_color_gallery, SAMPLER,
            },
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native RGB, depth and semantic attachments, including software Vulkan"]
fn furnished_projector_optics_and_cooling_match_calibrated_views() {
    let _guard = SAMPLER.lock().unwrap();
    for (seed, layout, gallery) in [
        (442003, IndoorLayout::Training, "ZV_PROJECTOR_TRAINING"),
        (442020, IndoorLayout::LectureHall, "ZV_PROJECTOR_LECTURE"),
    ] {
        let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
        let (mut app, room) = load(BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::ProceduralIndoor,
            indoor_layout: layout,
            indoor_seed: Some(seed),
            indoor_density: 0.65,
            indoor_human_density: 0.15,
            indoor_camera: Some(
                r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#.into(),
            ),
            indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
            num_cameras: 2,
            width: 512.,
            height: 400.,
            playback_steps: 1,
            render_modes: modes.clone(),
            z_depth: true,
            depth_format: DepthFormat::Linear,
            initialize_scene: false,
            rotation_augmentation: false,
            headless: true,
            editor: false,
            gizmos: false,
            keybinds: false,
            image_copiers: true,
            ..default()
        });
        let o = room
            .objects
            .iter()
            .find(|o| o.kind == ObjectKind::Projector)
            .unwrap();
        let (p, panels) = construction(o, room.generator_version);
        let panels = panels.unwrap();
        let side = if panels.cooling.left.is_some() {
            -1.
        } else {
            1.
        };
        let center = Vec3::Y * (p.foot + p.body.y * 0.52);
        let tf = o.transform();
        let shots = [
            Vec3::new(side * 0.35, 0.28, 1.),
            Vec3::new(side, 0.20, 0.13),
        ]
        .map(|n| {
            (
                tf.transform_point(center + n.normalize() * o.size.max_element() * 1.63),
                tf.transform_point(center),
            )
        });
        aim(&mut app, &shots, 48.);
        let sample = capture(&mut app, vec![], modes);
        assert_eq!(sample.views.len(), 2);
        save_color_gallery(&sample, 2, &[0], gallery);
        let mesh = build_object_at_version(o, None, room.generator_version);
        let triangles = mesh
            .parts
            .values()
            .flat_map(|g| {
                g.indices.as_chunks::<3>().0.iter().map(|ids| {
                    ids.map(|i| tf.transform_point(Vec3::from_array(g.positions[i as usize])))
                })
            })
            .collect::<Vec<_>>();
        for (i, view) in sample.views.iter().enumerate() {
            let errors = labeled_depth_errors(
                view,
                &triangles,
                SemanticLabel::Projector.color().to_linear().to_f32_array(),
            );
            assert!(
                errors.len() >= 70,
                "seed {seed}, camera {i}, matches {}",
                errors.len()
            );
            let p95 = errors[errors.len() * 95 / 100];
            eprintln!(
                "projector RGB seed={seed} camera={i} depth_samples={} p95_mm={:.3}",
                errors.len(),
                p95 * 1000.
            );
            assert!(p95 < 0.0025, "seed {seed}, camera {i}, p95 {p95}");
        }
        // Rays through individual slots must reach the recessed return in the
        // side view. A generally correct silhouette would also pass the p95 check.
        let view = &sample.views[1];
        let k = view.calibration.as_ref().unwrap();
        let world = Mat4::from_cols_array_2d(&view.world_from_view);
        let local = tf.to_matrix().inverse() * world;
        let camera = local.inverse();
        let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
        let semantic = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
        let label = SemanticLabel::Projector.color().to_linear().to_f32_array();
        let mut hits = 0;
        let mut tested = 0;
        for (face, inset) in panels
            .cooling
            .probes()
            .filter(|(q, _)| q.x.signum() == side)
        {
            let back = face - Vec3::X * side * inset;
            let pixel = k.project(camera.transform_point3(back).to_array()).unwrap();
            assert!(k.in_image(pixel));
            let [x, y] = pixel.map(|v| v.floor() as usize);
            let index = y * k.image_size[0] as usize + x;
            let point = local.transform_point3(Vec3::from_array(
                k.unproject([x as f32 + 0.5, y as f32 + 0.5], depth[index][0])
                    .unwrap(),
            ));
            tested += 1;
            if semantic[index] == label && (point.x - back.x).abs() < inset * 0.22 {
                hits += 1;
            }
        }
        assert!(
            hits >= 2 && hits * 2 >= tested,
            "seed {seed}, {hits}/{tested} slot centers reached backing"
        );
        eprintln!("seed {seed} calibrated recessed centers {hits}/{tested}");
    }
}
