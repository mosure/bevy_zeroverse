use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, RenderMode},
    scene::{
        procedural_indoor::{
            layout::{IndoorLayout, IndoorManifest},
            motion::capture_tests::{aim, capture, load, save_color_gallery, SAMPLER},
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native furnished-room RGB, semantic and metric depth capture"]
fn mounted_extinguisher_aligns_in_oblique_and_context_views() {
    let _guard = SAMPLER.lock().unwrap();
    let layout = if std::env::var_os("EXT_HALLWAY").is_some() {
        IndoorLayout::Hallway
    } else {
        IndoorLayout::Workshop
    };
    let first = std::env::var("EXT_START")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7100u64);
    let compact = std::env::var_os("EXT_COMPACT").is_some();
    let seed = (first..first + 96)
        .find(|&s| {
            IndoorManifest::generate_with_humans(s, layout, 0.65, 0, 0.).is_ok_and(|room| {
                room.objects.iter().any(|o| {
                    o.kind == ObjectKind::FireExtinguisher
                        && (!compact
                            || !Stock::of(o).has_hose && room.entry_wall_attachment_clear(o))
                })
            })
        })
        .unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Semantic, RenderMode::Depth];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        num_cameras: 2,
        playback_steps: 1,
        width: 512.,
        height: 320.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        initialize_scene: false,
        rotation_augmentation: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        z_depth: true,
        depth_format: DepthFormat::Linear,
        render_modes: modes.clone(),
        ..default()
    });
    let o = room
        .objects
        .iter()
        .find(|o| o.kind == ObjectKind::FireExtinguisher)
        .unwrap();
    let tf = o.transform();
    let mesh = build_object(o);
    let print = &mesh.parts[&(Surface::PrintedPaper, PRINT.into())];
    let center = print
        .positions
        .iter()
        .map(|p| Vec3::from_array(*p))
        .sum::<Vec3>()
        / print.positions.len() as f32;
    // Both views aim at the center of the wrap from different sides of the aisle.
    let shots = [
        (Vec3::new(-0.33, 0.68, 1.72), center + Vec3::Y * 0.04),
        (Vec3::new(0.19, center.y + 0.11, 0.67), center),
    ]
    .map(|(eye, at)| (tf.transform_point(eye), tf.transform_point(at)));
    aim(&mut app, &shots, 60.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "EXT_CAPTURE");
    let label = SemanticLabel::FireExtinguisher
        .color()
        .to_linear()
        .to_f32_array();
    for (index, v) in sample.views.iter().enumerate() {
        let sem = bytemuck::cast_slice::<u8, [f32; 4]>(&v.semantic);
        let rgb = bytemuck::cast_slice::<u8, [f32; 4]>(&v.color);
        let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&v.depth);
        let k = v.calibration.as_ref().unwrap();
        let world = Mat4::from_cols_array_2d(&v.world_from_view);
        let mut pixels = 0;
        let mut peak = 0_f32;
        for (i, _) in sem.iter().enumerate().filter(|(_, p)| **p == label) {
            assert!(
                rgb[i].iter().all(|v| v.is_finite()) && depth[i][0] > 0. && depth[i][0].is_finite()
            );
            pixels += 1;
            peak = peak.max(rgb[i][0]);
        }
        assert!(
            pixels > 280 && peak > 0.015,
            "seed={seed} view={index} pixels={pixels} peak={peak}"
        );
        let uv = k
            .project(
                world
                    .inverse()
                    .transform_point3(tf.transform_point(center))
                    .to_array(),
            )
            .unwrap();
        let [x, y] = uv.map(|v| v.floor() as usize);
        let i = y * k.image_size[0] as usize + x;
        assert_eq!(sem[i], label, "label center is occluded in view {index}");
        let local_hit = tf.compute_affine().inverse().transform_point3(
            world.transform_point3(Vec3::from_array(
                k.unproject([x as f32 + 0.5, y as f32 + 0.5], depth[i][0])
                    .unwrap(),
            )),
        );
        let eye = tf
            .compute_affine()
            .inverse()
            .transform_point3(world.w_axis.truncate());
        let dir = (local_hit - eye).normalize();
        let expected = print
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .filter_map(|tri| {
                crate::scene::procedural_indoor::envelope::ray_triangle(
                    eye,
                    dir,
                    tri.map(|i| Vec3::from_array(print.positions[i as usize])),
                )
            })
            .min_by(f32::total_cmp)
            .unwrap();
        assert!(
            (eye.distance(local_hit) - expected).abs() < 0.008,
            "metric depth missed the printed shell"
        );
        eprintln!("extinguisher capture {layout:?} seed={seed} camera={index} pixels={pixels} height={:.3} hose={} depth_error_mm={:.2}",o.size.y,Stock::of(o).has_hose,1000.*(eye.distance(local_hit)-expected).abs());
    }
}
