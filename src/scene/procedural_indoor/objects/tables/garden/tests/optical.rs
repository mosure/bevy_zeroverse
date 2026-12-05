//! Full-room software/hardware Vulkan fixture through the native lossless sampler.
use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::motion::capture_tests::{aim, capture, load, SAMPLER},
        ZeroverseSceneType,
    },
};

fn occupied(s: &IndoorManifest, table: &IndoorObject) -> bool {
    table.kind == ObjectKind::Table
        && table.variant == VARIANT
        && s.humans.iter().any(|h| {
            h.waiting_seat().is_some()
                && h.chair
                    .is_some_and(|id| s.objects[id].interaction_target == Some(table.id))
        })
}

fn viewpoints(s: &IndoorManifest, table: &IndoorObject) -> Option<[(Vec3, Vec3); 3]> {
    use crate::scene::procedural_indoor::layout::segment_hits_box;
    let tf = table.transform();
    let middle = tf.rotation.inverse() * -table.position;
    let towards_garden = middle.z.atan2(middle.x);
    let structure = s.camera_obstacles();
    let mut shots = [(Vec3::ZERO, Vec3::ZERO); 3];
    for (i, (radius, height, focus, offset)) in [
        (3.6, 1.67, 0.66, -0.55),
        (2.75, 2.05, 0.55, 0.66),
        (2.75, 0.91, 0.47, -0.91),
    ]
    .into_iter()
    .enumerate()
    {
        let target = tf.transform_point(Vec3::Y * focus);
        let eye = (0_usize..17).find_map(|step| {
            let side = if step % 2 == 1 { 1. } else { -1. };
            let angle = towards_garden + offset + side * step.div_ceil(2) as f32 * 0.34;
            let eye = tf.transform_point(Vec3::new(
                radius * angle.cos(),
                height,
                radius * angle.sin(),
            ));
            (s.camera_clear(eye)
                && s.camera_view_clear(eye, target)
                && !structure
                    .iter()
                    .any(|&(lo, hi)| segment_hits_box(eye, target, lo, hi))
                && s.objects
                    .iter()
                    .filter(|o| {
                        !o.neighbor
                            && o.solid
                            && o.id != table.id
                            && o.interaction_target != Some(table.id)
                    })
                    .all(|o| {
                        let (lo, hi) = o.bounds();
                        !segment_hits_box(eye, target, lo, hi)
                    }))
            .then_some(eye)
        })?;
        shots[i] = (eye, target);
    }
    Some(shots)
}

#[test]
#[ignore = "native lossless three-view capture"]
fn garden_dining_capture_shows_separate_surfaces_and_calibrated_depth() {
    let _guard = SAMPLER.lock().unwrap();
    // This furnished seed has a grounded visitor on the steel-runner bench.
    let seed = 631;
    let modes = vec![
        RenderMode::Color,
        RenderMode::Semantic,
        RenderMode::Depth,
        RenderMode::Position,
        RenderMode::Normal,
        RenderMode::CoVisibility,
    ];
    let (mut app, s) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Courtyard,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.85,
        num_cameras: 3,
        playback_steps: 1,
        width: 384.,
        height: 384.,
        depth_format: DepthFormat::Linear,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        render_modes: modes.clone(),
        ..default()
    });
    let (table, shots) = s
        .objects
        .iter()
        .filter(|o| occupied(&s, o))
        .find_map(|o| viewpoints(&s, o).map(|shots| (o, shots)))
        .unwrap();
    let rot = table.transform();
    aim(&mut app, &shots, 57.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 3);
    let classes = [SemanticLabel::Table, SemanticLabel::Bench]
        .map(|class| class.color().to_linear().to_f32_array());
    let rgba = bytemuck::cast_slice::<u8, [f32; 4]>;
    let [lo, hi] = sample.aabb.map(Vec3::from_array);
    let mut review = image::RgbImage::new(384 * 3, 384);
    let mut valid = [[0; 2]; 3];
    let mut shared = 0;
    let mut person_pixels = 0;
    let person = SemanticLabel::Person.color().to_linear().to_f32_array();
    for (v, view) in sample.views.iter().enumerate() {
        let local_from_world = Mat4::from_cols_array_2d(&view.world_from_view).inverse();
        let cal = view.calibration.as_ref().unwrap();
        let pos = rgba(&view.position);
        let depth = rgba(&view.depth);
        let normal = rgba(&view.normal);
        for (i, color) in rgba(&view.color).iter().enumerate() {
            assert!(color.iter().all(|v| v.is_finite()));
            review.put_pixel(
                v as u32 * 384 + (i % 384) as u32,
                (i / 384) as u32,
                image::Rgb(std::array::from_fn(|k| {
                    (crate::render::color::linear_to_srgb(color[k]).clamp(0., 1.) * 255.).round()
                        as u8
                })),
            );
        }
        let covis = rgba(&view.co_visibility);
        for (i, label) in rgba(&view.semantic).iter().enumerate() {
            person_pixels += usize::from(*label == person);
            let Some(k) = classes.iter().position(|c| c == label) else {
                continue;
            };
            let world = lo + (hi - lo) * Vec3::from_slice(&pos[i][..3]);
            let relative = rot.rotation.inverse() * (world - rot.translation);
            if relative.x.abs() > table.size.x * 0.55
                || relative.z.abs() > 1.23
                || relative.y < -0.005
                || relative.y > table.size.y + 0.005
            {
                continue;
            }
            assert_eq!(pos[i][3], 1.);
            let local = local_from_world.transform_point3(world);
            assert!((depth[i][0] + local.z).abs() < 0.004);
            let pixel = Vec2::new((i % 384) as f32 + 0.5, (i / 384) as f32 + 0.5);
            assert!(Vec2::from(cal.project(local.to_array()).unwrap()).distance(pixel) < 1.05);
            assert!(normal[i].iter().all(|v| v.is_finite()));
            if covis[i][0] > 0.5 {
                shared += 1;
            }
            valid[v][k] += 1;
        }
    }
    if let Some(path) = std::env::var_os("ZEROVERSE_GARDEN_PNG") {
        review.save(path).unwrap();
    }
    eprintln!("courtyard seed {seed}, calibrated table/bench pixels {valid:?}, {shared} shared");
    assert!(valid.iter().all(|counts| counts.iter().all(|&n| n > 350)));
    assert!(shared > 200 && person_pixels > 500);
}
