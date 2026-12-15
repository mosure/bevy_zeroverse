//! Capture a furnished changing room through the ordinary lossless sampler.
use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::motion::capture_tests::{aim, capture, load, SAMPLER},
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native full-room optical capture, supports software Vulkan"]
fn washbasin_capture_aligns_the_bowl_and_fittings_in_three_views() {
    capture_installed(
        IndoorLayout::LockerRoom,
        622,
        0.65,
        1,
        "ZEROVERSE_WASHBASIN_PNG",
    );
}

#[test]
#[ignore = "native full-room optical capture, supports software Vulkan"]
fn washbasin_capture_aligns_a_double_trough_in_a_working_room() {
    capture_installed(
        IndoorLayout::Studio,
        614,
        0.92,
        2,
        "ZEROVERSE_WASHTROUGH_PNG",
    );
}

fn capture_installed(
    layout: IndoorLayout,
    seed: u64,
    density: f32,
    expected_taps: usize,
    output_env: &str,
) {
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Depth,
        RenderMode::Normal,
        RenderMode::Position,
        RenderMode::Semantic,
        RenderMode::CoVisibility,
    ];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_density: density,
        indoor_human_density: 0.,
        num_cameras: 3,
        playback_steps: 1,
        width: 320.,
        height: 320.,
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
    let o = room
        .objects
        .iter()
        .find(|o| o.kind == ObjectKind::HandwashBasin)
        .unwrap();
    let p = Washbasin::for_object(o);
    assert_eq!(p.taps, expected_taps);
    let tf = o.transform();
    let focus = Vec3::new(0., p.deck_m - p.depth_m * 0.43, 0.);
    let distance = (o.size.x * 0.93).max(0.72);
    let shots = [
        (Vec3::new(0.13, p.deck_m + 0.69, distance), focus),
        (Vec3::new(-0.50, p.deck_m + 0.40, distance * 0.86), focus),
        (
            Vec3::new(0.31, 0.065, distance),
            Vec3::new(0., p.deck_m * 0.50, 0.),
        ),
    ]
    .map(|(eye, at)| (tf.transform_point(eye), tf.transform_point(at)));
    aim(&mut app, &shots, 55.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 3);
    let fixture = build_object(o);
    let [lo, hi] = sample.aabb.map(Vec3::from_array);
    let rgba = bytemuck::cast_slice::<u8, [f32; 4]>;
    let mut image = image::RgbImage::new(960, 320);
    let classes = [
        SemanticLabel::Sink,
        SemanticLabel::Faucet,
        SemanticLabel::SoapDispenser,
    ];
    let palette = classes.map(|c| c.color().to_linear().to_f32_array());
    for (camera, view) in sample.views.iter().enumerate() {
        for (i, color) in rgba(&view.color).iter().enumerate() {
            assert!(color.iter().all(|v| v.is_finite()));
            image.put_pixel(
                320 * camera as u32 + i as u32 % 320,
                i as u32 / 320,
                image::Rgb(std::array::from_fn(|k| {
                    (crate::render::color::linear_to_srgb(color[k]).clamp(0., 1.) * 255.).round()
                        as u8
                })),
            );
        }
    }
    if let Some(path) = std::env::var_os(output_env) {
        image.save(path).unwrap();
    }
    for (camera, view) in sample.views.iter().enumerate() {
        let world = Mat4::from_cols_array_2d(&view.world_from_view);
        let view_from_world = world.inverse();
        let eye = tf.rotation.inverse() * (world.w_axis.truncate() - tf.translation);
        let cal = view.calibration.as_ref().unwrap();
        let (labels, positions, depths, normals, covis) = (
            rgba(&view.semantic),
            rgba(&view.position),
            rgba(&view.depth),
            rgba(&view.normal),
            rgba(&view.co_visibility),
        );
        let mut counts = [0usize; 3];
        let mut shared = 0;
        let mut interior = 0;
        let mut under = 0;
        let mut predicted = 0;
        let mut matched = 0;
        for (i, label) in labels.iter().enumerate() {
            let pixel = Vec2::new((i % 320) as f32 + 0.5, (i / 320) as f32 + 0.5);
            // Check independently traced central rays on a fixed pixel lattice. Pixels
            // which hit a different object in front are valid occlusions.
            let point = lo + (hi - lo) * Vec3::from_slice(&positions[i][..3]);
            let in_view = view_from_world.transform_point3(point);
            if i % 320 % 11 == 5 && i / 320 % 11 == 5 {
                let camera_ray = Vec3::from_array(cal.unproject(pixel.to_array(), 1.).unwrap());
                let ray = tf.rotation.inverse() * world.transform_vector3(camera_ray);
                if let Some((t, expected)) = hit(&fixture, eye, ray) {
                    let expected_z = -camera_ray.z * t;
                    if positions[i][3] > 0. && depths[i][0] + 0.007 >= expected_z {
                        predicted += 1;
                        let class = SemanticLabel::from_label(expected)
                            .unwrap()
                            .color()
                            .to_linear()
                            .to_f32_array();
                        if (depths[i][0] - expected_z).abs() < 0.007 && *label == class {
                            matched += 1;
                        }
                    }
                }
            }
            let Some(k) = palette.iter().position(|class| class == label) else {
                continue;
            };
            let local = tf.rotation.inverse() * (point - tf.translation);
            if local.x.abs() > o.size.x * 0.5 + 0.004
                || local.z.abs() > o.size.z * 0.5 + 0.004
                || local.y < -0.004
                || local.y > o.size.y + 0.004
            {
                continue;
            }
            assert_eq!(positions[i][3], 1.);
            assert!((Vec2::from(cal.project(in_view.to_array()).unwrap()) - pixel).length() < 1.1);
            assert!(
                (depths[i][0] + in_view.z).abs() < 0.004
                    && normals[i].iter().all(|n| n.is_finite())
            );
            counts[k] += 1;
            if (covis[i][0] as u32 & (0b111 ^ (1 << camera))) != 0 {
                shared += 1;
            }
            if k == 0
                && local.y < p.deck_m - p.depth_m * 0.52
                && local.y >= p.deck_m - p.depth_m - 0.003
                && local.z.abs() < o.size.z * 0.23
            {
                interior += 1;
            }
            if k == 0 && local.y < p.deck_m - p.depth_m - 0.03 {
                under += 1;
            }
        }
        eprintln!("{layout:?} room {} {:?} {:?}, camera {camera}: {counts:?} sink/tap/soap pixels, {interior} recessed, {under} below shell, {shared} shared, {matched}/{predicted} traced depth+class",room.seed,p.form,p.control);
        assert!(
            counts[0] > 1100 && shared > 100 && predicted > 15 && matched * 100 >= predicted * 94
        );
        if camera < 2 {
            assert!(counts[1] > 65 && interior > 75);
        } else {
            assert!(under > 75);
        }
    }
}
