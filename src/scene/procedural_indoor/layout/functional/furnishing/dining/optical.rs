use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::{
            motion::capture_tests::{
                aim, capture, load, object_depth_errors, save_color_gallery, SAMPLER,
            },
            IndoorQuality,
        },
        ZeroverseSceneType,
    },
};
use bevy::prelude::App;

fn service_shop(
    layout: IndoorLayout,
    seed: u64,
    density: f32,
) -> (App, IndoorManifest, Vec<RenderMode>) {
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_density: density,
        indoor_human_density: 0.,
        indoor_quality: IndoorQuality::Portable,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        num_cameras: 3,
        width: 512.,
        height: 320.,
        ssaa_factor: 2,
        playback_steps: 1,
        render_modes: modes.clone(),
        z_depth: true,
        depth_format: DepthFormat::Linear,
        rotation_augmentation: false,
        headless: true,
        initialize_scene: false,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        ..default()
    });
    (app, scene, modes)
}

#[test]
#[ignore = "native service counter, barrier and return RGB, depth and semantic readback"]
fn lateral_service_line_agrees_with_optical_depth() {
    let _lock = SAMPLER.lock().unwrap();
    let (mut app, scene, modes) = service_shop(IndoorLayout::Cafeteria, 487001, 0.15);
    let station = |kind| {
        scene
            .objects
            .iter()
            .find(|o| o.kind == kind && !o.neighbor)
            .unwrap()
    };
    let counter = station(ObjectKind::ServiceCounter);
    let tray = station(ObjectKind::TrayReturn);
    let barrier = station(ObjectKind::QueueBarrier);
    assert!(counter.yaw.sin().abs() > 0.99);
    let shots = [counter, tray, barrier].map(|o| {
        let eye = Vec3::new(-0.20 * o.size.x, 1.54, o.size.z * 0.5 + 1.28);
        let tf = o.transform();
        (
            tf.transform_point(eye),
            tf.transform_point(Vec3::Y * o.size.y * 0.77),
        )
    });
    aim(&mut app, &shots, 66.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), shots.len());
    save_color_gallery(&sample, 3, &[0], "ZV_SERVICE_PNG");
    for (i, (o, label)) in [
        (counter, SemanticLabel::Counter),
        (tray, SemanticLabel::TrayReturn),
        (barrier, SemanticLabel::QueueBarrier),
    ]
    .into_iter()
    .enumerate()
    {
        let hits = object_depth_errors(&scene, o, &sample.views[i], &label);
        assert!(hits.len() >= 25, "{label:?}, {} hits", hits.len());
        let p99 = hits[hits.len() * 99 / 100];
        eprintln!("view {i} {label:?} hits {} p99 {p99} m", hits.len());
        assert!(p99 < 0.001);
    }
}

#[test]
#[ignore = "native restaurant service stock, depth and semantic readback"]
fn staff_edge_dishware_agrees_with_optical_depth() {
    let _lock = SAMPLER.lock().unwrap();
    let (mut app, scene, modes) = service_shop(IndoorLayout::Restaurant, 487014, 1.);
    let station = scene
        .objects
        .iter()
        .find(|o| o.kind == ObjectKind::ServiceCounter && !o.neighbor)
        .unwrap();
    let dish = scene
        .objects
        .iter()
        .find(|o| o.kind == ObjectKind::Dishware && o.support == Some(station.id))
        .unwrap();
    let target = dish.position + Vec3::Y * dish.size.y * 0.35;
    let shots = [
        Vec3::new(0., 0.66, 2.75),
        Vec3::new(-0.31, 0.44, 0.53),
        Vec3::new(0.11, 0.50, -0.41),
    ]
    .map(|v| (target + station.transform().rotation * v, target));
    aim(&mut app, &shots, 43.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), shots.len());
    save_color_gallery(&sample, 3, &[0], "ZV_SERVICE_DISH_PNG");
    let shape = crate::scene::procedural_indoor::objects::kitchen::dishware::object_parameters(
        dish,
        scene.generator_version,
    );
    assert!(shape.bowl.is_some() || shape.plate.is_some());
    for (i, v) in sample.views.iter().enumerate() {
        let errors = object_depth_errors(&scene, dish, v, &SemanticLabel::Dishware);
        eprintln!("dishware view {i}: {} hits", errors.len());
        if i > 0 {
            assert!(errors.len() >= 15);
            let p99 = errors[errors.len() * 99 / 100];
            eprintln!("dishware view {i} p99 {p99} m");
            assert!(p99 < 0.001);
        }
    }
}

#[test]
#[ignore = "native cafeteria drink selections at the installed scale"]
fn dispenser_keys_and_spouts_agree_with_optical_depth() {
    use crate::scene::procedural_indoor::{
        materials::{package_print::drinks, Surface},
        motion::capture_tests::labeled_depth_errors,
        objects::build_manifest_object,
    };
    let _lock = SAMPLER.lock().unwrap();
    let (mut app, scene, modes) = service_shop(IndoorLayout::Cafeteria, 487013, 1.);
    let o = scene
        .objects
        .iter()
        .find(|o| o.kind == ObjectKind::DrinkDispenser && !o.neighbor)
        .unwrap();
    let mesh = build_manifest_object(&scene, o);
    let key = &mesh.parts[&(Surface::Plastic, drinks::LABEL.to_string())];
    let frame = o.transform();
    let plaques: Vec<_> = key
        .positions
        .as_chunks::<4>()
        .0
        .iter()
        .map(|q| q.map(|v| frame.transform_point(Vec3::from(v))))
        .collect();
    assert_eq!(plaques.len(), 4);
    let center = (plaques[0][0] + plaques[3][2]) * 0.5;
    let shots = [
        Vec3::new(0., 0., 0.54),
        Vec3::new(-0.35, 0.12, 0.41),
        Vec3::new(0.18, 0.17, 0.94),
    ]
    .map(|v| (center + frame.rotation * v, center));
    aim(&mut app, &shots, 47.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), shots.len());
    save_color_gallery(&sample, 3, &[0], "ZV_DISPENSER_PNG");
    let label = SemanticLabel::from_label(o.kind.class_name())
        .unwrap()
        .color()
        .to_linear()
        .to_f32_array();
    for (i, view) in sample.views.iter().enumerate() {
        for &[a, b, c, d] in &plaques {
            let errors = labeled_depth_errors(view, &[[a, b, c], [a, c, d]], label);
            assert!(errors.len() >= 6, "key {i}: {} hits", errors.len());
            let p90 = errors[errors.len() * 9 / 10];
            assert!(p90 < 0.0005, "key {i}: {p90} m");
        }
        let faucet = SemanticLabel::from_label("faucet").unwrap();
        let spout = object_depth_errors(&scene, o, view, &faucet);
        eprintln!("dispenser {i} faucet hits {}", spout.len());
        if i == 0 {
            assert!(spout.len() >= 4 && spout[spout.len() / 2] < 0.0005);
        }
    }
}

#[test]
#[ignore = "native kitchen hood, offset outlet and calibrated depth readback"]
fn offset_flue_matches_the_installed_outlet_in_all_views() {
    use crate::scene::procedural_indoor::{
        motion::capture_tests::labeled_depth_errors, objects::public::service::hood_parameters,
    };
    let _lock = SAMPLER.lock().unwrap();
    let (mut app, scene, modes) = service_shop(IndoorLayout::Kitchen, 5217, 0.65);
    let hood = scene
        .objects
        .iter()
        .find(|o| o.kind == ObjectKind::ExtractionHood && !o.neighbor)
        .unwrap();
    let product = hood_parameters(hood);
    let (center, span) = product.chimney(hood);
    assert!(
        center.x < -0.1,
        "expected the outlet to clear the pipe on the left"
    );
    let top = product.canopy_top(hood.size.y, scene.generator_version);
    // Intersect just the flat front of the duct. An assembly re-centered on
    // the canopy would miss these pixels, even if both share the same label.
    let frame = hood.transform();
    let face = |x: f32, y: f32| frame.transform_point(center + Vec3::new(x, top + y, span.y * 0.5));
    let half = span.x * 0.5 - 0.012;
    let [a, b, c, d] = [
        face(-half, 0.07),
        face(half, 0.07),
        face(half, 0.54),
        face(-half, 0.54),
    ];
    let focus = face(0., 0.25);
    let shots = [
        Vec3::new(0., -0.34, 1.14),
        Vec3::new(-0.54, 0.07, 0.85),
        Vec3::new(0.52, -0.18, 0.98),
    ]
    .map(|v| (focus + frame.rotation * v, focus));
    aim(&mut app, &shots, 50.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), shots.len());
    save_color_gallery(&sample, 3, &[0], "ZV_HOOD_PNG");
    let label = SemanticLabel::ExtractionHood
        .color()
        .to_linear()
        .to_f32_array();
    for (i, view) in sample.views.iter().enumerate() {
        let errors = labeled_depth_errors(view, &[[a, b, c], [a, c, d]], label);
        assert!(
            errors.len() >= 50,
            "only {} duct hits in view {i}",
            errors.len()
        );
        let p99 = errors[errors.len() * 99 / 100];
        eprintln!("flue view {i} hits {} p99 {p99} m", errors.len());
        assert!(p99 < 0.001);
    }
}
