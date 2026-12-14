use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::{
            materials::{package_print::tickets, Surface},
            motion::capture_tests::{
                aim, capture, labeled_depth_errors, load, object_depth_errors, save_color_gallery,
                SAMPLER,
            },
            objects::build_manifest_object,
            IndoorQuality,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native sales aisle and service side RGB, depth and semantic readback"]
fn shoppers_see_stock_and_the_service_side_occludes_it() {
    let _lock = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::GroceryStore,
        indoor_seed: Some(486001),
        indoor_density: 0.45,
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
    let rack = scene
        .objects
        .iter()
        .find(|o| {
            geometry::retail::dry_gondola(o)
                && o.variant & geometry::retail::SINGLE_BROWSING_FACE != 0
        })
        .unwrap();
    let p = |x, y, z| rack.transform().transform_point(Vec3::new(x, y, z));
    let hw = rack.size.x * 0.5;
    let half = rack.size.z * 0.5;
    let height = rack.size.y * 0.52;
    let shots = [
        (p(0., 1.37, half + 0.91), p(0., height, 0.)),
        (
            p(0.16 * hw, 1.37, -half - 0.44),
            p(0., height + 0.22, -half),
        ),
        (
            p(-hw * 1.03, 1.48, half + 0.68),
            p(-hw * 0.40, height, half - 0.21),
        ),
    ];
    aim(&mut app, &shots, 67.);
    let sample = capture(&mut app, vec![], modes.clone());
    assert_eq!(sample.views.len(), shots.len());
    save_color_gallery(&sample, shots.len(), &[0], "ZV_GROCERY_PNG");
    let fixture = SemanticLabel::RetailFixture
        .color()
        .to_linear()
        .to_f32_array();
    let labels: &[[f32; 4]] = bytemuck::cast_slice(&sample.views[1].semantic);
    // The central patch must be a closed back, even where the other side
    // of the rack carries a run of opaque bottles or cartons.
    for y in 100..220 {
        assert!(labels[512 * y + 168..512 * y + 344]
            .iter()
            .all(|&p| p == fixture));
    }
    for (i, label) in [
        (0, SemanticLabel::DrinkContainer),
        (1, SemanticLabel::RetailFixture),
        (2, SemanticLabel::Food),
    ] {
        let hits = object_depth_errors(&scene, rack, &sample.views[i], &label);
        assert!(hits.len() >= 40, "{i} {label:?}, {} hits", hits.len());
        let p99 = hits[hits.len() * 99 / 100];
        eprintln!("view {i} {label:?} hits {} p99 {p99} m", hits.len());
        assert!(p99 < 0.001);
    }

    let island = scene
        .objects
        .iter()
        .find(|o| {
            tickets::used(o, scene.generator_version)
                && o.variant & geometry::retail::SINGLE_BROWSING_FACE == 0
        })
        .unwrap();
    let mesh = build_manifest_object(&scene, island);
    let sheet = &mesh.parts[&(Surface::Paper, tickets::LABEL.to_string())];
    let frame = island.transform();
    let center = |quad: &[[f32; 3]; 4]| (Vec3::from(quad[0]) + Vec3::from(quad[2])) * 0.5;
    let shots = [
        Vec3::new(0., 0., 0.30),
        Vec3::new(0., 0., -0.31),
        Vec3::new(-0.23, 0.14, 0.49),
    ]
    .map(|offset| {
        let score = |v: &Vec3| v.x.abs() + 1.3 * (v.y - island.size.y * 0.52).abs();
        let target = sheet
            .positions
            .as_chunks::<4>()
            .0
            .iter()
            .map(center)
            .filter(|v| v.z * offset.z > 0.)
            .min_by(|a, b| score(a).total_cmp(&score(b)))
            .unwrap();
        (
            frame.transform_point(target + offset),
            frame.transform_point(target),
        )
    });
    aim(&mut app, &shots, 37.);
    let cards = capture(&mut app, vec![], modes);
    assert_eq!(cards.views.len(), shots.len());
    save_color_gallery(&cards, shots.len(), &[0], "ZV_PRICES_PNG");
    for (i, view) in cards.views.iter().enumerate() {
        // The shelf and its tickets are the same semantic class. Intersect
        // only the camera-facing ticket interiors, away from the board lip.
        let side = if i == 1 { -1. } else { 1. };
        let faces: Vec<_> = sheet
            .positions
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|q| q[0][2] * side > 0.)
            .flat_map(|q| {
                let c = center(q);
                let [a, b, c, d] = q.map(|v| frame.transform_point(c.lerp(Vec3::from(v), 0.86)));
                [[a, b, c], [a, c, d]]
            })
            .collect();
        let hits = labeled_depth_errors(view, &faces, fixture);
        assert!(hits.len() >= 18, "price card {i}, {} hits", hits.len());
        let p95 = hits[hits.len() * 95 / 100];
        eprintln!("price card {i} hits {} p95 {p95} m", hits.len());
        assert!(p95 < 0.0005);
        // Prove ink survives atlas sampling and resolve on both sides.
        let rgb: &[[f32; 4]] = bytemuck::cast_slice(&view.color);
        let mut green: Vec<_> = rgb
            .as_chunks::<512>()
            .0
            .iter()
            .skip(154)
            .take(12)
            .flat_map(|row| row[238..274].iter().map(|p| p[1]))
            .collect();
        green.sort_by(f32::total_cmp);
        assert!(green[green.len() * 9 / 10] > 1.2 * green[green.len() / 10]);
    }
}
