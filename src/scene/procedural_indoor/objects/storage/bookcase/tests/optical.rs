//! Normal headless room renderer, fixed inspection cameras on the fitted shelves.
use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, RenderMode},
    scene::{
        procedural_indoor::{
            layout::{IndoorLayout, IndoorManifest},
            motion::capture_tests::{
                aim, capture, labeled_depth_errors, load, save_color_gallery,
                visible_labeled_depth_errors, SAMPLER,
            },
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native calibrated color, depth and semantic capture"]
fn a_shared_shelf_and_bound_files_align_in_coworking_views() {
    inspect(
        467024,
        IndoorLayout::Mixed,
        0.32,
        0.,
        10,
        Vec3::new(0.20, 0.95, 0.12),
        "ZV_COWORKING_FILES",
    );
}

#[test]
#[ignore = "native calibrated color, depth and semantic capture"]
fn an_open_cabinet_and_mixed_shelf_align_in_the_breakroom() {
    inspect(
        467075,
        IndoorLayout::Mixed,
        0.90,
        0.85,
        7,
        Vec3::new(-0.39, 0.44, 0.12),
        "ZV_OPEN_CABINET",
    );
}

#[test]
#[ignore = "native calibrated color, depth and semantic capture"]
fn a_wall_case_in_an_occupied_training_room_has_visible_shelf_contents() {
    inspect(
        467234,
        IndoorLayout::Training,
        0.65,
        0.6,
        35,
        Vec3::new(0.37, 0.19, 0.025),
        "ZV_TRAINING_STORAGE",
    );
}

fn inspect(
    seed: u64,
    layout: IndoorLayout,
    density: f32,
    people: f32,
    id: usize,
    detail: Vec3,
    output: &str,
) {
    let _session = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, room) = load_shelf(seed, layout, density, people, 3, &modes);
    let o = &room.objects[id];
    assert!(matches!(o.kind, ObjectKind::Bookcase | ObjectKind::Cabinet) && !o.neighbor);
    let tf = o.transform();
    let center = Vec3::new(0., o.size.y * 0.5, o.size.z * 0.32);
    let shots = [
        (center + Vec3::new(0.12, 0.16, o.size.y * 1.10), center),
        (detail + Vec3::new(-0.105, 0.048, 0.46), detail),
        (detail + Vec3::new(0.23, -0.04, 0.64), detail),
    ]
    .map(|(a, b)| (tf.transform_point(a), tf.transform_point(b)));
    aim(&mut app, &shots, 54.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 3);
    save_color_gallery(&sample, 3, &[0], output);
    let mesh = build_manifest_object(&room, o);
    let mut files = Assembly::default();
    if o.kind == ObjectKind::Bookcase {
        let p = parameters_at(o, room.generator_version);
        let mut inv = contents::Inventory::new(o, &p, room.generator_version);
        for (i, bay) in p.bays.iter().enumerate() {
            for level in 0..bay.levels.len() - 1 {
                for item in inv.shelf(i, level).iter().filter(|v| v.file.is_some()) {
                    contents::build(&mut files, o, item, room.generator_version);
                }
            }
        }
    }
    for (part, kind, folders) in [
        (&mesh, o.kind, false),
        (&mesh, ObjectKind::Books, false),
        (&files, ObjectKind::Books, true),
    ] {
        if folders && o.kind != ObjectKind::Bookcase {
            continue;
        }
        let name = kind.class_name();
        let label = SemanticLabel::from_label(name)
            .unwrap()
            .color()
            .to_linear()
            .to_f32_array();
        let triangles = surfaces(part, tf, name, |_| true);
        for (index, view) in sample.views.iter().enumerate() {
            let errors = labeled_depth_errors(view, &triangles, label);
            let n = errors.len();
            if folders {
                // An intervening volume of the same class can obscure a
                // subset of these rays. Count confirmed file hits directly.
                let hits = errors.partition_point(|&e| e < 0.0001);
                eprintln!("seed={seed} view={index} file hits={hits}/{n}");
                assert!(hits > 20);
            } else {
                assert!(n >= 20, "seed={seed} view={index} {name} matched={n}");
                let p95 = errors[n * 19 / 20];
                eprintln!("seed={seed} view={index} {name} hits={n} p95={p95}");
                assert!(p95 < 0.001);
            }
        }
    }
}

fn load_shelf(
    seed: u64,
    layout: IndoorLayout,
    density: f32,
    people: f32,
    count: usize,
    modes: &[RenderMode],
) -> (App, IndoorManifest) {
    load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_density: density,
        indoor_human_density: people,
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        rotation_augmentation: false,
        z_depth: true,
        depth_format: DepthFormat::Linear,
        num_cameras: count,
        playback_steps: 1,
        ssaa_factor: 2,
        width: 512.,
        height: 384.,
        render_modes: modes.to_vec(),
        ..default()
    })
}

#[test]
#[ignore = "native calibrated color, depth and semantic capture"]
fn printed_spines_align_with_exported_depth_from_opposite_angles() {
    let _session = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, room) = load_shelf(467026, IndoorLayout::Mixed, 0.90, 0.6, 2, &modes);
    let o = &room.objects[10];
    assert_eq!(o.kind, ObjectKind::Bookcase);
    let tf = o.transform();
    let shots = [
        (Vec3::new(0.13, 0.87, 0.54), Vec3::new(0.32, 0.805, 0.06)),
        (Vec3::new(0.49, 1.75, 0.54), Vec3::new(0.36, 1.70, 0.06)),
    ]
    .map(|(eye, target)| (tf.transform_point(eye), tf.transform_point(target)));
    aim(&mut app, &shots, 42.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "ZV_PRINTED_SPINES");
    // Folders, loose pages and plain boards carry the same semantic class.
    // Only count rays whose nearest visible surface agrees with a printed jacket.
    let a = build_manifest_object(&room, o);
    let jackets = surfaces(&a, tf, "books", |s| s == Surface::PrintedPaper);
    let other = surfaces(&a, tf, "books", |s| s != Surface::PrintedPaper);
    let books = surfaces(&a, tf, "books", |_| true);
    let label = SemanticLabel::Books.color().to_linear().to_f32_array();
    for (i, view) in sample.views.iter().enumerate() {
        let all = labeled_depth_errors(view, &books, label);
        assert!(all.len() > 1000);
        let p95 = all[all.len() * 19 / 20];
        assert!(p95 < 0.001, "view {i}: p95={p95}");
        // The top row includes indexed volumes in front of printed bindings.
        // Sample more densely to keep >1,000 genuinely visible jacket hits.
        let errors = visible_labeled_depth_errors(view, &jackets, label, &other, 3);
        let hits = errors.partition_point(|&e| e < 0.0001);
        eprintln!(
            "view {i}: {} book samples, p95={p95}, {hits}/{} printed jacket depth matches",
            all.len(),
            errors.len()
        );
        assert!(hits > 1000 && hits * 20 > errors.len() * 19);
    }
}

#[test]
#[ignore = "native calibrated color, depth and semantic capture"]
fn freestanding_books_and_files_register_with_their_own_mesh_from_both_sides() {
    let _session = SAMPLER.lock().unwrap();
    let label = SemanticLabel::Books.color().to_linear().to_f32_array();
    for (seed, files, output) in [
        (5_020_309, false, "ZV_FREESTANDING_VOLUMES"),
        (5_020_308, true, "ZV_FREESTANDING_FILES"),
    ] {
        let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
        let (mut app, room) = load_shelf(seed, IndoorLayout::Mixed, 0.65, 0.45, 2, &modes);
        let o = room
            .objects
            .iter()
            .find(|o| {
                shelf_set::installed(o, room.generator_version)
                    && shelf_set::ShelfSet::sample(o).files == files
            })
            .expect("expected a fitted holder");
        let tf = o.transform();
        let center = tf.transform_point(Vec3::Y * (o.size.y * 0.5));
        let shots =
            [-0.19, 0.19].map(|x| (center + tf.rotation * Vec3::new(x, 0.14, 0.56), center));
        aim(&mut app, &shots, 50.);
        let sample = capture(&mut app, vec![], modes);
        assert_eq!(sample.views.len(), 2);
        save_color_gallery(&sample, 2, &[0], output);
        let mesh = build_manifest_object(&room, o);
        let triangles = surfaces(&mesh, tf, "books", |_| true);
        for (i, view) in sample.views.iter().enumerate() {
            let errors = labeled_depth_errors(view, &triangles, label);
            assert!(
                errors.len() > 400,
                "{seed} view {i}: {} samples",
                errors.len()
            );
            let p95 = errors[errors.len() * 19 / 20];
            eprintln!("{seed} view {i}: {} samples, p95={p95} m", errors.len());
            assert!(p95 < 0.001);
        }
    }
}

fn surfaces(
    a: &Assembly,
    tf: Transform,
    name: &str,
    include: impl Fn(Surface) -> bool,
) -> Vec<[Vec3; 3]> {
    a.parts
        .iter()
        .filter(|((surface, tag), _)| part_label(tag) == name && include(*surface))
        .flat_map(|(_, g)| {
            g.indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|tri| tri.map(|i| tf.transform_point(g.positions[i as usize].into())))
        })
        .collect()
}
