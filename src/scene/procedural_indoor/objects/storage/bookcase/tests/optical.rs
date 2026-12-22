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
            objects::storage,
        },
        ZeroverseSceneType,
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Subject {
    BoundFiles,
    MixedShelf,
    WallCase,
    PrintedSpines,
    Holder { files: bool },
}

impl Subject {
    fn room(self) -> (u64, IndoorLayout, f32, f32) {
        match self {
            Self::BoundFiles => (467027, IndoorLayout::Coworking, 0.32, 0.),
            Self::MixedShelf => (467131, IndoorLayout::Breakroom, 0.90, 0.85),
            Self::WallCase => (467234, IndoorLayout::Training, 0.65, 0.6),
            Self::PrintedSpines => (467026, IndoorLayout::Mixed, 0.90, 0.6),
            Self::Holder { files } => (
                5_020_309 - u64::from(files),
                IndoorLayout::Mixed,
                0.65,
                0.45,
            ),
        }
    }

    // Object order changes as rooms evolve. Find the subject in the actual
    // manifest and aim at the best populated compartment of the requested kind.
    fn locate(self, room: &IndoorManifest) -> (&IndoorObject, Vec3) {
        let mut best = None;
        let version = room.generator_version;
        for o in room.objects.iter().filter(|o| !o.neighbor) {
            let (inside, case) = match self {
                Self::Holder { files } => {
                    if shelf_set::installed(o, version)
                        && shelf_set::ShelfSet::sample(o).files == files
                    {
                        return (o, Vec3::Y * (o.size.y * 0.5));
                    }
                    continue;
                }
                Self::MixedShelf | Self::WallCase => {
                    if o.kind != ObjectKind::Cabinet
                        || (self == Self::WallCase && !storage::wall_unit(o))
                    {
                        continue;
                    }
                    let p = storage::parameters(o);
                    if p.front != 3 {
                        continue;
                    }
                    storage::cabinet::content_program(o, &p)
                }
                _ if o.kind == ObjectKind::Bookcase => (o.clone(), parameters_at(o, version)),
                _ => continue,
            };
            let mut inventory = contents::Inventory::new(&inside, &case, version);
            for (i, bay) in case.bays.iter().enumerate() {
                for level in 0..bay.levels.len() - 1 {
                    let row = inventory.shelf(i, level);
                    if self == Self::MixedShelf && row.iter().all(|v| v.kind == ObjectKind::Books) {
                        continue;
                    }
                    let mut focus = Vec3::ZERO;
                    let mut count = 0;
                    for v in row
                        .iter()
                        .filter(|v| v.kind == ObjectKind::Books && v.upright)
                    {
                        if (self == Self::BoundFiles && v.file.is_none())
                            || (self == Self::PrintedSpines && v.jacket_slot.is_none())
                        {
                            continue;
                        }
                        let rotation = Quat::from_rotation_y(v.yaw) * Quat::from_rotation_z(v.lean);
                        focus +=
                            v.position + rotation * Vec3::new(0., v.size.y * 0.5, v.size.z * 0.5);
                        count += 1;
                    }
                    if count > best.map_or(0, |(n, _, _)| n) {
                        best = Some((count, o, focus / count as f32));
                    }
                }
            }
        }
        let (_, o, focus) = best.unwrap_or_else(|| panic!("no {self:?} in seed {}", room.seed));
        (o, focus)
    }
}

#[test]
fn shelf_capture_subjects_are_present_before_rendering() {
    for subject in [
        Subject::BoundFiles,
        Subject::MixedShelf,
        Subject::WallCase,
        Subject::PrintedSpines,
        Subject::Holder { files: false },
        Subject::Holder { files: true },
    ] {
        let (seed, layout, density, people) = subject.room();
        let room = IndoorManifest::generate_with_humans(seed, layout, density, 0, people).unwrap();
        if subject == Subject::WallCase {
            assert!(!room.humans.is_empty());
        }
        let (o, focus) = subject.locate(&room);
        let mesh = build_manifest_object(&room, o);
        let (lo, hi) = mesh.bounds();
        assert!(focus.cmpge(lo).all() && focus.cmple(hi).all());
        assert!(mesh.parts.keys().any(|(surface, tag)| {
            part_label(tag) == "books"
                && (subject != Subject::PrintedSpines || *surface == Surface::PrintedPaper)
        }));
    }
}

#[test]
#[ignore = "native calibrated color, depth and semantic capture"]
fn a_shared_shelf_and_bound_files_align_in_coworking_views() {
    inspect(Subject::BoundFiles, "ZV_COWORKING_FILES");
}

#[test]
#[ignore = "native calibrated color, depth and semantic capture"]
fn an_open_cabinet_and_mixed_shelf_align_in_the_breakroom() {
    inspect(Subject::MixedShelf, "ZV_OPEN_CABINET");
}

#[test]
#[ignore = "native calibrated color, depth and semantic capture"]
fn a_wall_case_in_an_occupied_training_room_has_visible_shelf_contents() {
    inspect(Subject::WallCase, "ZV_TRAINING_STORAGE");
}

fn inspect(subject: Subject, output: &str) {
    let _session = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, room) = load_shelf(subject, 3, &modes);
    let seed = room.seed;
    let (o, detail) = subject.locate(&room);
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

fn load_shelf(subject: Subject, count: usize, modes: &[RenderMode]) -> (App, IndoorManifest) {
    let (seed, layout, density, people) = subject.room();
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
    let (mut app, room) = load_shelf(Subject::PrintedSpines, 2, &modes);
    let (o, detail) = Subject::PrintedSpines.locate(&room);
    let tf = o.transform();
    let shots = [-0.145, 0.145].map(|x| {
        (
            tf.transform_point(detail + Vec3::new(x, 0.02, 0.39)),
            tf.transform_point(detail),
        )
    });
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
        // Indexed volumes may sit in front of printed bindings.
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
    for (files, output) in [
        (false, "ZV_FREESTANDING_VOLUMES"),
        (true, "ZV_FREESTANDING_FILES"),
    ] {
        let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
        let subject = Subject::Holder { files };
        let (mut app, room) = load_shelf(subject, 2, &modes);
        let seed = room.seed;
        let (o, detail) = subject.locate(&room);
        let tf = o.transform();
        let center = tf.transform_point(detail);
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
