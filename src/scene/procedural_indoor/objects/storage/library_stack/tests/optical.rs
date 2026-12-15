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
#[ignore = "requires native graphics, including software Vulkan"]
fn both_aisles_see_their_own_adjusted_decks_and_flat_books_at_the_exported_depth() {
    let _session = SAMPLER.lock().unwrap();
    let seed = 4_400_024;
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Library,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.25,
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
        num_cameras: 2,
        playback_steps: 1,
        width: 512.,
        height: 400.,
        render_modes: modes.clone(),
        ..default()
    });
    let o = room
        .objects
        .iter()
        .find(|o| o.id == 0 && o.kind == ObjectKind::LibraryStack)
        .unwrap();
    let stack = Stack::sample_at(o, room.generator_version);
    let inv = stack.inventory(o, room.generator_version);
    let sides = [-1i8, 1];
    assert_ne!(inv.shelf_faces[0].centers_m, inv.shelf_faces[1].centers_m);
    let tf = o.transform();
    let shots = sides.map(|side| {
        let sign = f32::from(side);
        let target = Vec3::new(-o.size.x * 0.18, o.size.y * 0.52, sign * o.size.z * 0.30);
        let eye = Vec3::new(
            -o.size.x * 0.10,
            o.size.y * 0.74,
            sign * (o.size.z * 0.5 + browsing_depth_m(o) * 0.94),
        );
        (tf.transform_point(eye), tf.transform_point(target))
    });
    aim(&mut app, &shots, 65.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "ZV_LIBRARY_SHELVES_GALLERY");
    let mut rack = Assembly::default();
    build(&mut rack, o, room.generator_version);
    let triangles = |a: &Assembly, label: &str| {
        a.parts
            .iter()
            .filter(|((_, name), _)| part_label(name) == label)
            .flat_map(|(_, g)| {
                g.indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|t| t.map(|i| tf.transform_point(g.positions[i as usize].into())))
            })
            .collect::<Vec<_>>()
    };
    let decks = triangles(&rack, "bookshelf");
    for (side, view) in sides.into_iter().zip(&sample.views) {
        let mut pile = Assembly::default();
        for b in inv.flat_folios.iter().filter(|b| b.side == side) {
            b.build(&mut pile, room.generator_version);
        }
        let books = triangles(&pile, "books");
        for (label, geometry, minimum) in [
            (SemanticLabel::Bookshelf, &decks, 80),
            (SemanticLabel::Books, &books, 25),
        ] {
            let errors =
                labeled_depth_errors(view, geometry, label.color().to_linear().to_f32_array());
            assert!(
                errors.len() >= minimum,
                "seed={seed} side={side} {label:?}, matched={}",
                errors.len()
            );
            let p95 = errors[errors.len() * 19 / 20];
            eprintln!(
                "library optical seed={seed} side={side} {label:?} matched={} p95_depth_m={p95}",
                errors.len()
            );
            assert!(p95 < 0.014, "seed={seed} side={side} {label:?}, p95={p95}");
        }
    }
}
