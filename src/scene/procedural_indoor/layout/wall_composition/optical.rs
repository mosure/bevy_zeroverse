//! Opposite-handed board installations on two oblique walls of one room.
use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::{
            motion::capture_tests::{
                aim, capture, labeled_depth_errors, load, save_color_gallery, SAMPLER,
            },
            objects::build_manifest_object,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native lossless RGB, calibrated linear depth and semantic capture"]
fn companion_art_on_both_sides_matches_the_mounted_geometry() {
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Mixed,
        indoor_seed: Some(464057),
        indoor_density: 0.65,
        indoor_human_density: 0.25,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        num_cameras: 2,
        width: 480.,
        height: 320.,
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
    // A wall installation is inserted as a contiguous group. Ignore the
    // number of unrelated furnishings which happened to be placed first.
    let mut boards = room
        .objects
        .iter()
        .enumerate()
        .filter_map(|(i, o)| (o.kind == ObjectKind::Whiteboard).then_some(&room.objects[i..]));
    let groups = [4, 2].map(|n| {
        let group = boards.next().expect("missing whiteboard installation");
        &group[..n]
    });
    let shots = std::array::from_fn::<_, 2, _>(|i| {
        let group = groups[i];
        let board = &group[0];
        assert_eq!(board.kind, ObjectKind::Whiteboard);
        let frame = board.transform();
        let across = frame.rotation * Vec3::X;
        let side = (group[1].position - board.position).dot(across);
        assert_eq!(side < 0., i == 0);
        let target = board.position + across * (side * 0.5) + Vec3::Y * (0.40 * board.size.y);
        (
            target + frame.rotation * Vec3::new(if i == 0 { 0.19 } else { -0.19 }, -0.06, 1.25),
            target,
        )
    });
    aim(&mut app, &shots, 50.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "ZV_WALL_PRESENTATION");
    for (group, view) in groups.into_iter().zip(&sample.views) {
        for o in group {
            let label = match o.kind {
                ObjectKind::Whiteboard => SemanticLabel::Whiteboard,
                ObjectKind::WallArt => SemanticLabel::Picture,
                other => panic!("unexpected {other:?}"),
            };
            let tf = o.transform();
            let mut triangles = Vec::new();
            for g in build_manifest_object(&room, o).parts.values() {
                for tri in g.indices.as_chunks::<3>().0 {
                    triangles
                        .push(tri.map(|v| tf.transform_point(Vec3::from(g.positions[v as usize]))));
                }
            }
            let errors =
                labeled_depth_errors(view, &triangles, label.color().to_linear().to_f32_array());
            assert!(errors.len() > 45, "{} {} hits", o.id, errors.len());
            let p95 = errors[errors.len() * 95 / 100];
            eprintln!(
                "panel {} {:?} {} hits p95 {p95} m",
                o.id,
                o.kind,
                errors.len()
            );
            assert!(p95 < 0.001);
        }
    }
}
