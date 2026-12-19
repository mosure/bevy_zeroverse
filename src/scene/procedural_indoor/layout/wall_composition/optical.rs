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
        indoor_seed: Some(464146),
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
    // A wall installation is inserted as a contiguous group. Find groups
    // by the side of their companions, independent of placement order.
    let groups = [true, false].map(|left| {
        room.objects
            .iter()
            .filter(|b| !b.neighbor && b.kind == ObjectKind::Whiteboard)
            .find_map(|b| {
                let frame = b.transform();
                let group = &room.objects[b.id..];
                let count = group[1..]
                    .iter()
                    .take(3)
                    .take_while(|o| {
                        let d = frame.rotation.inverse() * (o.position - b.position);
                        o.kind == ObjectKind::WallArt
                            && o.support.is_none()
                            && o.yaw == b.yaw
                            && d.z.abs() < 0.055
                            && (d.x < 0.) == left
                            && d.x.abs() - 0.5 * (b.size.x + o.size.x) < 0.53
                    })
                    .count();
                (count > 0).then_some(&group[..=count])
            })
            .expect("missing companion installation")
    });
    assert!(groups.iter().all(|g| g.len() == 4));
    let shots = std::array::from_fn::<_, 2, _>(|i| {
        let group = groups[i];
        let board = &group[0];
        assert_eq!(board.kind, ObjectKind::Whiteboard);
        let frame = board.transform();
        let across = frame.rotation * Vec3::X;
        assert!(across.x.abs().min(across.z.abs()) > 0.2);
        let side = (group[1].position - board.position).dot(across);
        assert_eq!(side < 0., i == 0);
        let target = board.position + across * (side * 0.5) + Vec3::Y * (0.40 * board.size.y);
        let eye =
            target + frame.rotation * Vec3::new(if i == 0 { 0.19 } else { -0.19 }, -0.06, 1.25);
        assert!(room.camera_clear(eye));
        (eye, target)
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
