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
            objects::build_manifest_object,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native lossless RGB, linear depth and semantic capture"]
fn formed_and_padded_frames_in_lecture_rows() {
    verify(
        450293,
        IndoorLayout::LectureHall,
        [9, 11],
        "ZV_LECTURE_FRAMES",
    );
}

#[test]
#[ignore = "native lossless RGB, linear depth and semantic capture"]
fn standard_and_tablet_frames_in_lecture_rows() {
    verify(450042, IndoorLayout::Mixed, [3, 8], "ZV_TABLET_FRAMES");
}

#[test]
#[ignore = "native lossless RGB, linear depth and semantic capture"]
fn star_levelers_in_conference_room() {
    verify(450009, IndoorLayout::Mixed, [3, 9], "ZV_STAR_FRAMES");
}

fn verify(seed: u64, layout: IndoorLayout, ids: [usize; 2], gallery: &str) {
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.2,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        num_cameras: 2,
        width: 384.,
        height: 288.,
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

    let chairs = ids.map(|id| &room.objects[id]);
    let shots = std::array::from_fn::<_, 2, _>(|i| {
        let o = chairs[i];
        assert_eq!(o.kind, ObjectKind::Chair);
        let support = if o.variant >= 10 {
            TeachingSeat::sample_at(o, room.generator_version).underframe
        } else {
            parameters_at(o, room.generator_version).underframe(o, room.generator_version)
        }
        .unwrap()
        .support;
        assert!(matches!(
            (seed, i, support),
            (450293, 0, Support::Splayed { .. })
                | (450293, 1, Support::Trestle { .. })
                | (450042, 0, Support::Standard(_))
                | (450042, 1, Support::Classroom { .. })
                | (450009, _, Support::Leveler { .. })
        ));
        let tf = o.transform();
        let target = Vec3::Y * 0.215;
        let eye = Vec3::new(if i == 0 { 0.53 } else { -0.51 }, 0.215, 0.68);
        (tf.transform_point(eye), tf.transform_point(target))
    });
    aim(&mut app, &shots, 58.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], gallery);
    let label = SemanticLabel::Chair.color().to_linear().to_f32_array();
    for (o, view) in chairs.into_iter().zip(&sample.views) {
        let mesh = build_manifest_object(&room, o);
        let tf = o.transform();
        let mut whole = Vec::new();
        let mut lower = Vec::new();
        for g in mesh.parts.values() {
            for tri in g.indices.as_chunks::<3>().0 {
                let local = tri.map(|i| Vec3::from(g.positions[i as usize]));
                let world = local.map(|p| tf.transform_point(p));
                if local.iter().any(|p| p.y < 0.16) {
                    lower.push(world);
                }
                whole.push(world);
            }
        }
        let errors = labeled_depth_errors(view, &whole, label);
        let hits = labeled_depth_errors(view, &lower, label)
            .into_iter()
            .filter(|e| *e < 0.001)
            .count();
        assert!(
            hits > 24 && errors.len() > 100,
            "{seed}/{}: {hits} lower hits, {} total",
            o.id,
            errors.len()
        );
        let p95 = errors[errors.len() * 95 / 100];
        eprintln!(
            "{seed}/{}: {hits} lower hits, {} total, p95 {p95} m",
            o.id,
            errors.len()
        );
        assert!(p95 < 0.001);
    }
}
