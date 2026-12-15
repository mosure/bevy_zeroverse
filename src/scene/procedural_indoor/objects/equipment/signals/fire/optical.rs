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
fn mounted_alarm_and_guarded_station() {
    let seed = 450034;
    let ids = [19, 34];
    let layout = IndoorLayout::Mixed;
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

    let devices = ids.map(|id| &room.objects[id]);
    let shots = devices.map(|o| {
        let tf = o.transform();
        let target = Vec3::Y * (o.size.y * 0.5);
        let eye = target + Vec3::new(0.68, 0.14, 1.57) * o.size.max_element();
        (tf.transform_point(eye), tf.transform_point(target))
    });
    aim(&mut app, &shots, 48.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "ZV_ALARM");
    for (o, view) in devices.into_iter().zip(&sample.views) {
        let semantic = match o.kind {
            ObjectKind::FirePullStation => SemanticLabel::FirePullStation,
            ObjectKind::FireAlarm => SemanticLabel::FireAlarm,
            other => panic!("unexpected fixture {other:?}"),
        };
        let mesh = build_manifest_object(&room, o);
        let tf = o.transform();
        let mut whole = Vec::new();
        for g in mesh.parts.values() {
            for tri in g.indices.as_chunks::<3>().0 {
                whole.push(tri.map(|i| tf.transform_point(Vec3::from(g.positions[i as usize]))));
            }
        }
        let errors =
            labeled_depth_errors(view, &whole, semantic.color().to_linear().to_f32_array());
        assert!(errors.len() > 800, "{seed}/{}: {} hits", o.id, errors.len());
        let p95 = errors[errors.len() * 95 / 100];
        eprintln!("{seed}/{}: {} hits, p95 {p95} m", o.id, errors.len());
        assert!(p95 < 0.001);
    }
}
