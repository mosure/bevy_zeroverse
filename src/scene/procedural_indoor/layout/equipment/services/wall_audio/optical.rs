use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::{
            motion::capture_tests::{
                aim, capture, labeled_depth_errors, load, save_color_gallery, SAMPLER,
            },
            objects,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native RGB, semantic and depth replay of a presentation wall and a separate alarm"]
fn installed_pair_pixels_match_their_individual_mounted_meshes() {
    let _lock = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Conference,
        indoor_seed: Some(450281),
        indoor_density: 0.65,
        indoor_human_density: 0.2,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        num_cameras: 3,
        width: 576.,
        height: 352.,
        ssaa_factor: 1,
        render_modes: modes.clone(),
        playback_steps: 1,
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
    let find = |kind| {
        scene
            .objects
            .iter()
            .find(|o| o.kind == kind && !o.neighbor)
            .unwrap()
    };
    let screen = find(ObjectKind::ProjectionScreen);
    let alarm = find(ObjectKind::FireAlarm);
    let speakers: Vec<_> = scene
        .objects
        .iter()
        .filter(|o| o.kind == ObjectKind::Speaker && is_wall_service(o))
        .collect();
    assert_eq!(speakers.len(), 2);
    let shot = |o: &IndoorObject, offset: Vec3| {
        let center = o.position + Vec3::Y * o.size.y * 0.5;
        (center + o.transform().rotation * offset, center)
    };
    let shots = [
        shot(screen, Vec3::new(-0.23, 0.08, 2.92)),
        shot(speakers[1], Vec3::new(-0.42, -0.16, 0.85)),
        shot(alarm, Vec3::new(0.20, -0.10, 0.42)),
    ];
    aim(&mut app, &shots, 49.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 3);
    save_color_gallery(&sample, 3, &[0], "ZV_WALL_AUDIO");
    for (i, o, label) in [
        (0, speakers[0], SemanticLabel::Speaker),
        (0, speakers[1], SemanticLabel::Speaker),
        (1, speakers[1], SemanticLabel::Speaker),
        (2, alarm, SemanticLabel::FireAlarm),
    ] {
        let frame = o.transform();
        let mesh = objects::build_manifest_object(&scene, o);
        let triangles: Vec<_> =
            mesh.parts
                .values()
                .flat_map(|g| {
                    g.indices.as_chunks::<3>().0.iter().map(|t| {
                        t.map(|k| frame.transform_point(Vec3::from(g.positions[k as usize])))
                    })
                })
                .collect();
        let errors = labeled_depth_errors(
            &sample.views[i],
            &triangles,
            label.color().to_linear().to_f32_array(),
        );
        eprintln!(
            "view {i}, object {}, samples {}, max error {:?}",
            o.id,
            errors.len(),
            errors.last()
        );
        assert!(errors.len() >= if i == 0 { 12 } else { 160 });
        assert!(errors[errors.len() * 99 / 100] < 0.001);
    }
}
