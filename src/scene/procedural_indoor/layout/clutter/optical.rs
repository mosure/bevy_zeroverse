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
#[ignore = "native RGB, semantic and depth replay of fitted stationery"]
fn tabletop_pixels_match_the_admitted_writing_set() {
    let _lock = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Mixed,
        indoor_seed: Some(450014),
        indoor_density: 0.65,
        indoor_human_density: 0.2,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        num_cameras: 2,
        width: 640.,
        height: 416.,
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
    let pad = scene
        .objects
        .iter()
        .find(|o| {
            o.kind == ObjectKind::Notebook
                && o.support
                    .is_some_and(|id| scene.objects[id].kind == ObjectKind::Desk)
                && !o.neighbor
                && scene.objects.iter().any(|p| {
                    p.support == o.support
                        && p.kind == ObjectKind::Pencil
                        && p.position.distance(o.position) < 0.20
                })
        })
        .expect("pad with adjacent pencil");
    let desk = &scene.objects[pad.support.unwrap()];
    let pencil = scene
        .objects
        .iter()
        .find(|o| {
            o.support == Some(desk.id)
                && o.kind == ObjectKind::Pencil
                && o.position.distance(pad.position) < 0.20
        })
        .unwrap();
    let top = desk.position + Vec3::Y * desk.size.y;
    let center = (pad.position + pencil.position) * 0.5;
    let shots = [
        (
            top + desk.transform().rotation * Vec3::new(0.14, 1.01, 0.44),
            top,
        ),
        (center + Vec3::new(0.07, 0.34, 0.12), center),
    ];
    aim(&mut app, &shots, 49.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "ZV_TABLETOP");
    for (i, o, label, minimum) in [
        (0, pad, SemanticLabel::Paper, 22),
        (1, pad, SemanticLabel::Paper, 240),
        (1, pencil, SemanticLabel::Stationery, 28),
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
        assert!(errors.len() >= minimum);
        assert!(errors[errors.len() * 99 / 100] < 0.001);
    }
}
