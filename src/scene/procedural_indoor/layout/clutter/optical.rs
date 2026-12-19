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

#[test]
#[ignore = "native two-view RGB, semantic and depth replay of seated meals"]
fn lunch_and_plate_have_separate_labels_and_match_their_own_depth() {
    use crate::scene::procedural_indoor::{
        motion::capture_tests::camera_config,
        objects::kitchen::{serving_for_object, Serving},
    };
    let _lock = SAMPLER.lock().unwrap();
    let mut config = camera_config(8_000_445, IndoorLayout::Restaurant);
    config.indoor_human_density = 0.6;
    let modes = config.render_modes.clone();
    let (mut app, scene) = load(config);
    let plates = [Serving::Flatbread, Serving::Sandwich].map(|meal| {
        scene
            .objects
            .iter()
            .find(|o| serving_for_object(o, scene.generator_version) == Some(meal))
            .unwrap()
    });
    let shots = plates.map(|plate| {
        let table = &scene.objects[plate.support.unwrap()];
        let toward = (table.position - plate.position).with_y(0.).normalize();
        let eye = (Vec3::Y * 1.08 - toward * 0.73 + toward.cross(Vec3::Y) * 0.43) * plate.size.x;
        (plate.position + eye, plate.position + Vec3::Y * 0.018)
    });
    aim(&mut app, &shots, 48.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), plates.len());
    save_color_gallery(&sample, 2, &[0], "ZV_SERVED_LUNCH");
    for (plate, view) in plates.into_iter().zip(&sample.views) {
        let mesh = objects::build_manifest_object(&scene, plate);
        let frame = plate.transform();
        for (name, label) in [
            ("food#", SemanticLabel::Food),
            ("dishware#", SemanticLabel::Dishware),
        ] {
            let triangles: Vec<_> = mesh
                .parts
                .iter()
                .filter(|((_, part), _)| part.starts_with(name))
                .flat_map(|(_, g)| {
                    g.indices.as_chunks::<3>().0.iter().map(|t| {
                        t.map(|k| frame.transform_point(Vec3::from(g.positions[k as usize])))
                    })
                })
                .collect();
            let errors =
                labeled_depth_errors(view, &triangles, label.color().to_linear().to_f32_array());
            assert!(
                errors.len() >= 45,
                "{name} {} only {} samples",
                plate.id,
                errors.len()
            );
            let p99 = errors[errors.len() * 99 / 100];
            eprintln!("{} {name} samples {} p99 {p99:.7}m", plate.id, errors.len());
            assert!(p99 < 0.001);
        }
    }
}
