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
fn raised_desks_in_open_office() {
    let seed = 450005;
    let ids = [2, 7];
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

    let desks = ids.map(|id| &room.objects[id]);
    let shots = std::array::from_fn::<_, 2, _>(|i| {
        let o = desks[i];
        assert!(is_raised_desk(o));
        let tf = o.transform();
        let target = Vec3::Y * (o.size.y * 0.5);
        // Desk 8 occupies the front of desk 7. Look back from its open
        // side so the foreground does not have the very same class label.
        let eye = if i == 0 {
            Vec3::new(0.57, 0.56, 1.48)
        } else {
            Vec3::new(-1.40, 0.56, 0.77)
        };
        (tf.transform_point(eye), tf.transform_point(target))
    });
    aim(&mut app, &shots, 58.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "ZV_DESK");
    let label = SemanticLabel::Desk.color().to_linear().to_f32_array();
    for (o, view) in desks.into_iter().zip(&sample.views) {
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
