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

fn config(seed: u64, density: f32, people: f32) -> BevyZeroverseConfig {
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Mixed,
        indoor_seed: Some(seed),
        indoor_density: density,
        indoor_human_density: people,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        num_cameras: 2,
        width: 384.,
        height: 288.,
        playback_steps: 1,
        render_modes: modes,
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
    }
}

#[test]
#[ignore = "native lossless RGB, linear depth and semantic capture"]
fn raised_desks_in_open_office() {
    let seed = 450005;
    let ids = [2, 7];
    let _guard = SAMPLER.lock().unwrap();
    let config = config(seed, 0.65, 0.2);
    let modes = config.render_modes.clone();
    let (mut app, room) = load(config);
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

#[test]
#[ignore = "native calibrated RGB, linear depth and semantic capture"]
fn timber_rim_and_veneers() {
    check_edge(467100, 8, 0.65, 0., Surface::Wood, -1., "ZV_TIMBER_EDGE");
}

#[test]
#[ignore = "native calibrated RGB, linear depth and semantic capture"]
fn ceramic_rim_and_wrap() {
    check_edge(
        467105,
        2,
        0.32,
        0.25,
        Surface::Ceramic,
        1.,
        "ZV_CERAMIC_EDGE",
    );
}

fn check_edge(
    seed: u64,
    id: usize,
    density: f32,
    people: f32,
    stock: Surface,
    side: f32,
    destination: &str,
) {
    let _guard = SAMPLER.lock().unwrap();
    let setup = BevyZeroverseConfig {
        width: 512.,
        height: 352.,
        ssaa_factor: 2,
        ..config(seed, density, people)
    };
    let modes = setup.render_modes.clone();
    let (mut app, room) = load(setup);
    let o = &room.objects[id];
    let p = parameters(o);
    assert_eq!(o.kind, ObjectKind::Desk);
    assert_eq!(p.top_surface, stock);
    assert!(worktop_profile(o, &p).is_some());
    let tf = o.transform();
    let shots = [(0.21, 0.36), (-0.085, -0.28)].map(|(rise, z)| {
        let at = Vec3::new(side * o.size.x * 0.40, o.size.y - 0.014, z * 0.28);
        let eye = Vec3::new(side * (o.size.x * 0.5 + 0.27), o.size.y + rise, z);
        (tf.transform_point(eye), tf.transform_point(at))
    });
    aim(&mut app, &shots, 55.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], destination);
    let label = SemanticLabel::Desk.color().to_linear().to_f32_array();
    let mut whole = Vec::new();
    let mut rim = Vec::new();
    let mut bevel = Vec::new();
    for g in build_manifest_object(&room, o).parts.values() {
        for tri in g.indices.as_chunks::<3>().0 {
            let v = tri.map(|i| Vec3::from(g.positions[i as usize]));
            let world = v.map(|p| tf.transform_point(p));
            whole.push(world);
            if v.iter()
                .all(|q| q.y >= o.size.y - p.top_thickness - 0.00001)
                && v.iter().any(|q| q.y < o.size.y - 0.00001)
            {
                rim.push(world);
                if v.iter().any(|q| q.y == o.size.y) {
                    bevel.push(world);
                }
            }
        }
    }
    let mut visible = 0;
    for view in &sample.views {
        let errors = labeled_depth_errors(view, &whole, label);
        let hits = |surface: &[[Vec3; 3]]| {
            labeled_depth_errors(view, surface, label).partition_point(|&d| d < 0.001)
        };
        let edge = hits(&rim);
        let upper = hits(&bevel);
        visible += upper;
        assert!(errors.len() > 120);
        let p95 = errors[errors.len() * 95 / 100];
        eprintln!(
            "{seed}/{id}: {} total, {edge} rim, {upper} upper, p95 {p95} m",
            errors.len()
        );
        assert!(p95 < 0.001 && edge > 20);
    }
    assert!(visible > 0, "the upper bevel must be visible");
}
