//! Native inspection cameras aimed at real placements in generated rooms.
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
#[ignore = "native calibrated color, depth and semantic capture"]
fn duplex_plate_and_grounds() {
    inspect(467000, 0.32, 44, OutletFace::Polarized);
}

#[test]
#[ignore = "native calibrated color, depth and semantic capture"]
fn paired_wells_and_springs() {
    inspect(467008, 0.90, 53, OutletFace::RoundWell);
}

#[test]
#[ignore = "native calibrated color, depth and semantic capture"]
fn switched_three_pin_plate() {
    inspect(467012, 0.32, 27, OutletFace::ThreePin);
}

fn inspect(seed: u64, density: f32, id: usize, face: OutletFace) {
    let _session = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Mixed,
        indoor_seed: Some(seed),
        indoor_density: density,
        indoor_human_density: 0.,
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
        ssaa_factor: 2,
        width: 512.,
        height: 384.,
        render_modes: modes.clone(),
        ..default()
    });
    let o = &room.objects[id];
    assert_eq!(o.kind, ObjectKind::WallOutlet);
    let b = parameters(o).bank.unwrap();
    assert_eq!(b.face, face);
    assert!(b.usb && !o.neighbor);
    let tf = o.transform();
    let target = Vec3::new(0., o.size.y * 0.5, b.face_z_m);
    let distance = (o.size.x * 1.25).max(o.size.y * 1.58);
    let shots = [Vec3::Z, Vec3::new(-0.62, 0.27, 0.88)].map(|d| {
        (
            tf.transform_point(target + d * distance),
            tf.transform_point(target),
        )
    });
    aim(&mut app, &shots, 42.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "ZV_OUTLET_CAPTURE");
    let mesh = build_manifest_object(&room, o);
    let triangles: Vec<_> = mesh
        .parts
        .values()
        .flat_map(|g| {
            g.indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|tri| tri.map(|i| tf.transform_point(g.positions[i as usize].into())))
        })
        .collect();
    let label = SemanticLabel::from_label(o.kind.class_name())
        .unwrap()
        .color()
        .to_linear()
        .to_f32_array();
    for (i, view) in sample.views.iter().enumerate() {
        let errors = labeled_depth_errors(view, &triangles, label);
        let n = errors.len();
        assert!(n > 200, "seed={seed} view={i} hits={n}");
        let p95 = errors[n * 19 / 20];
        eprintln!("seed={seed} view={i} hits={n} p95={p95}");
        assert!(p95 < 0.001);
    }
}
