use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::motion::capture_tests::{
            aim, capture, load, object_depth_errors, save_color_gallery, SAMPLER,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native entrance RGB, depth and semantic readback"]
fn angled_sign_and_station_follow_their_separate_walls() {
    check(467152, IndoorLayout::Restaurant, 0.32, false);
}

#[test]
#[ignore = "native two-sided entrance RGB, depth and semantic readback"]
fn transverse_sign_can_be_seen_from_both_aisles() {
    check(467662, IndoorLayout::Lounge, 0.65, true);
}

fn check(seed: u64, layout: IndoorLayout, density: f32, transverse: bool) {
    let _lock = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_density: density,
        indoor_human_density: 0.,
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
    let sign = find(ObjectKind::ExitSign);
    let station = find(ObjectKind::FirePullStation);
    let panel = exit::parameters(sign);
    assert!(panel.double_sided);
    let face = sign.transform().transform_point(panel.center);
    let normal = sign.transform().rotation * Vec3::Z;
    let control = station.position + Vec3::Y * station.size.y * 0.5;
    let side = station.transform().rotation * Vec3::Z;
    let first = if transverse {
        assert!(normal.z.abs() < 0.001);
        (face - normal * 0.92 - Vec3::Y * 0.31, face)
    } else {
        assert!((0.3..0.95).contains(&normal.x.abs()) && side.x.abs() > 0.9);
        let entrance = scene.entry_door.as_ref().unwrap().center;
        (
            entrance + Vec3::new(0.84, 1.62, -2.72),
            entrance.lerp(face, 0.74),
        )
    };
    let shots = [
        first,
        (face + normal * 0.85 - Vec3::Y * 0.27, face),
        (control + side * 0.43 + Vec3::Y * 0.09, control),
    ];
    aim(&mut app, &shots, 46.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), shots.len());
    save_color_gallery(&sample, shots.len(), &[0], "ZV_ENTRY_PNG");
    for (i, object, label, minimum) in [
        (
            0,
            sign,
            SemanticLabel::ExitSign,
            if transverse { 100 } else { 4 },
        ),
        (1, sign, SemanticLabel::ExitSign, 100),
        (2, station, SemanticLabel::FirePullStation, 100),
    ] {
        let hits = object_depth_errors(&scene, object, &sample.views[i], &label);
        assert!(hits.len() >= minimum, "view {i} got {} hits", hits.len());
        let p99 = hits[hits.len() * 99 / 100];
        eprintln!(
            "seed {seed} view {i} {label:?} hits {} p99 {p99} m",
            hits.len()
        );
        assert!(p99 < 0.001);
    }
}
