use super::*;
use crate::{
    render::semantic::SemanticLabel,
    scene::{
        procedural_indoor::{
            architecture::{self, fixtures},
            layout::{IndoorLayout, ObjectKind},
            motion::{
                AppearanceTimeline, DimmerCurve, IndoorMotionConfig, IndoorMotionReport,
                LightSource,
            },
            preparation::SceneGeometry,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "requires native graphics, including software Vulkan"]
fn office_circuit_switches_and_restores_with_stationary_geometry() {
    let _session = SAMPLER.lock().unwrap();
    let policy = IndoorMotionConfig {
        light_change_fraction: 1.,
        chair_fraction: 0.,
        door_fraction: 0.,
        cabinet_fraction: 0.,
        covering_fraction: 0.,
        appliance_fraction: 0.,
        cart_fraction: 0.,
        fan_fraction: 0.,
        prop_fraction: 0.,
        ..default()
    };
    let modes = vec![
        RenderMode::Color,
        RenderMode::Depth,
        RenderMode::Normal,
        RenderMode::Position,
        RenderMode::Semantic,
        RenderMode::OpticalFlow,
        RenderMode::CoVisibility,
    ];
    let seed = select_office(&policy);
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::OpenOffice,
        indoor_seed: Some(seed),
        indoor_density: 0.66,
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
        indoor_motion: Some(serde_json::to_string(&policy).unwrap()),
        num_cameras: 2,
        width: 160.,
        height: 160.,
        playback_steps: 6,
        playback_step: 0.125,
        render_modes: modes.clone(),
        ..default()
    });
    let report = scene.indoor_motion.as_ref().unwrap();
    assert_eq!(report.version, 12);
    assert!(report.mechanisms.iter().all(|m| m.rejection.is_some()));
    let (id, curve, pos, desk) =
        returning_switch_above_desk(&scene).expect("same wired workstation as CPU fixture");
    let emitter = fixtures::emitter(&scene, pos);
    let direction = fixtures::direction(&scene, pos);
    let size = fixtures::size(&scene, pos);
    let eye = emitter + direction * size.x.max(size.z).clamp(0.65, 1.35);
    let toward_center = (-pos).with_y(0.).normalize_or(Vec3::X);
    let shots = [
        (eye + toward_center * 0.21, emitter),
        (emitter + direction * 0.75, desk),
    ];
    aim(&mut app, &shots, 65.);
    let enter = curve.interval[0];
    let back = curve.restore_interval.unwrap()[0];
    eprintln!("office {seed}: fixture {id} at {pos:?}, desk at {desk:?}, curve {curve:?}");
    let times = [
        0.,
        enter - 0.001,
        enter + 0.001,
        back - 0.001,
        back + 0.001,
        0.,
    ];
    let sample = capture(&mut app, times[1..].to_vec(), modes);
    assert_eq!(sample.views.len(), times.len() * 2);
    assert_eq!(
        sample.indoor.as_ref().unwrap().indoor_motion.as_ref(),
        Some(report)
    );
    save_color_gallery(&sample, 2, &[1, 2, 3, 4], "ZV_OFFICE_SWITCH_GALLERY");
    let lamp = SemanticLabel::Lamp.color().to_linear().to_f32_array();
    let rgba = bytemuck::cast_slice::<u8, [f32; 4]>;
    for camera in 0..2 {
        let view = |step: usize| &sample.views[step * 2 + camera];
        let first = view(0);
        for (step, &time) in times.iter().enumerate() {
            let v = view(step);
            assert!((v.trajectory_progress.unwrap() - time).abs() < 1e-6);
            assert_eq!(v.calibration, first.calibration);
            assert_eq!(v.world_from_view, first.world_from_view);
            for (name, current, start) in [
                ("depth", &v.depth, &first.depth),
                ("normals", &v.normal, &first.normal),
                ("position", &v.position, &first.position),
                ("semantics", &v.semantic, &first.semantic),
                ("co-visibility", &v.co_visibility, &first.co_visibility),
            ] {
                assert!(
                    current.len() == 160 * 160 * 16 && current == start,
                    "{name} changed in camera {camera} at {time}"
                );
            }
            if step + 1 < times.len() {
                let flow = rgba(&v.optical_flow);
                assert!(flow.iter().any(|p| p[2] > 0.5));
                assert!(flow
                    .iter()
                    .filter(|p| p[2] > 0.5)
                    .all(|p| p[0].hypot(p[1]) < 0.005));
            }
        }
        assert!(view(5).color == first.color, "RGB rewind camera {camera}");
        let direction = if curve.starts_off { 1. } else { -1. };
        for (before, after, sign) in [(1, 2, direction), (3, 4, -direction)] {
            let changed = rgba(&view(before).color)
                .iter()
                .zip(rgba(&view(after).color))
                .zip(rgba(&first.semantic))
                .filter(|((a, b), label)| {
                    (camera != 0 || **label == lamp)
                        && (b[0] - a[0] + b[1] - a[1] + b[2] - a[2]) * sign > 0.045
                })
                .count();
            eprintln!("office {seed} fixture {id} time {} camera {camera}: {changed} pixels changed in switch direction", times[after]);
            assert!(
                changed > 40,
                "fixture or lit room failed to respond in camera {camera}"
            );
        }
    }
}

fn returning_switch_above_desk(scene: &IndoorManifest) -> Option<(usize, DimmerCurve, Vec3, Vec3)> {
    let positions = architecture::fixture_positions(scene);
    let desks = scene.objects.iter().filter(|o| {
        !o.neighbor
            && matches!(o.kind, ObjectKind::Monitor | ObjectKind::Laptop)
            && scene.in_primary_room(o.position, 0.1)
    });
    scene
        .indoor_motion
        .as_ref()
        .unwrap()
        .appearance
        .lights
        .iter()
        .filter_map(|l| {
            let LightSource::Ceiling(id) = l.source else {
                return None;
            };
            let p = positions[id];
            (l.curve.interval[0] == l.curve.interval[1]
                && l.curve.restore_interval.is_some()
                && scene.in_primary_room(p, 0.3))
            .then_some((id, l.curve, p))
        })
        .flat_map(|(id, curve, p)| {
            desks
                .clone()
                .map(move |d| (id, curve, p, d.position + Vec3::Y * (d.size.y * 0.5)))
        })
        .filter(|(_, _, p, worktop)| p.xz().distance_squared(worktop.xz()) < 2.7_f32.powi(2))
        .min_by(|a, b| {
            a.2.xz()
                .distance_squared(a.3.xz())
                .total_cmp(&b.2.xz().distance_squared(b.3.xz()))
        })
}

// Select on the installed wiring and workstation geometry before opening the
// renderer. A ceiling circuit in an adjoining room cannot satisfy this fixture.
fn select_office(policy: &IndoorMotionConfig) -> u64 {
    let ceiling_only = SceneGeometry {
        architecture: default(),
        objects: vec![],
        humans: vec![],
    };
    for seed in 78710..78838 {
        let mut scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::OpenOffice, 0.66, 0, 0.)
                .unwrap();
        let mut report = IndoorMotionReport::new(policy.clone());
        report.appearance = AppearanceTimeline::sample(&scene, &ceiling_only, policy);
        scene.indoor_motion = Some(report);
        if returning_switch_above_desk(&scene).is_some() {
            return seed;
        }
    }
    panic!("no returning primary-room circuit above a furnished workstation in this cohort")
}
