use super::*;
use crate::{
    render::semantic::SemanticLabel,
    scene::{
        procedural_indoor::{
            layout::{IndoorLayout, ObjectKind},
            motion::{self, IndoorMotionConfig, MotionKind},
            objects,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "requires native graphics, including software Vulkan"]
fn elevator_motion_replay_exposes_the_car_and_tracks_each_door_in_two_views() {
    let _session = SAMPLER.lock().unwrap();
    let policy = IndoorMotionConfig {
        chair_fraction: 0.,
        door_fraction: 1.,
        cabinet_fraction: 0.,
        covering_fraction: 0.,
        fan_fraction: 0.,
        appliance_fraction: 0.,
        prop_fraction: 0.,
        cart_fraction: 0.,
        operation_return_fraction: 1.,
        max_mechanisms: 64,
        ..default()
    };
    let width = 192;
    let modes = vec![
        RenderMode::Color,
        RenderMode::Depth,
        RenderMode::Normal,
        RenderMode::Position,
        RenderMode::Semantic,
        RenderMode::OpticalFlow,
        RenderMode::CoVisibility,
    ];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::ElevatorLanding,
        indoor_seed: Some(95502),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        num_cameras: 2,
        width: width as f32,
        height: width as f32,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_motion: Some(serde_json::to_string(&policy).unwrap()),
        playback_steps: 6,
        playback_step: 0.25,
        render_modes: modes.clone(),
        ..default()
    });
    let record = scene
        .indoor_motion
        .as_ref()
        .unwrap()
        .mechanisms
        .iter()
        .find(|m| {
            m.kind == MotionKind::Door
                && m.operation_cycle.is_some()
                && m.object_id.is_some_and(|id| {
                    scene.objects[id].kind == ObjectKind::Elevator && !scene.objects[id].neighbor
                })
        })
        .expect("operating car on the main landing");
    let car = &scene.objects[record.object_id.unwrap()];
    let assembly = objects::build_manifest_object(&scene, car);
    let tf = car.transform();
    let local = tf.compute_affine().inverse();
    let mut faces = Vec::new();
    for ((_, label), mesh) in &assembly.parts {
        if let Some(id) = motion::tag(label) {
            let (lo, hi) = mesh.positions.iter().map(|p| Vec3::from_array(*p)).fold(
                (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                |(lo, hi), p| (lo.min(p), hi.max(p)),
            );
            faces.push((id, lo, hi));
        }
    }
    let target = tf.transform_point(Vec3::new(0., car.size.y.min(2.65) * 0.5, car.size.z * 0.35));
    let shots = [Vec3::new(-0.12, 0.03, 1.), Vec3::new(0.20, 0.09, 1.)]
        .map(|offset| (target + tf.rotation * offset * car.size.x * 1.15, target));
    aim(&mut app, &shots, 50.);
    let c = record.operation_cycle.unwrap();
    // The lift completes its cycle at 1. Other mechanisms can have a
    // different phase, so rewind the entire room to 0 for exact comparisons.
    let times = [
        0.,
        0.5 * (c.starts_at + c.reaches_stop_at),
        c.reaches_stop_at,
        c.leaves_stop_at,
        1.,
        0.,
    ];
    let sample = capture(&mut app, times[1..].to_vec(), modes);
    assert_eq!(sample.views.len(), 2 * times.len());
    assert_eq!(
        sample.indoor.as_ref().unwrap().indoor_motion,
        scene.indoor_motion
    );
    let door_color = SemanticLabel::from_label("door")
        .unwrap()
        .color()
        .to_linear()
        .to_f32_array();
    let rgba = bytemuck::cast_slice::<u8, [f32; 4]>;
    let [low, high] = sample.aabb.map(Vec3::from_array);
    save_color_gallery(&sample, 2, &[0, 1, 2, 4], "ZEROVERSE_ELEVATOR_REPLAY_PNG");
    for camera in 0..2 {
        let at = |i: usize| &sample.views[2 * i + camera];
        for (name, a, b) in [
            ("RGB", &at(0).color, &at(5).color),
            ("depth", &at(0).depth, &at(5).depth),
            ("semantic", &at(0).semantic, &at(5).semantic),
            ("position", &at(0).position, &at(5).position),
            ("normal", &at(0).normal, &at(5).normal),
            ("co-visibility", &at(0).co_visibility, &at(5).co_visibility),
        ] {
            assert!(
                a == b,
                "{name} after rewinding camera {camera} to the same instant"
            );
        }
        assert!(at(0).depth == at(4).depth && at(0).semantic == at(4).semantic);
        assert!(
            at(0).color != at(2).color
                && at(0).depth != at(2).depth
                && at(0).semantic != at(2).semantic
        );
        let view_from_world = Mat4::from_cols_array_2d(&at(0).world_from_view).inverse();
        let project = |world: Vec3| {
            Vec2::from_array(
                at(0)
                    .calibration
                    .as_ref()
                    .unwrap()
                    .project(view_from_world.transform_point3(world).to_array())
                    .unwrap(),
            )
        };
        let (mut moving, mut shared, mut dwell, mut worst) = (0, 0, 0, 0.0_f32);
        for (step, &t) in times.iter().enumerate() {
            let view = at(step);
            assert!((view.trajectory_progress.unwrap() - t).abs() < 1e-6);
            assert_eq!(view.world_from_view, at(0).world_from_view);
            assert_eq!(view.calibration, at(0).calibration);
            let Some(&next) = times.get(step + 1) else {
                continue;
            };
            for (((p, s), f), co) in rgba(&view.position)
                .iter()
                .zip(rgba(&view.semantic))
                .zip(rgba(&view.optical_flow))
                .zip(rgba(&view.co_visibility))
            {
                if *s != door_color || p[3] == 0. || f[2] != 1. {
                    continue;
                }
                let world = low + (high - low) * Vec3::new(p[0], p[1], p[2]);
                for &(id, lo, hi) in &faces {
                    let offset = record
                        .rigid_transform_for_joint_at(id, t)
                        .unwrap()
                        .translation;
                    let rest = local.transform_point3(world - offset);
                    // Only the unambiguous broad, front face of this exact leaf.
                    if (rest.z - hi.z).abs() > 0.0008
                        || rest.x < lo.x + 0.01
                        || rest.x > hi.x - 0.01
                        || rest.y < lo.y + 0.02
                        || rest.y > hi.y - 0.02
                    {
                        continue;
                    }
                    let after = world - offset
                        + record
                            .rigid_transform_for_joint_at(id, next)
                            .unwrap()
                            .translation;
                    let expected = project(after) - project(world);
                    worst = worst.max(expected.distance(Vec2::new(f[0], f[1])));
                    moving += usize::from(expected.length() > 0.5);
                    shared += usize::from(co[0] as u32 == 1 << (1 - camera) && co[1] == 1.);
                    if step == 2 {
                        assert_eq!([f[0], f[1]], [0., 0.]);
                        dwell += 1;
                    }
                    break;
                }
            }
        }
        eprintln!("camera {camera}: {moving} moving leaf pixels, {shared} co-visible, {dwell} dwell, worst calibrated flow error {worst} px");
        assert!(moving > 100 && shared > 50 && worst < 0.04);
    }
}

#[test]
#[ignore = "native lift landing RGB, semantic and depth readback"]
fn lift_bank_replay_matches_the_fitted_offset_opening_from_each_side() {
    use crate::render::depth::DepthFormat;
    let _session = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::ElevatorLanding,
        indoor_seed: Some(472006),
        indoor_density: 0.7,
        indoor_human_density: 0.,
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        num_cameras: 3,
        width: 640.,
        height: 360.,
        ssaa_factor: 1,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        playback_steps: 1,
        render_modes: modes.clone(),
        z_depth: true,
        depth_format: DepthFormat::Linear,
        rotation_augmentation: false,
        ..default()
    });
    let car = &scene.objects[1];
    assert_eq!(car.kind, ObjectKind::Elevator);
    let opening = objects::public::elevator::parameters(car);
    assert!(!opening.centered);
    let tf = car.transform();
    let target = tf.transform_point(Vec3::new(
        (opening.portal_left + opening.portal_right) * 0.42 * car.size.x,
        1.25,
        car.size.z * 0.48,
    ));
    let shots = [
        Vec3::new(-0.45, 0.32, 4.15),
        Vec3::new(-0.80, 0.09, 2.07),
        Vec3::new(0.83, 0.18, 2.15),
    ]
    .map(|v| (target + tf.rotation * v, target));
    aim(&mut app, &shots, 53.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), shots.len());
    save_color_gallery(&sample, shots.len(), &[0], "ZV_BANK_PNG");
    for (i, view) in sample.views.iter().enumerate() {
        let hits = object_depth_errors(&scene, car, view, &SemanticLabel::Door);
        assert!(hits.len() > 60, "view {i}: {} door hits", hits.len());
        let p99 = hits[hits.len() * 99 / 100];
        eprintln!("view {i}: {} door hits, p99 {p99} m", hits.len());
        assert!(p99 < 0.001);
    }
}
