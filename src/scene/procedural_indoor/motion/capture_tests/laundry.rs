use super::*;
use crate::{
    render::{glass::AnnotationGlass, semantic::SemanticLabel},
    scene::{
        procedural_indoor::{
            layout::IndoorLayout, motion::IndoorMotionConfig, objects::public::laundry::Machine,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "requires native graphics, including software Vulkan"]
fn laundry_door_replay_surface() {
    replay(AnnotationGlass::Surface);
}

#[test]
#[ignore = "requires native graphics, including software Vulkan"]
fn laundry_door_replay_through() {
    replay(AnnotationGlass::Through);
}

pub(super) fn load_room(
    seed: u64,
    policy: &IndoorMotionConfig,
    glass: AnnotationGlass,
    steps: u32,
) -> (App, IndoorManifest, Vec<RenderMode>) {
    let modes = vec![
        RenderMode::Color,
        RenderMode::Depth,
        RenderMode::Normal,
        RenderMode::Position,
        RenderMode::Semantic,
        RenderMode::CoVisibility,
        RenderMode::OpticalFlow,
    ];
    let (app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Laundromat,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        num_cameras: 2,
        width: 192.,
        height: 192.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_motion: Some(serde_json::to_string(policy).unwrap()),
        annotation_glass: glass,
        render_modes: modes.clone(),
        playback_steps: steps,
        playback_step: 0.25,
        ..default()
    });
    (app, room, modes)
}

fn replay(glass: AnnotationGlass) {
    let _session = SAMPLER.lock().unwrap();
    let policy = IndoorMotionConfig {
        appliance_fraction: 1.,
        operation_return_fraction: 1.,
        max_mechanisms: 64,
        door_fraction: 0.,
        chair_fraction: 0.,
        cabinet_fraction: 0.,
        covering_fraction: 0.,
        fan_fraction: 0.,
        cart_fraction: 0.,
        prop_fraction: 0.,
        ..default()
    };
    let (mut app, room, modes) = load_room(98500, &policy, glass, 6);
    let (record, o, m, i) = room
        .indoor_motion
        .as_ref()
        .unwrap()
        .mechanisms
        .iter()
        .filter_map(|r| {
            let i = r.laundry_pocket?;
            let o = &room.objects[r.object_id?];
            (!o.neighbor && r.rejection.is_none() && r.angle_radians.abs() > 0.9)
                .then(|| (r, o, Machine::for_object(o), i))
        })
        .max_by(|a, b| a.0.angle_radians.abs().total_cmp(&b.0.angle_radians.abs()))
        .expect("accessible loading door");
    let p = &m.pockets[i];
    let object = o.transform();
    let center = Vec3::new(0., p.center_y_m, m.front_z_m);
    let hand = if m.hinge_right { 1. } else { -1. };
    let pivot = center + Vec3::new(hand * (p.radius_m + 0.007), 0., 0.024);
    assert!(object
        .transform_point(pivot)
        .abs_diff_eq(record.pivot, 2e-5));
    let target = object.transform_point(center + Vec3::X * hand * (0.65 * p.radius_m));
    let shots = [
        Vec3::new(-0.19 * hand, 0.07, 1.),
        Vec3::new(-0.48 * hand, 0.12, 0.99),
    ]
    .map(|v| (target + object.rotation * v * (p.radius_m * 4.9), target));
    aim(&mut app, &shots, 55.);
    let c = record.operation_cycle.unwrap();
    let times = [
        0.,
        (c.starts_at + c.reaches_stop_at) * 0.5,
        c.reaches_stop_at,
        c.leaves_stop_at,
        1.,
        0.,
    ];
    let sample = capture(&mut app, times[1..].to_vec(), modes);
    assert_eq!(sample.views.len(), 12);
    assert_eq!(
        sample.indoor.as_ref().unwrap().indoor_motion,
        room.indoor_motion
    );
    save_color_gallery(&sample, 2, &[0, 1, 2, 4], "ZEROVERSE_LAUNDRY_REPLAY_PNG");
    let [lo, hi] = sample.aabb.map(Vec3::from_array);
    let rgba = bytemuck::cast_slice::<u8, [f32; 4]>;
    let inverse = object.compute_affine().inverse();
    let label = SemanticLabel::from_label(o.kind.class_name())
        .unwrap()
        .color()
        .to_linear()
        .to_f32_array();
    for (camera, &(eye, _)) in shots.iter().enumerate() {
        let at = |step: usize| &sample.views[step * 2 + camera];
        let start = at(0);
        for (a, b) in [
            (&start.color, &at(5).color),
            (&start.depth, &at(5).depth),
            (&start.normal, &at(5).normal),
            (&start.position, &at(5).position),
            (&start.semantic, &at(5).semantic),
            (&start.co_visibility, &at(5).co_visibility),
        ] {
            assert!(a == b, "same-clock laundry replay on camera {camera}");
        }
        assert!(
            start.color != at(2).color
                && start.position != at(2).position
                && start.depth != at(2).depth
        );
        let from_world = Mat4::from_cols_array_2d(&start.world_from_view).inverse();
        let project = |v| {
            Vec2::from_array(
                start
                    .calibration
                    .as_ref()
                    .unwrap()
                    .project(from_world.transform_point3(v).to_array())
                    .unwrap(),
            )
        };
        let local_eye = inverse.transform_point3(eye) - center;
        let mut stationary = 0;
        let (mut moved, mut shared, mut held, mut lens, mut interior, mut revealed, mut worst) =
            (0, 0, 0, 0, 0, 0, 0_f32);
        for (step, t) in times.windows(2).enumerate() {
            let v = at(step);
            assert_eq!(v.calibration, start.calibration);
            assert_eq!(v.world_from_view, start.world_from_view);
            let angle = record.angle_radians * record.stroke_fraction_at(t[0]);
            let delta = record.angle_radians * record.stroke_fraction_at(t[1]) - angle;
            let unturn = Quat::from_rotation_y(-angle);
            let rest_eye = pivot + unturn * (local_eye + center - pivot) - center;
            for (((&s, pos), flow), co) in rgba(&v.semantic)
                .iter()
                .zip(rgba(&v.position))
                .zip(rgba(&v.optical_flow))
                .zip(rgba(&v.co_visibility))
            {
                if pos[3] == 0. {
                    continue;
                }
                let world = lo + (hi - lo) * Vec3::new(pos[0], pos[1], pos[2]);
                let local = inverse.transform_point3(world);
                let initial = pivot + unturn * (local - pivot) - center;
                // Past a right angle the camera sees the inside face of the
                // annulus. It remains a flow witness under either glass policy.
                let flat_rim = ((rest_eye.z > 0.033 && (initial.z - 0.033).abs() < 0.00016)
                    || (rest_eye.z < 0.0155 && (initial.z - 0.0155).abs() < 0.00016))
                    && (0.86..0.955).contains(&(initial.xy().length() / p.radius_m));
                let inside_lens = (0.015..0.0331).contains(&initial.z)
                    && initial.xy().length() < 0.58 * p.radius_m;
                // Above and below the opening, the cabinet front stays opaque in both modes.
                // Inside its central sightline, a closed lens or the recessed drum/load is visible.
                let q = local - center;
                let through = q.z < -0.065
                    && local_eye
                        .lerp(q, local_eye.z / (local_eye.z - q.z))
                        .xy()
                        .length()
                        < p.radius_m * 0.52;
                if step == 0 {
                    lens += usize::from(s == label && inside_lens);
                    interior += usize::from(through);
                }
                if step == 2 {
                    revealed += usize::from(through);
                }
                if step == 3
                    && through
                    && q.z >= -p.depth_m - 0.016
                    && q.xy().length() < p.radius_m
                    && flow[2] == 1.
                {
                    assert!(
                        Vec2::new(flow[0], flow[1]).length() < 0.001,
                        "drum or load moved as the door closed"
                    );
                    stationary += 1;
                }
                if s != label
                    || flow[2] != 1.
                    || !(flat_rim || (inside_lens && glass == AnnotationGlass::Surface))
                {
                    continue;
                }
                let next =
                    object.transform_point(pivot + Quat::from_rotation_y(delta) * (local - pivot));
                let expected = project(next) - project(world);
                worst = worst.max(Vec2::new(flow[0], flow[1]).distance(expected));
                moved += usize::from(expected.length() > 0.5);
                shared += usize::from(co[0] as u32 == 1 << (1 - camera) && co[1] == 1.);
                if step == 2 {
                    assert_eq!([flow[0], flow[1]], [0., 0.]);
                    held += 1;
                }
            }
        }
        eprintln!("laundry {glass:?} camera {camera}, {} {} pocket {i}, {:.1} degrees: {lens} on glass, {interior} through, {revealed} revealed, {moved} moving, {shared} shared, {held} held, worst {worst} px", o.kind.class_name(),o.id,record.angle_radians.to_degrees());
        assert!(
            revealed > 200
                && stationary > 100
                && moved > 100
                && shared > 40
                && held > 30
                && worst < 0.04
        );
        match glass {
            AnnotationGlass::Surface => assert!(lens > 300 && interior == 0),
            AnnotationGlass::Through => assert!(lens == 0 && interior > 300),
        }
    }
}
