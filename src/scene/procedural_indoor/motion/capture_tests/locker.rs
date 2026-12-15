use super::*;
use crate::{
    render::semantic::SemanticLabel,
    scene::{
        procedural_indoor::{
            layout::IndoorLayout, motion::IndoorMotionConfig, objects::public::education,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "requires native graphics, including software Vulkan"]
fn locker_motion_replay_opens_a_real_compartment_and_tracks_the_rotating_door() {
    let _session = SAMPLER.lock().unwrap();
    let policy = IndoorMotionConfig {
        cabinet_fraction: 1.,
        operation_return_fraction: 1.,
        max_mechanisms: 64,
        chair_fraction: 0.,
        door_fraction: 0.,
        covering_fraction: 0.,
        appliance_fraction: 0.,
        prop_fraction: 0.,
        cart_fraction: 0.,
        fan_fraction: 0.,
        ..default()
    };
    let modes = vec![
        RenderMode::Color,
        RenderMode::Depth,
        RenderMode::Normal,
        RenderMode::Position,
        RenderMode::Semantic,
        RenderMode::CoVisibility,
        RenderMode::OpticalFlow,
    ];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::LockerRoom,
        indoor_seed: Some(96504),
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
        indoor_motion: Some(serde_json::to_string(&policy).unwrap()),
        render_modes: modes.clone(),
        playback_steps: 6,
        playback_step: 0.25,
        ..default()
    });
    let (r, o, p, bay, tier) = scene
        .indoor_motion
        .as_ref()
        .unwrap()
        .mechanisms
        .iter()
        .filter_map(|r| {
            let [bay, tier] = r.locker_compartment?;
            let o = &scene.objects[r.object_id?];
            let p = education::parameters(o);
            (r.rejection.is_none()
                && !o.neighbor
                && p.front < 2
                && p.bays[bay].angles[tier] == 0.
                && r.angle_radians.abs() > 0.55)
                .then_some((r, o, p, bay, tier))
        })
        .max_by(|a, b| a.0.angle_radians.abs().total_cmp(&b.0.angle_radians.abs()))
        .expect("a closed opaque locker with an admitted excursion");
    let bank = o.transform();
    let local = bank.compute_affine().inverse();
    let side = p.fittings.as_ref().unwrap().handing.latch_side(bay);
    let compartment = &p.bays[bay];
    let front = -o.size.z * 0.5 + p.body_depth_m + p.panel_m;
    let bottom = compartment.levels[tier] + if tier > 0 { p.panel_m * 0.5 } else { 0. };
    let top = compartment.levels[tier + 1]
        - if tier + 1 < compartment.open.len() {
            p.panel_m * 0.5
        } else {
            0.
        };
    let center = Vec3::new(
        compartment.left + compartment.width * 0.5,
        (bottom + top) * 0.5,
        front,
    );
    // Calculate the physical spindle from the installed bank, independently of
    // the serialized runtime transform used for optical flow.
    let pivot = center - Vec3::X * side * compartment.width * 0.5;
    assert!(bank.transform_point(pivot).abs_diff_eq(r.pivot, 2e-5));
    let target = bank.transform_point(center);
    let distance = ((top - bottom).max(compartment.width * 1.8) * 1.35).clamp(0.78, 1.5);
    let shots = [
        Vec3::new(0.12 * side, 0.04, 1.),
        Vec3::new(0.43 * side, 0.13, 0.94),
    ]
    .map(|v| (target + bank.rotation * v * distance, target));
    aim(&mut app, &shots, 55.);
    let c = r.operation_cycle.unwrap();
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
        scene.indoor_motion
    );
    save_color_gallery(&sample, 2, &[0, 1, 2, 4], "ZEROVERSE_LOCKER_REPLAY_PNG");

    let [lo, hi] = sample.aabb.map(Vec3::from_array);
    let rgba = bytemuck::cast_slice::<u8, [f32; 4]>;
    let locker = SemanticLabel::from_label("locker")
        .unwrap()
        .color()
        .to_linear()
        .to_f32_array();
    let decode = |p: &[f32; 4]| lo + (hi - lo) * Vec3::new(p[0], p[1], p[2]);
    let rotate = |v: Vec3, angle: f32| pivot + Quat::from_rotation_y(angle) * (v - pivot);
    for camera in 0..2 {
        let at = |step: usize| &sample.views[step * 2 + camera];
        let start = at(0);
        for (a, b) in [
            (&start.color, &at(5).color),
            (&start.depth, &at(5).depth),
            (&start.normal, &at(5).normal),
            (&start.semantic, &at(5).semantic),
            (&start.position, &at(5).position),
            (&start.co_visibility, &at(5).co_visibility),
        ] {
            assert!(a == b, "same-clock replay on camera {camera}");
        }
        assert!(start.color != at(2).color && start.depth != at(2).depth);
        let from_world = Mat4::from_cols_array_2d(&start.world_from_view).inverse();
        let calibration = start.calibration.as_ref().unwrap();
        let project = |v| {
            Vec2::from_array(
                calibration
                    .project(from_world.transform_point3(v).to_array())
                    .unwrap(),
            )
        };
        let (mut moved, mut dwell, mut shared, mut exposed, mut worst) = (0, 0, 0, 0, 0_f32);
        for (step, t) in times.windows(2).enumerate() {
            let view = at(step);
            assert_eq!(view.calibration, start.calibration);
            assert_eq!(view.world_from_view, start.world_from_view);
            assert!((view.trajectory_progress.unwrap() - t[0]).abs() < 1e-6);
            let angle = r.angle_radians * r.stroke_fraction_at(t[0]);
            let turn = r.angle_radians * r.stroke_fraction_at(t[1]) - angle;
            let open = rgba(&at(2).position);
            for (i, (((s, pos), f), co)) in rgba(&view.semantic)
                .iter()
                .zip(rgba(&view.position))
                .zip(rgba(&view.optical_flow))
                .zip(rgba(&view.co_visibility))
                .enumerate()
            {
                if *s != locker || pos[3] == 0. || f[2] != 1. {
                    continue;
                }
                let world = decode(pos);
                let panel = local.transform_point3(world);
                let rest = rotate(panel, -angle);
                // A door swinging past a right angle presents its inside face
                // to the same camera. Both faces belong to the same leaf.
                let face_distance = (rest.z - front)
                    .abs()
                    .min((rest.z - (front - p.panel_m)).abs());
                if face_distance > 0.0006
                    || (rest.x - center.x).abs() > compartment.width * 0.39
                    || (rest.y - center.y).abs() > (top - bottom) * 0.40
                {
                    continue;
                }
                let next = bank.transform_point(rotate(panel, turn));
                let expected = project(next) - project(world);
                worst = worst.max(expected.distance(Vec2::new(f[0], f[1])));
                moved += usize::from(expected.length() > 0.5);
                shared += usize::from(co[0] as u32 == 1 << (1 - camera) && co[1] == 1.);
                if step == 2 {
                    assert_eq!([f[0], f[1]], [0., 0.]);
                    dwell += 1;
                }
                if step == 0 && open[i][3] != 0. {
                    exposed +=
                        usize::from(local.transform_point3(decode(&open[i])).z < front - 0.06);
                }
            }
        }
        eprintln!("locker optical camera {camera}, object {} [{bay},{tier}], angle {:.1} deg: {moved} moving, {shared} co-visible, {dwell} held, {exposed} revealed, max flow error {worst} px",o.id,r.angle_radians.to_degrees());
        assert!(moved > 120 && shared > 50 && dwell > 50 && exposed > 60 && worst < 0.04);
    }
}
