//! The same optical room replayed with both supported glass annotation policies.
use super::*;
use crate::{
    render::{glass::AnnotationGlass, semantic::SemanticLabel},
    scene::{
        procedural_indoor::{
            architecture::facade::SashHinge, layout::IndoorLayout, motion::IndoorMotionConfig,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "requires native graphics, including software Vulkan"]
fn window_sash_replay_surface() {
    replay(AnnotationGlass::Surface);
}

#[test]
#[ignore = "requires native graphics, including software Vulkan"]
fn window_sash_replay_through() {
    replay(AnnotationGlass::Through);
}

fn replay(glass_policy: AnnotationGlass) {
    let _session = SAMPLER.lock().unwrap();
    let policy = IndoorMotionConfig {
        window_sash_fraction: 1.,
        operation_return_fraction: 1.,
        max_mechanisms: 64,
        chair_fraction: 0.,
        door_fraction: 0.,
        cabinet_fraction: 0.,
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
        indoor_layout: IndoorLayout::OpenOffice,
        indoor_seed: Some(97509),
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
        annotation_glass: glass_policy,
        render_modes: modes.clone(),
        playback_steps: 6,
        playback_step: 0.25,
        ..default()
    });
    let envelope = scene.envelope.as_ref().unwrap();
    let (r, wall, facade, glass, pane) = scene
        .indoor_motion
        .as_ref()
        .unwrap()
        .mechanisms
        .iter()
        .filter_map(|r| {
            let sash = r.window_sash?;
            if r.rejection.is_some() {
                return None;
            }
            envelope.walls.iter().find_map(|w| {
                let f = w.facade.as_ref()?;
                f.openings.iter().find_map(|o| {
                    let glass = o.glazing.as_ref()?;
                    let center = envelope
                        .wall_transform(w.edge)
                        .transform_point(((o.min + o.max) * 0.5).extend(-f.recess));
                    (glass.identity == sash.glazing_id
                        && center.abs_diff_eq(sash.opening_center_m, 2e-5))
                    .then(|| {
                        (
                            r,
                            envelope.wall_transform(w.edge),
                            f,
                            glass,
                            f.pane_installations(o)[sash.pane_index],
                        )
                    })
                })
            })
        })
        .max_by(|a, b| a.0.angle_radians.abs().total_cmp(&b.0.angle_radians.abs()))
        .unwrap_or_else(|| {
            panic!(
                "room {} installed sash records {:?}",
                scene.seed,
                scene
                    .indoor_motion
                    .as_ref()
                    .unwrap()
                    .mechanisms
                    .iter()
                    .map(|r| (r.window_sash, &r.rejection))
                    .collect::<Vec<_>>()
            )
        });
    let stock = facade.joinery.as_ref().unwrap();
    let lo = pane.min + 0.004;
    let hi = pane.max - 0.004;
    let center = (lo + hi) * 0.5;
    let front = 0.006 + stock.sash_depth_m * 0.5;
    let back = (0.006 - stock.sash_depth_m * 0.5).min(-glass.thickness_m);
    let (pin, axis) = match pane.hinge {
        SashHinge::LeftCasement => (Vec3::new(lo.x, center.y, front), Vec3::NEG_Y),
        SashHinge::RightCasement => (Vec3::new(hi.x, center.y, front), Vec3::Y),
        SashHinge::TopAwning => (Vec3::new(center.x, hi.y, back), Vec3::X),
        SashHinge::BottomHopper => (Vec3::new(center.x, lo.y, front), Vec3::X),
        SashHinge::Fixed => unreachable!(),
    };
    let seat = wall * Transform::from_xyz(0., 0., -facade.recess);
    let world_pin = seat.transform_point(pin);
    let world_axis = wall.rotation * axis;
    assert!(world_pin.abs_diff_eq(r.pivot, 3e-5) && world_axis.abs_diff_eq(r.axis, 2e-6));
    let pose = |angle| {
        seat * Transform::from_translation(pin)
            * Transform::from_rotation(Quat::from_axis_angle(axis, angle))
            * Transform::from_translation(-pin)
    };
    let target = pose(pane.swing_radians).transform_point(center.extend(0.));
    let distance = (hi - lo).max_element().clamp(0.65, 1.55) * 1.18;
    let shots = [Vec3::new(0.48, 0.10, 0.95), Vec3::new(-0.31, -0.11, 0.93)]
        .map(|v| (target + wall.rotation * v * distance, target));
    aim(&mut app, &shots, 56.);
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
    assert_eq!(sample.annotation_glass, glass_policy);
    assert_eq!(
        sample.indoor.as_ref().unwrap().indoor_motion,
        scene.indoor_motion
    );
    save_color_gallery(&sample, 2, &[0, 1, 2, 4], "ZEROVERSE_SASH_REPLAY_PNG");
    let [lower, upper] = sample.aabb.map(Vec3::from_array);
    let decode = |p: &[f32; 4]| lower + (upper - lower) * Vec3::new(p[0], p[1], p[2]);
    let rgba = bytemuck::cast_slice::<u8, [f32; 4]>;
    let window = SemanticLabel::Window.color().to_linear().to_f32_array();
    // This installed unit has opaque ceramic stripes on the interior glass face.
    // Evaluate the glass and the fired coating separately in physical wall metres.
    assert_eq!(glass.treatment, 6);
    let central = |p: Vec2| (p - center).abs().cmplt((hi - lo) * 0.28).all();
    let clear = |p: Vec2| {
        let phase = p.y.rem_euclid(glass.pitch_m);
        central(p)
            && (p.y < glass.band_m.x - 0.002
                || p.y > glass.band_m.y + 0.002
                || (phase > glass.pitch_m * glass.duty + 0.002 && phase < glass.pitch_m - 0.002))
    };
    for (camera, &(eye, _)) in shots.iter().enumerate() {
        let at = |i: usize| &sample.views[2 * i + camera];
        let start = at(0);
        for (a, b) in [
            (&start.color, &at(5).color),
            (&start.depth, &at(5).depth),
            (&start.position, &at(5).position),
            (&start.normal, &at(5).normal),
            (&start.semantic, &at(5).semantic),
            (&start.co_visibility, &at(5).co_visibility),
        ] {
            assert!(a == b, "same-clock {glass_policy:?} replay camera {camera}");
        }
        assert!(start.color != at(2).color && start.depth != at(2).depth);
        let from_world = Mat4::from_cols_array_2d(&start.world_from_view).inverse();
        let calibration = start.calibration.as_ref().unwrap();
        let project = |p| {
            Vec2::from_array(
                calibration
                    .project(from_world.transform_point3(p).to_array())
                    .unwrap(),
            )
        };
        let (
            mut glass_hits,
            mut background,
            mut rails,
            mut ceramic,
            mut moving,
            mut held,
            mut shared,
            mut worst,
        ) = (0, 0, 0, 0, 0, 0, 0, 0_f32);
        for (step, t) in times.windows(2).enumerate() {
            let view = at(step);
            assert_eq!(view.world_from_view, start.world_from_view);
            assert_eq!(view.calibration, start.calibration);
            let angle = r.window_sash_angle_at(t[0]).unwrap();
            let next = r.window_sash_angle_at(t[1]).unwrap();
            let inverse = pose(angle).compute_affine().inverse();
            let camera_in_leaf = inverse.transform_point3(eye);
            for (((s, p), flow), co) in rgba(&view.semantic)
                .iter()
                .zip(rgba(&view.position))
                .zip(rgba(&view.optical_flow))
                .zip(rgba(&view.co_visibility))
            {
                if p[3] == 0. {
                    continue;
                }
                let world = decode(p);
                let point = inverse.transform_point3(world);
                // Follow each observed camera ray back through the central clear aperture.
                // A valid through-glass hit crosses the opening before hitting the exterior.
                if point.z < -0.06 {
                    let u = camera_in_leaf.z / (camera_in_leaf.z - point.z);
                    let cross = camera_in_leaf.lerp(point, u).truncate();
                    if clear(cross) {
                        background += 1;
                    }
                }
                if *s != window {
                    continue;
                }
                let xy = point.truncate();
                let phase = xy.y.rem_euclid(glass.pitch_m);
                let deposited = central(xy)
                    && (glass.band_m.x + 0.002..glass.band_m.y - 0.002).contains(&xy.y)
                    && (0.002..glass.pitch_m * glass.duty - 0.002).contains(&phase)
                    && (point.z - 0.0011).abs() < 0.0002;
                let glass_face =
                    clear(xy) && point.z.abs().min((point.z + glass.thickness_m).abs()) < 0.0002;
                let inset = (xy - lo).min(hi - xy).min_element();
                let rail = (0.003..0.011).contains(&inset) && (point.z - front).abs() < 0.0005;
                glass_hits += usize::from(glass_face);
                rails += usize::from(rail);
                ceramic += usize::from(deposited);
                if !(glass_face || deposited || rail) || flow[2] != 1. {
                    continue;
                }
                let predicted = pose(next).transform_point(point);
                let delta = project(predicted) - project(world);
                worst = worst.max(delta.distance(Vec2::new(flow[0], flow[1])));
                moving += usize::from(delta.length() > 0.2);
                shared += usize::from(co[0] as u32 == 1 << (1 - camera) && co[1] == 1.);
                if step == 2 {
                    assert_eq!([flow[0], flow[1]], [0., 0.]);
                    held += 1;
                }
            }
        }
        eprintln!("{glass_policy:?} camera {camera}, {:?}, {:.2} deg excursion: {glass_hits} glass, {background} beyond clear pane, {rails} rails, {ceramic} opaque frit, {moving} moving, {held} held, {shared} co-visible, max flow error {worst} px",pane.hinge,r.angle_radians.to_degrees());
        assert!(
            ceramic > 100 && rails > 75 && moving > 65 && held > 20 && shared > 25 && worst < 0.04
        );
        match glass_policy {
            AnnotationGlass::Surface => assert!(glass_hits > 800 && background == 0),
            AnnotationGlass::Through => assert!(glass_hits == 0 && background > 800),
        }
    }
}
