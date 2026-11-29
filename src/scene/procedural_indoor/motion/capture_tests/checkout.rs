use super::*;
use crate::{
    render::semantic::SemanticLabel,
    scene::{
        procedural_indoor::{
            layout::IndoorLayout,
            motion::{IndoorMotionConfig, MotionKind},
            objects::public::{checkout_station, retail::checkout::till::CashDrawer},
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "requires native graphics, including software Vulkan"]
fn cashier_drawer_replay_exposes_stock_and_tracks_it_through_the_return() {
    let _session = SAMPLER.lock().unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Depth,
        RenderMode::Normal,
        RenderMode::Position,
        RenderMode::Semantic,
        RenderMode::CoVisibility,
        RenderMode::OpticalFlow,
    ];
    let policy = IndoorMotionConfig {
        cabinet_fraction: 1.,
        operation_return_fraction: 1.,
        max_mechanisms: 64,
        chair_fraction: 0.,
        door_fraction: 0.,
        covering_fraction: 0.,
        fan_fraction: 0.,
        appliance_fraction: 0.,
        prop_fraction: 0.,
        cart_fraction: 0.,
        ..default()
    };
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::GroceryStore,
        indoor_seed: Some(93017),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        num_cameras: 2,
        width: 224.,
        height: 224.,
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
    let (m, o, till) = scene
        .indoor_motion
        .as_ref()
        .unwrap()
        .mechanisms
        .iter()
        .find_map(|m| {
            let o = &scene.objects[m.object_id?];
            let till = CashDrawer::sample(o, checkout_station(o)?, scene.generator_version)?;
            (m.kind == MotionKind::Cabinet
                && m.rejection.is_none()
                && !o.neighbor
                && m.translation_m.length() > 0.18
                && m.semantic_labels.iter().any(|l| l == "paper"))
            .then_some((m, o, till))
        })
        .expect("a staffed checkout with an admitted, stocked till");
    let world = o.transform();
    let local = world.compute_affine().inverse();
    let front = world.transform_point(till.front);
    let shots = [Vec3::new(-0.29, 0.51, -0.82), Vec3::new(0.21, 0.58, -0.72)]
        .map(|eye| (front + world.rotation * eye, front + m.translation_m * 0.36));
    aim(&mut app, &shots, 49.);
    let cycle = m.operation_cycle.unwrap();
    let times = [
        0.,
        (cycle.starts_at + cycle.reaches_stop_at) * 0.5,
        cycle.reaches_stop_at,
        cycle.leaves_stop_at,
        1.,
        0.,
    ];
    let sample = capture(&mut app, times[1..].to_vec(), modes);
    assert_eq!(
        sample.indoor.as_ref().unwrap().indoor_motion,
        scene.indoor_motion
    );
    assert_eq!(sample.views.len(), 2 * times.len());
    save_color_gallery(&sample, 2, &[0, 1, 2, 4], "ZEROVERSE_CHECKOUT_REPLAY_PNG");
    let [lo, hi] = sample.aabb.map(Vec3::from_array);
    let rgba = bytemuck::cast_slice::<u8, [f32; 4]>;
    let class = |name| {
        SemanticLabel::from_label(name)
            .unwrap()
            .color()
            .to_linear()
            .to_f32_array()
    };
    let paper = class("paper");
    let counter = class("counter");
    for cam in 0..2 {
        let at = |s: usize| &sample.views[s * 2 + cam];
        let start = at(0);
        let from_world = Mat4::from_cols_array_2d(&start.world_from_view).inverse();
        let project = |world| {
            Vec2::from_array(
                start
                    .calibration
                    .as_ref()
                    .unwrap()
                    .project(from_world.transform_point3(world).to_array())
                    .unwrap(),
            )
        };
        assert!(at(2).color != start.color && at(2).depth != start.depth);
        for b in [at(4), at(5)] {
            for (l, r) in [
                (&start.color, &b.color),
                (&start.depth, &b.depth),
                (&start.normal, &b.normal),
                (&start.position, &b.position),
                (&start.semantic, &b.semantic),
                (&start.co_visibility, &b.co_visibility),
            ] {
                assert!(l == r, "rest replay camera {cam}");
            }
        }
        let (
            mut moved,
            mut stationary,
            mut shared,
            mut dwell,
            mut revealed,
            mut covered,
            mut worst,
        ) = (0, 0, 0, 0, 0, 0, 0_f32);
        for (i, pair) in times.windows(2).enumerate() {
            let v = at(i);
            assert_eq!(v.calibration, start.calibration);
            assert_eq!(v.world_from_view, start.world_from_view);
            let offset = m.translation_m * m.stroke_fraction_at(pair[0]);
            let delta = m.translation_m * m.stroke_fraction_at(pair[1]) - offset;
            for (((pos, sem), flow), vis) in rgba(&v.position)
                .iter()
                .zip(rgba(&v.semantic))
                .zip(rgba(&v.optical_flow))
                .zip(rgba(&v.co_visibility))
            {
                if pos[3] == 0. || flow[2] != 1. {
                    continue;
                }
                let p = lo + (hi - lo) * Vec3::new(pos[0], pos[1], pos[2]);
                let rest = local.transform_point3(p - offset) - till.front;
                let live = local.transform_point3(p) - till.front;
                let face = *sem == counter
                    && (rest.z + 0.007).abs() < 0.0005
                    && rest.x.abs() < till.width * 0.43
                    && rest.y.abs() < till.height * 0.40;
                let load = *sem == paper
                    && rest.x.abs() < till.width * 0.49
                    && rest.y.abs() < till.height * 0.5
                    && (0.01..0.45).contains(&rest.z);
                let fixed = *sem == counter
                    && (live.z + 0.010).abs() < 0.0005
                    && live.x.abs() < till.width * 0.4
                    && (-0.19..-0.075).contains(&live.y);
                if !(face || load || fixed) {
                    continue;
                }
                let expected = if fixed {
                    Vec2::ZERO
                } else {
                    project(p + delta) - project(p)
                };
                worst = worst.max(expected.distance(Vec2::new(flow[0], flow[1])));
                moved += usize::from(!fixed && expected.length() > 0.5);
                stationary += usize::from(fixed);
                shared += usize::from(!fixed && vis[0] as u32 == 1 << (1 - cam) && vis[1] == 1.);
                if i == 2 && !fixed {
                    assert_eq!([flow[0], flow[1]], [0., 0.]);
                    dwell += 1;
                }
                revealed += usize::from(load && i == 2);
                covered += usize::from(load && i == 0);
            }
        }
        eprintln!("checkout {} camera {cam}: {moved} moving samples, {stationary} fixed, {shared} co-visible, {dwell} held, paper {covered} closed / {revealed} open, worst flow error {worst} px",o.id);
        assert!(
            moved > 100
                && stationary > 100
                && shared > 100
                && dwell > 100
                && revealed > 40
                && covered == 0
                && worst < 0.04
        );
    }
}
