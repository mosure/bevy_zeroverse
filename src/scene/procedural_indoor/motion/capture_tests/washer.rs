use super::*;
use crate::{
    render::{glass::AnnotationGlass, semantic::SemanticLabel},
    scene::procedural_indoor::{
        motion::{IndoorMotionConfig, MotionKind},
        objects::public::laundry::Machine,
    },
};

#[test]
#[ignore = "requires native graphics, including software Vulkan"]
fn washer_spin_replay_surface() {
    replay(AnnotationGlass::Surface);
}

#[test]
#[ignore = "requires native graphics, including software Vulkan"]
fn washer_spin_replay_through() {
    replay(AnnotationGlass::Through);
}

fn replay(glass: AnnotationGlass) {
    let _session = SAMPLER.lock().unwrap();
    let policy = IndoorMotionConfig {
        washer_spin_fraction: 1.,
        washer_spin_turns: [2.375; 2],
        appliance_fraction: 0.,
        chair_fraction: 0.,
        door_fraction: 0.,
        cabinet_fraction: 0.,
        covering_fraction: 0.,
        prop_fraction: 0.,
        cart_fraction: 0.,
        fan_fraction: 0.,
        max_mechanisms: 64,
        ..default()
    };
    let seed = 98501;
    let (mut app, room, modes) = super::laundry::load_room(seed, &policy, glass, 5);
    let record = room
        .indoor_motion
        .as_ref()
        .unwrap()
        .mechanisms
        .iter()
        .filter(|r| r.kind == MotionKind::WasherSpin && r.rejection.is_none())
        .find(|r| !room.objects[r.object_id.unwrap()].neighbor)
        .expect("admitted washer in main room");
    let o = &room.objects[record.object_id.unwrap()];
    let m = Machine::for_object(o);
    let p = &m.pockets[record.laundry_pocket.unwrap()];
    let center = Vec3::new(0., p.center_y_m, m.front_z_m);
    let frame = o.transform();
    let target = frame.transform_point(center - Vec3::Z * 0.045);
    let shots = [Vec3::new(0.08, 0.16, 3.8), Vec3::new(-1.35, 0.48, 3.65)]
        .map(|v| (target + frame.rotation * v * p.radius_m, target));
    aim(&mut app, &shots, 48.);
    let times = [0., 0.026, 0.103, 0.061, 0.];
    let sample = capture(&mut app, times[1..].to_vec(), modes);
    assert_eq!(sample.views.len(), 2 * times.len());
    assert_eq!(
        sample.indoor.as_ref().unwrap().indoor_motion,
        room.indoor_motion
    );
    save_color_gallery(&sample, 2, &[0, 1, 2, 3], "ZEROVERSE_WASHER_REPLAY_PNG");
    let [lo, hi] = sample.aabb.map(Vec3::from_array);
    let rgba = bytemuck::cast_slice::<u8, [f32; 4]>;
    let station = SemanticLabel::WashingMachine
        .color()
        .to_linear()
        .to_f32_array();
    let clothes = SemanticLabel::Clothes.color().to_linear().to_f32_array();
    let inverse = frame.compute_affine().inverse();
    for camera in 0..2 {
        let at = |s: usize| &sample.views[s * 2 + camera];
        let first = at(0);
        let rewind = at(times.len() - 1);
        for (a, b) in [
            (&first.color, &rewind.color),
            (&first.depth, &rewind.depth),
            (&first.normal, &rewind.normal),
            (&first.position, &rewind.position),
            (&first.semantic, &rewind.semantic),
            (&first.co_visibility, &rewind.co_visibility),
        ] {
            assert!(
                a == b,
                "absolute-time optical replay for seed {seed} camera {camera}"
            );
        }
        let view_from_world = Mat4::from_cols_array_2d(&first.world_from_view).inverse();
        let project = |v| {
            Vec2::from_array(
                first
                    .calibration
                    .as_ref()
                    .unwrap()
                    .project(view_from_world.transform_point3(v).to_array())
                    .unwrap(),
            )
        };
        let (mut fabric, mut basket, mut lens, mut cabinet, mut shared, mut changed, mut max_error) =
            (0, 0, 0, 0, 0, 0, 0_f32);
        for (s, t) in times.windows(2).enumerate() {
            let v = at(s);
            assert_eq!(v.calibration, first.calibration);
            assert_eq!(v.world_from_view, first.world_from_view);
            let turn = Quat::from_rotation_z(record.angle_radians * (t[1] - t[0]));
            let (color, next_color) = (rgba(&v.color), rgba(&at(s + 1).color));
            let labels = rgba(&v.semantic);
            let flow = rgba(&v.optical_flow);
            let co = rgba(&v.co_visibility);
            for (i, pos) in rgba(&v.position)
                .iter()
                .enumerate()
                .filter(|(_, p)| p[3] != 0.)
            {
                let world = lo + (hi - lo) * Vec3::new(pos[0], pos[1], pos[2]);
                let q = inverse.transform_point3(world) - center;
                let radius = q.xy().length() / p.radius_m;
                let face = labels[i] == station;
                let sight = face && (0.015..0.0331).contains(&q.z) && radius < 0.67;
                let shell = face && q.z.abs() < 0.00015 && (1.04..1.23).contains(&radius);
                let interior = (-p.depth_m - 0.0073..-0.047).contains(&q.z) && radius < 1.081;
                if (sight || interior)
                    && (0..3).any(|c| (color[i][c] - next_color[i][c]).abs() > 0.005)
                {
                    changed += 1;
                }
                if flow[i][2] != 1. {
                    continue;
                }
                let observed = Vec2::new(flow[i][0], flow[i][1]);
                if sight || shell {
                    assert!(
                        observed.length() < 0.002,
                        "stationary glass or fascia with optical flow"
                    );
                    lens += usize::from(sight);
                    cabinet += usize::from(shell);
                } else if interior && (face || labels[i] == clothes) {
                    let expected =
                        project(frame.transform_point(center + turn * q)) - project(world);
                    max_error = max_error.max(observed.distance(expected));
                    if expected.length() > 1. {
                        fabric += usize::from(labels[i] == clothes);
                        basket += usize::from(face);
                        shared +=
                            usize::from(co[i][0] as u32 == 1 << (1 - camera) && co[i][1] == 1.);
                    }
                }
            }
        }
        eprintln!("washer spin {glass:?} seed {seed} object {} camera {camera}: {fabric} fabric, {basket} metal, {lens} glass, {cabinet} fascia, {shared} cross-view, {changed} optical changes, worst {max_error:.5} px",o.id);
        assert!(changed > 200 && cabinet > 100);
        match glass {
            AnnotationGlass::Surface => assert!(lens > 1000 && fabric == 0 && basket == 0),
            AnnotationGlass::Through => assert!(
                lens == 0 && fabric > 150 && basket > 350 && shared > 200 && max_error < 0.04
            ),
        }
    }
}
