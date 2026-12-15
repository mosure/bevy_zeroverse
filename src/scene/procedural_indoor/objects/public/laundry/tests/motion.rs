use super::*;
use crate::scene::procedural_indoor::{
    layout::{IndoorLayout, IndoorManifest},
    motion::{self as playback, IndoorMotionConfig, IndoorMotionReport, MotionKind},
    objects::build_object_at_version,
    preparation::SceneGeometry,
};

fn policy(fraction: f32) -> IndoorMotionConfig {
    IndoorMotionConfig {
        appliance_fraction: fraction,
        operation_return_fraction: 1.,
        chair_fraction: 0.,
        door_fraction: 0.,
        cabinet_fraction: 0.,
        covering_fraction: 0.,
        prop_fraction: 0.,
        cart_fraction: 0.,
        fan_fraction: 0.,
        max_mechanisms: 64,
        ..default()
    }
}

#[test]
fn laundry_door_selection_follows_each_pocket_interlock_and_preserves_parked_meshes() {
    let mut eligible = 0;
    let mut selected_half = 0;
    let mut running = 0;
    let mut upper = 0;
    let mut split_stack = 0;
    let mut hands = [0; 2];
    for (bank, kind) in [ObjectKind::WashingMachine, ObjectKind::TumbleDryer]
        .into_iter()
        .enumerate()
    {
        for seed in bank as u64 * 64..(bank as u64 + 1) * 64 {
            let mut o = audit::fixture(kind, seed);
            o.finish_seed = Some(seed);
            let m = Machine::for_object(&o);
            let build = |f: f32, version| build_object_at_version(&o, Some(&policy(f)), version);
            let parked = build(0., door::VERSION);
            let full = build(1., door::VERSION);
            let half = build(0.5, door::VERSION);
            assert!(parked.joints.is_empty() && build(1., door::VERSION - 1).joints.is_empty());
            let candidates: Vec<_> = m
                .pockets
                .iter()
                .enumerate()
                .filter(|(_, p)| p.remaining_minutes == 0)
                .map(|(i, _)| i)
                .collect();
            let pockets = |a: &Assembly| {
                a.joints
                    .iter()
                    .map(|j| j.hinged_panel.as_ref().unwrap().source.laundry().unwrap())
                    .collect::<Vec<_>>()
            };
            assert_eq!(pockets(&full), candidates);
            assert!(pockets(&half).iter().all(|i| candidates.contains(i)));
            let tris = |a: &Assembly| a.parts.values().map(|g| g.indices.len()).sum::<usize>();
            assert_eq!(tris(&full), tris(&parked));
            selected_half += half.joints.len();
            running += m.pockets.len() - candidates.len();
            eligible += candidates.len();
            split_stack += usize::from(m.pockets.len() == 2 && candidates.len() == 1);
            for (j, i) in full.joints.iter().zip(candidates) {
                hands[usize::from(m.hinge_right)] += 1;
                upper += usize::from(i > 0);
                assert_eq!(j.kind, MotionKind::Appliance);
                assert_eq!(j.angle > 0., m.hinge_right);
                assert!((18.99..=112.01).contains(&j.angle.abs().to_degrees()));
                assert!(j.parts.iter().any(|(s, _)| *s == Surface::ContainerGlass));
                for k in &j.parts {
                    assert_eq!(part_label(&k.1), kind.class_name());
                    let key =
                        k.1.replace(&format!("#joint{}", playback::tag(&k.1).unwrap()), "");
                    let rest = &parked.parts[&(k.0, key)];
                    let g = &full.parts[k];
                    let at = rest
                        .positions
                        .windows(g.positions.len())
                        .position(|v| v == g.positions)
                        .unwrap();
                    assert_eq!(rest.normals[at..at + g.normals.len()], g.normals);
                    assert_eq!(rest.uvs[at..at + g.uvs.len()], g.uvs);
                }
            }
        }
    }
    eprintln!("128 laundry machines: {eligible} idle pockets, {selected_half} selected at half, {running} interlocked, {upper} upper pockets, hinge hands {hands:?}");
    assert!(running > 50 && upper > 8 && split_stack > 5 && hands.iter().all(|&n| n > 18));
    assert!((0.32..0.68).contains(&(selected_half as f32 / eligible as f32)));
}

#[test]
fn laundry_door_sweep_shortens_in_a_tight_aisle_and_refuses_a_blocked_latch() {
    let mut scene =
        IndoorManifest::generate_with_humans(0, IndoorLayout::Laundromat, 0.65, 0, 0.).unwrap();
    let mut o = (0..100)
        .map(|seed| audit::fixture(ObjectKind::WashingMachine, seed))
        .find(|o| Machine::for_object(o).pockets[0].remaining_minutes == 0)
        .unwrap();
    o.yaw = 0.71;
    o.position = Vec3::new(1.2, 0., -0.66);
    let tf = o.transform();
    let p = Machine::for_object(&o);
    let base = p.pockets[0].center_y_m;
    let config = policy(1.);
    scene.objects = vec![o];
    scene.indoor_motion = Some(IndoorMotionReport::new(config.clone()));
    for (gap, expected) in [
        (None, "requested"),
        (Some(0.115), "shortened"),
        (Some(0.0003), "static_geometry"),
    ] {
        let mut a = build_object_at_version(&scene.objects[0], Some(&config), door::VERSION);
        if let Some(gap) = gap {
            let z = a.joints[0]
                .parts
                .iter()
                .flat_map(|key| &a.parts[key].positions)
                .map(|p| p[2])
                .fold(f32::NEG_INFINITY, f32::max);
            // Even an obstruction within the same cabinet remains an obstacle.
            a.box_part(
                Surface::Metal,
                "washing_machine",
                Vec3::new(0., base, z + gap + 0.006),
                Vec3::new(2., 1., 0.012),
                0.,
            );
        }
        let mut geo = SceneGeometry {
            architecture: default(),
            objects: vec![a],
            humans: vec![],
        };
        playback::prepare(&mut scene, &mut geo);
        let report = scene.indoor_motion.as_ref().unwrap();
        let r = &report.mechanisms[0];
        assert_eq!(
            r.rejection
                .as_deref()
                .or(r.adaptation.as_deref())
                .unwrap_or("requested"),
            expected,
            "{r:?}"
        );
        assert_eq!(
            (report.version, r.laundry_pocket, r.object_id),
            (10, Some(0), Some(0))
        );
        assert_eq!(r.semantic_labels, ["washing_machine"]);
        if r.rejection.is_some() {
            assert!(r.swept_bounds.is_empty() && r.rigid_transform_at(0.5).is_none());
            continue;
        }
        let j = &geo.objects[0].joints[0];
        let cycle = r.operation_cycle.unwrap();
        assert_eq!(
            r.rigid_transform_at(cycle.reaches_stop_at),
            r.rigid_transform_at(cycle.leaves_stop_at)
        );
        assert_eq!(r.rigid_transform_at(0.), r.rigid_transform_at(1.));
        for step in 0..=24 {
            let t = step as f32 / 24.;
            for point in j
                .parts
                .iter()
                .flat_map(|key| &geo.objects[0].parts[key].positions)
                .step_by(13)
            {
                let v = Vec3::from_array(*point);
                let q = tf.transform_point(j.transform(j.amount(t)).transform_point(v));
                assert!(r
                    .rigid_transform_at(t)
                    .unwrap()
                    .transform_point(tf.transform_point(v))
                    .abs_diff_eq(q, 2e-6));
                assert!(r
                    .swept_bounds
                    .iter()
                    .any(|&(lo, hi)| q.cmpge(lo).all() && q.cmple(hi).all()));
            }
        }
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn laundry_door_admission_in_furnished_laundromats() {
    let mut total = [0; 2];
    let mut rooms = 0;
    for seed in 98500..98506 {
        let mut scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Laundromat, 0.65, 2, 0.2)
                .unwrap();
        scene.indoor_motion = Some(IndoorMotionReport::new(policy(1.)));
        let (mut geo, _) = bevy::tasks::block_on(SceneGeometry::build(&scene));
        let start = std::time::Instant::now();
        playback::prepare(&mut scene, &mut geo);
        let elapsed = start.elapsed();
        let mut counts = [0; 2];
        for r in &scene.indoor_motion.as_ref().unwrap().mechanisms {
            let Some(i) = r.laundry_pocket else { continue };
            let p = Machine::for_object(&scene.objects[r.object_id.unwrap()]);
            assert_eq!(p.pockets[i].remaining_minutes, 0);
            counts[usize::from(r.rejection.is_some())] += 1;
        }
        rooms += usize::from(counts[0] > 0);
        total[0] += counts[0];
        total[1] += counts[1];
        eprintln!(
            "laundromat {seed}: {} admitted, {} blocked, clearance {elapsed:?}",
            counts[0], counts[1]
        );
    }
    assert!(
        rooms >= 4 && total[0] >= 10,
        "{rooms} furnished rooms with travel: {total:?}"
    );
}
