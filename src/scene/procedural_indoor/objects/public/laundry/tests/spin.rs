use super::*;
use crate::scene::procedural_indoor::{
    layout::{IndoorLayout, IndoorManifest},
    motion::{self as playback, IndoorMotionConfig, IndoorMotionReport, MotionKind},
    objects::build_object_at_version,
    preparation::SceneGeometry,
};

fn policy(fraction: f32) -> IndoorMotionConfig {
    IndoorMotionConfig {
        washer_spin_fraction: fraction,
        chair_fraction: 0.,
        door_fraction: 0.,
        cabinet_fraction: 0.,
        covering_fraction: 0.,
        appliance_fraction: 0.,
        prop_fraction: 0.,
        cart_fraction: 0.,
        fan_fraction: 0.,
        max_mechanisms: 64,
        ..default()
    }
}

#[test]
fn washer_spin_follows_the_program_and_preserves_parked_geometry() {
    let mut selected = 0;
    let mut mixed = 0;
    let mut half = 0;
    let mut directions = [0; 2];
    let mut speeds = [f32::MAX, 0_f32];
    let mut peak_triangles = 0;
    let mut phases = [0; 2];
    let mut wash_count = 0;
    for kind in [ObjectKind::WashingMachine, ObjectKind::TumbleDryer] {
        for seed in 0..512 {
            let mut o = audit::fixture(kind, seed);
            o.finish_seed = Some(seed / 5);
            let m = Machine::for_object(&o);
            let p = &m.pockets[0];
            let extracting = p.in_spin_extraction(&o, 335);
            assert!(!p.in_spin_extraction(&o, 334));
            if kind == ObjectKind::WashingMachine && p.remaining_minutes > 0 {
                wash_count += 1;
            }
            if !extracting && seed >= 32 {
                continue;
            }
            let build = |f, version| build_object_at_version(&o, Some(&policy(f)), version);
            let full = build(1., 335);
            assert_eq!(full.joints.len(), usize::from(extracting));
            assert!(build(1., 334).joints.is_empty());
            if !extracting {
                let old = build(0., 334);
                for (k, g) in &old.parts {
                    let next = &full.parts[k];
                    assert_eq!(next.positions, g.positions);
                    assert_eq!(next.normals, g.normals);
                    assert_eq!(next.indices, g.indices);
                    assert_eq!(next.uvs, g.uvs);
                }
                assert_eq!(full.parts.len(), old.parts.len());
                continue;
            }
            selected += 1;
            half += build(0.5, 335).joints.len();
            phases[usize::from(p.remaining_minutes > 11)] += 1;
            assert!(
                p.remaining_minutes > 0
                    && p.load_fraction > 0.
                    && kind == ObjectKind::WashingMachine
            );
            let j = &full.joints[0];
            assert_eq!((j.kind, j.washer_pocket), (MotionKind::WasherSpin, Some(0)));
            assert!((2..=3).contains(&j.parts.len()));
            mixed += usize::from(j.parts.len() == 3);
            let mut quadrants = [false; 4];
            let rest = build(0., 335);
            assert!(rest.joints.is_empty());
            let mesh_count =
                |a: &Assembly| a.parts.values().map(|g| g.indices.len() / 3).sum::<usize>();
            assert_eq!(mesh_count(&rest), mesh_count(&full));
            assert_eq!(
                audit::check(&o, &rest).unwrap().triangles,
                mesh_count(&rest)
            );
            peak_triangles = peak_triangles.max(mesh_count(&rest));
            for k in &j.parts {
                assert!(matches!(k.0, Surface::Metal | Surface::Fabric));
                let g = &full.parts[k];
                let parent = &rest.parts[&(k.0, k.1.replace("#joint0", ""))];
                let start = parent
                    .positions
                    .windows(g.positions.len())
                    .position(|v| v == g.positions)
                    .unwrap();
                assert_eq!(&parent.normals[start..start + g.positions.len()], g.normals);
                assert_eq!(&parent.uvs[start..start + g.positions.len()], g.uvs);
                let indices: Vec<_> = parent
                    .indices
                    .iter()
                    .copied()
                    .filter(|&i| (start..start + g.positions.len()).contains(&(i as usize)))
                    .map(|i| i - start as u32)
                    .collect();
                assert_eq!(indices, g.indices);
                if k.0 == Surface::Fabric {
                    let r = p.radius_m * 1.08;

                    for &v in &g.positions {
                        let q = Vec3::from_array(v) - j.pivot;
                        let radial = q.xy().length() / r;
                        assert!(
                            (0.50..=1.00001).contains(&radial)
                                && q.z < -0.099
                                && q.z > -p.depth_m + 0.02
                        );
                        quadrants[(usize::from(q.x > 0.) << 1) + usize::from(q.y > 0.)] = true;
                    }
                }
            }
            assert!(quadrants.into_iter().filter(|v| *v).count() >= 3);
            let turns = j.angle.abs() / TAU;
            speeds = [speeds[0].min(turns), speeds[1].max(turns)];
            directions[usize::from(j.angle > 0.)] += 1;
            let zero = IndoorMotionConfig {
                washer_spin_turns: [0.; 2],
                ..policy(1.)
            };
            assert!(build_object_at_version(&o, Some(&zero), 335)
                .joints
                .is_empty());
        }
    }
    eprintln!("washer spin: 512 washers, {wash_count} running, {selected} extracting, final/rinse {phases:?}, {half} selected at half, {mixed} two-dye loads, directions {directions:?}, turns {speeds:?}, peak {peak_triangles} triangles");
    assert!(selected > 25 && phases.iter().all(|&n| n >= 3) && directions.iter().all(|&n| n >= 8));
    assert!((0.25..0.85).contains(&(mixed as f32 / selected as f32)));
    assert!((0.28..0.72).contains(&(half as f32 / selected as f32)));
    assert!(
        speeds[0] >= 2.5
            && speeds[0] < 4.
            && speeds[1] > 9.
            && speeds[1] <= 10.5
            && peak_triangles <= 3150
    );
}

#[test]
fn washer_spin_sweep_rejects_an_intrusion_and_matches_the_exported_transform() {
    let cfg = policy(1.);
    let mut scene =
        IndoorManifest::generate_with_humans(0, IndoorLayout::Laundromat, 0.65, 0, 0.).unwrap();
    let mut o = (0..256)
        .map(|s| audit::fixture(ObjectKind::WashingMachine, s))
        .find(|o| Machine::for_object(o).pockets[0].in_spin_extraction(o, 335))
        .unwrap();
    o.yaw = 0.73;
    o.position = Vec3::new(-0.8, 0., 0.65);
    let frame = o.transform();
    scene.objects = vec![o];
    scene.indoor_motion = Some(IndoorMotionReport::new(cfg.clone()));
    for obstructed in [false, true] {
        let mut a = build_object_at_version(&scene.objects[0], Some(&cfg), 335);
        let pivot = a.joints[0].pivot;
        if obstructed {
            a.box_part(
                Surface::Metal,
                "washing_machine",
                pivot + Vec3::new(0.10, 0.02, -0.16),
                Vec3::splat(0.017),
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
            r.rejection.as_deref(),
            obstructed.then_some("static_geometry"),
            "{r:?}"
        );
        assert_eq!(
            (report.version, r.object_id, r.laundry_pocket),
            (11, Some(0), Some(0))
        );
        if obstructed {
            assert!(r.rigid_transform_at(0.3).is_none());
            continue;
        }
        assert_eq!(r.semantic_labels, ["clothes", "washing_machine"]);
        assert_eq!(r.interval, [0., 1.]);
        assert!(r.operation_cycle.is_none() && r.swept_bounds.len() == 1);
        let j = &geo.objects[0].joints[0];
        let points = || {
            j.parts
                .iter()
                .flat_map(|k| &geo.objects[0].parts[k].positions)
                .step_by(17)
        };
        for t in [0., 0.81, 0.06, 0.5, 1., 0.] {
            assert_eq!(j.amount(t), t);
            let (lo, hi) = r.swept_bounds[0];
            for &v in points() {
                let local = Vec3::from_array(v);
                let expected = frame.transform_point(
                    pivot + Quat::from_rotation_z(r.angle_radians * t) * (local - pivot),
                );
                let actual = r
                    .rigid_transform_at(t)
                    .unwrap()
                    .transform_point(frame.transform_point(local));
                assert!(
                    actual.abs_diff_eq(expected, 2e-6)
                        && actual.cmpge(lo).all()
                        && actual.cmple(hi).all()
                );
            }
        }
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn washer_spin_admission_in_furnished_laundromats() {
    let mut admitted = 0;
    let mut with_spin = 0;
    for seed in 98500..98548 {
        let mut scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Laundromat, 0.65, 2, 0.)
                .unwrap();
        let ids: Vec<_> = scene
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::WashingMachine)
            .filter(|o| Machine::for_object(o).pockets[0].in_spin_extraction(o, 335))
            .map(|o| o.id)
            .collect();
        if ids.is_empty() {
            continue;
        }
        scene.indoor_motion = Some(IndoorMotionReport::new(policy(1.)));
        let (mut geo, _) = bevy::tasks::block_on(SceneGeometry::build(&scene));
        let start = std::time::Instant::now();
        playback::prepare(&mut scene, &mut geo);
        let proposals = &scene.indoor_motion.as_ref().unwrap().mechanisms;
        assert_eq!(proposals.len(), ids.len());
        let usable: Vec<_> = proposals.iter().filter(|r| r.rejection.is_none()).collect();
        let main: Vec<_> = usable
            .iter()
            .filter_map(|r| r.object_id)
            .filter(|&i| !scene.objects[i].neighbor)
            .collect();
        eprintln!(
            "washer spin room {seed}: {} admitted of {}, main {main:?}, clearance {:?}",
            usable.len(),
            ids.len(),
            start.elapsed()
        );
        with_spin += usize::from(!main.is_empty());
        admitted += usable.len();
        assert!(usable
            .iter()
            .all(|r| r.kind == MotionKind::WasherSpin && ids.contains(&r.object_id.unwrap())));
    }
    assert!(admitted >= 4 && with_spin >= 3);
}
