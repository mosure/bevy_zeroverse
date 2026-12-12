use super::*;
use crate::scene::procedural_indoor::{
    layout::{IndoorLayout, IndoorManifest},
    motion::{self as playback, IndoorMotionConfig, IndoorMotionReport, MotionKind},
    objects::{build_object_at_version, part_label},
    preparation::SceneGeometry,
};

fn policy(fraction: f32) -> IndoorMotionConfig {
    IndoorMotionConfig {
        cabinet_fraction: fraction,
        chair_fraction: 0.,
        door_fraction: 0.,
        fan_fraction: 0.,
        covering_fraction: 0.,
        prop_fraction: 0.,
        cart_fraction: 0.,
        appliance_fraction: 0.,
        max_mechanisms: 64,
        operation_return_fraction: 1.,
        ..default()
    }
}

#[test]
fn locker_motion_selects_distinct_compartments_without_bias_to_first_bays_or_low_tiers() {
    let mut counts = [0; 3];
    let mut pairs = 0;
    let mut hands = [0; 2];
    let mut fronts = [0; 4];
    let mut ends = [0; 2];
    let mut high = 0;
    for seed in 0..256 {
        let o = audit::fixture(ObjectKind::Locker, seed);
        let p = parameters(&o);
        let selected = |fraction, version| {
            let a = Assembly {
                motion_policy: Some(policy(fraction)),
                ..default()
            };
            let visit = operation::Visit::sample(&a, &o, &p, version);
            let mut cells = Vec::new();
            for (bay, b) in p.bays.iter().enumerate() {
                for tier in 0..b.angles.len() {
                    if visit.is_some_and(|v| v.includes([bay, tier])) {
                        cells.push([bay, tier]);
                    }
                }
            }
            cells
        };
        assert!(selected(0., OPERATING_VERSION).is_empty());
        assert!(selected(1., OPERATING_VERSION - 1).is_empty());
        let full = selected(1., OPERATING_VERSION);
        let half = selected(0.5, OPERATING_VERSION);
        assert!(half.is_empty() || half == full);
        counts[0] += usize::from(!full.is_empty());
        counts[1] += usize::from(!half.is_empty());
        assert_eq!(p.front == 3, full.is_empty());
        if full.is_empty() {
            continue;
        }
        assert!(full.len() <= 2);
        if full.len() == 2 {
            assert!(p.compartments() >= 6 && full[0] != full[1]);
            pairs += 1;
        }
        fronts[p.front as usize] += 1;
        for &[bay, tier] in &full {
            hands[usize::from(p.fittings.as_ref().unwrap().handing.latch_side(bay) > 0.)] += 1;
            ends[0] += usize::from(bay == 0);
            ends[1] += usize::from(bay + 1 == p.bays.len());
            high += usize::from(tier >= 2);
        }
        // The batch split preserves the actual optical mesh, not just the recipe.
        if seed < 32 {
            let parked = build_object_at_version(&o, None, OPERATING_VERSION);
            let active = build_object_at_version(&o, Some(&policy(1.)), OPERATING_VERSION);
            assert_eq!(active.joints.len(), full.len());
            for j in &active.joints {
                let leaf = j.hinged_panel.as_ref().unwrap();
                assert!(
                    full.contains(&leaf.source.locker().unwrap()) && j.kind == MotionKind::Cabinet
                );
                for k in &j.parts {
                    assert_eq!(part_label(&k.1), "locker");
                    let key = (
                        k.0,
                        k.1.replace(&format!("#joint{}", playback::tag(&k.1).unwrap()), ""),
                    );
                    let rest = &parked.parts[&key];
                    let g = &active.parts[k];
                    // The parked batch contains one uninterrupted copy of this mesh.
                    let i = rest
                        .positions
                        .windows(g.positions.len())
                        .position(|pts| pts == g.positions)
                        .expect("same physical leaf in the merged stationary mesh");
                    assert_eq!(rest.normals[i..i + g.normals.len()], g.normals);
                    assert_eq!(rest.uvs[i..i + g.uvs.len()], g.uvs);
                    assert!(rest
                        .indices
                        .windows(g.indices.len())
                        .any(|ix| ix.iter().zip(&g.indices).all(|(&a, &b)| a == b + i as u32)));
                }
            }
            counts[2] += 1;
        }
    }
    assert!(fronts[..3].iter().all(|&n| n > 35) && hands.iter().all(|&n| n > 50));
    assert!(counts[0] > 160 && (65..125).contains(&counts[1]) && pairs > 12);
    assert!(ends.iter().all(|&n| n > 25) && high > 10 && counts[2] > 14);
    eprintln!("256 locker banks: {} eligible, {} selected at half, {pairs} paired visits, hands {hands:?}, edge bays {ends:?}, upper tiers {high}",counts[0],counts[1]);
}

#[test]
fn locker_motion_hinge_respects_obstructions_and_exports_the_actual_compartment() {
    let mut scene =
        IndoorManifest::generate_with_humans(15, IndoorLayout::LockerRoom, 0.65, 0, 0.).unwrap();
    let (mut o, a) = (0..80)
        .find_map(|seed| {
            let o = audit::fixture(ObjectKind::Locker, seed);
            let p = parameters(&o);
            if p.front != 0 {
                return None;
            }
            let a = build_object_at_version(&o, Some(&policy(1.)), OPERATING_VERSION);
            let [j] = a.joints.as_slice() else {
                return None;
            };
            let [bay, row] = j.hinged_panel.as_ref()?.source.locker()?;
            (p.bays[bay].angles[row] == 0. && j.angle.abs() > 0.85).then_some((o, a))
        })
        .expect("one closed punched door with substantial requested travel");
    o.position = Vec3::new(1.1, 0., -0.75);
    o.yaw = 0.71;
    let tf = o.transform();
    scene.objects = vec![o];
    scene.indoor_motion = Some(IndoorMotionReport::new(policy(1.)));
    let mut geometry = SceneGeometry {
        architecture: Assembly::default(),
        objects: vec![a],
        humans: vec![],
    };
    playback::prepare(&mut scene, &mut geometry);
    let record = &scene.indoor_motion.as_ref().unwrap().mechanisms[0];
    let a = &geometry.objects[0];
    let j = &a.joints[0];
    assert_eq!(record.rejection, None, "{record:?}");
    assert_eq!(
        record.locker_compartment,
        j.hinged_panel.as_ref().unwrap().source.locker()
    );
    assert_eq!(record.semantic_labels, ["locker"]);
    assert_eq!(
        record.angle_radians, record.requested_angle_radians,
        "{record:?}"
    );
    let cycle = record.operation_cycle.unwrap();
    assert_eq!(
        record.rigid_transform_at(cycle.reaches_stop_at),
        record.rigid_transform_at(cycle.leaves_stop_at)
    );
    let mut archived = serde_json::to_value(record).unwrap();
    archived
        .as_object_mut()
        .unwrap()
        .remove("locker_compartment");
    assert_eq!(
        serde_json::from_value::<playback::MechanismReport>(archived)
            .unwrap()
            .locker_compartment,
        None
    );
    let mut front = f32::NEG_INFINITY;
    for k in &j.parts {
        for v in &a.parts[k].positions {
            let p = Vec3::from_array(*v);
            front = front.max(p.z);
            for t in [
                0.,
                (cycle.starts_at + cycle.reaches_stop_at) * 0.5,
                cycle.leaves_stop_at,
                1.,
            ] {
                let expected = tf.transform_point(j.transform(j.amount(t)).transform_point(p));
                let actual = record
                    .rigid_transform_at(t)
                    .unwrap()
                    .transform_point(tf.transform_point(p));
                assert!(actual.abs_diff_eq(expected, 2e-6));
                assert!(record
                    .swept_bounds
                    .iter()
                    .any(|&(lo, hi)| actual.cmpge(lo).all() && actual.cmple(hi).all()));
            }
        }
    }
    for (gap, can_move) in [(0.078, true), (0.0003, false)] {
        geometry.objects[0].box_part(
            Surface::Metal,
            "shelf",
            Vec3::new(0., 0.88, front + gap + 0.005),
            Vec3::new(3., 2., 0.01),
            0.,
        );
        playback::prepare(&mut scene, &mut geometry);
        let r = &scene.indoor_motion.as_ref().unwrap().mechanisms[0];
        assert_eq!(r.rejection.is_none(), can_move, "gap {gap}: {r:?}");
        if can_move {
            assert_eq!(r.adaptation.as_deref(), Some("shortened"));
            assert!(r.angle_radians.abs() < 0.8 * r.requested_angle_radians.abs());
        } else {
            assert_eq!(r.rejection.as_deref(), Some("static_geometry"));
            assert!(r.rigid_transform_at(0.5).is_none());
        }
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn locker_motion_in_furnished_changing_rooms_and_classrooms() {
    let mut accepted = 0;
    let mut blocked = 0;
    let mut opening = 0;
    let mut closing = 0;
    let mut rooms_with_motion = [0; 2];
    for seed in 96500..96508 {
        let layout = if seed % 4 == 3 {
            IndoorLayout::Classroom
        } else {
            IndoorLayout::LockerRoom
        };
        let mut scene = IndoorManifest::generate_with_humans(seed, layout, 0.65, 3, 0.3).unwrap();
        scene.indoor_motion = Some(IndoorMotionReport::new(policy(1.)));
        let (mut geo, _) = bevy::tasks::block_on(SceneGeometry::build(&scene));
        playback::prepare(&mut scene, &mut geo);
        let before = accepted;
        for r in &scene.indoor_motion.as_ref().unwrap().mechanisms {
            let Some([bay, tier]) = r.locker_compartment else {
                continue;
            };
            let o = &scene.objects[r.object_id.unwrap()];
            assert_eq!(o.kind, ObjectKind::Locker);
            let p = parameters(o);
            if r.rejection.is_some() {
                blocked += 1;
                continue;
            }
            let side = p.fittings.as_ref().unwrap().handing.latch_side(bay);
            let angle = -side * r.angle_radians;
            assert!(
                (-1e-5..=98.0001_f32.to_radians()).contains(&(p.bays[bay].angles[tier] + angle))
            );
            accepted += 1;
            opening += usize::from(angle > 0.);
            closing += usize::from(angle < 0.);
        }
        rooms_with_motion[usize::from(layout == IndoorLayout::Classroom)] +=
            usize::from(accepted > before);
    }
    eprintln!("8 furnished rooms: {accepted} accepted, {blocked} blocked, {opening} opening, {closing} closing");
    assert!(opening >= 3 && closing >= 3 && rooms_with_motion.iter().all(|&n| n > 0));
}
