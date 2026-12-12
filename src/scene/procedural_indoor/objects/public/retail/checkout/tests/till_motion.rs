use super::*;
use crate::scene::procedural_indoor::{
    layout::IndoorManifest,
    motion::{self, IndoorMotionConfig, IndoorMotionReport, MotionKind},
    objects::build_object_at_version,
    preparation::SceneGeometry,
};
use till::{CashDrawer, VERSION};

fn policy(fraction: f32) -> IndoorMotionConfig {
    IndoorMotionConfig {
        cabinet_fraction: fraction,
        operation_return_fraction: 1.,
        max_mechanisms: 1,
        ..default()
    }
}

#[test]
fn cash_drawers_fit_staffed_bays_and_only_build_the_insert_for_motion() {
    let mut installed = [0; 4];
    let mut half = 0;
    let mut loaded = 0;
    let mut strokes = (f32::MAX, 0_f32);
    let mut both_hands = BTreeSet::new();
    let mut max_tris = 0;
    for seed in 3200..3392 {
        let o = audit::fixture(ObjectKind::CheckoutCounter, seed);
        let d = checkout_station(&o).unwrap();
        let fitted = CashDrawer::sample(&o, d, VERSION);
        assert!(CashDrawer::sample(&o, d, VERSION - 1).is_none());
        let off = build_object_at_version(&o, None, VERSION);
        let never = build_object_at_version(&o, Some(&policy(0.)), VERSION);
        let on = build_object_at_version(&o, Some(&policy(1.)), VERSION);
        assert!(off.joints.is_empty() && never.joints.is_empty());
        for (key, mesh) in &off.parts {
            assert_eq!(mesh.positions, never.parts[key].positions);
        }
        assert_eq!(off.parts.len(), never.parts.len());
        assert_eq!(on.joints.len(), usize::from(fitted.is_some()));
        assert!(off
            .parts
            .keys()
            .all(|(_, label)| part_label(label) != "paper"));
        if let Some(till) = fitted {
            installed[(seed % 4) as usize] += 1;
            both_hands.insert(d.terminal_on_right);
            let j = &on.joints[0];
            audit::check(&o, &on).unwrap();
            let bounds = j.slide_bounds.as_deref().unwrap();
            assert_eq!(
                (j.kind, j.translation),
                (MotionKind::Cabinet, Vec3::NEG_Z * till.travel)
            );
            assert!(bounds.0.x >= -o.size.x * 0.5 && bounds.0.z >= -o.size.z * 0.5);
            assert!(bounds.1.x <= o.size.x * 0.5 && bounds.1.y < d.worktop_height_m - 0.035);
            assert!(bounds.1.z - till.travel > till.front.z && bounds.1.z < o.size.z * 0.5 - 0.042);
            let triangles: usize = j.parts.iter().map(|k| on.parts[k].indices.len() / 3).sum();
            max_tris = max_tris.max(triangles);
            assert!(triangles < 1400);
            loaded += usize::from(j.parts.iter().any(|(_, l)| part_label(l) == "paper"));
            half += build_object_at_version(&o, Some(&policy(0.5)), VERSION)
                .joints
                .len();
            strokes = (strokes.0.min(till.travel), strokes.1.max(till.travel));
        } else {
            let old = build_object_at_version(&o, Some(&policy(1.)), VERSION - 1);
            assert!(old.joints.is_empty());
            for (key, mesh) in &old.parts {
                assert_eq!(mesh.positions, on.parts[key].positions);
            }
        }
    }
    let total: usize = installed.iter().sum();
    eprintln!("192 checkouts, fitted per form {installed:?}, both hands {both_hands:?}, 50% selected {half}/{total}, stocked with notes {loaded}/{total}, travel {strokes:?} m, max moving triangles {max_tris}");
    assert!(installed[..3].iter().all(|&n| (18..48).contains(&n)) && installed[3] == 0);
    assert!(both_hands.len() == 2 && (total / 3..2 * total / 3).contains(&half));
    assert!(loaded > total / 2 && loaded < total && strokes.1 - strokes.0 > 0.11);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "matched CPU timing of complete, static furnished room meshes"]
fn compare_static_furnished_checkout_builds() {
    use std::time::Instant;
    let rooms = [
        (IndoorLayout::GroceryStore, 93017),
        (IndoorLayout::ClothingStore, 93018),
        (IndoorLayout::GroceryStore, 93020),
        (IndoorLayout::ClothingStore, 93020),
    ];
    let mut times = [[0.; 5]; 2];
    for (index, (layout, seed)) in rooms.into_iter().enumerate() {
        let mut scene = IndoorManifest::generate_with_humans(seed, layout, 0.65, 2, 0.).unwrap();
        let mut triangles = [0; 2];
        for repeat in 0..=5 {
            for order in 0..2 {
                let current = (index + repeat + order) % 2;
                scene.generator_version = VERSION - 1 + current as u32;
                let start = Instant::now();
                let (g, _) = bevy::tasks::block_on(SceneGeometry::build(&scene));
                if repeat > 0 {
                    times[current][repeat - 1] += start.elapsed().as_secs_f64();
                }
                triangles[current] = std::iter::once(&g.architecture)
                    .chain(&g.objects)
                    .flat_map(|a| &a.parts)
                    .map(|(_, m)| m.indices.len() / 3)
                    .sum::<usize>();
                assert!(g.objects.iter().all(|a| a.joints.is_empty()));
                std::hint::black_box(&g);
            }
        }
        eprintln!(
            "{layout:?} {seed}, static room triangles {} -> {}",
            triangles[0], triangles[1]
        );
        assert!(triangles[1] >= triangles[0] && triangles[1] - triangles[0] < 500);
    }
    for (i, t) in times.iter_mut().enumerate() {
        eprintln!(
            "generator {} complete static four-room mesh seconds {t:?}",
            VERSION - 1 + i as u32
        );
        t.sort_by(f64::total_cmp);
    }
    eprintln!(
        "median seconds for four furnished rooms {:.4} -> {:.4}",
        times[0][2], times[1][2]
    );
}

#[test]
fn cash_drawer_shortens_then_parks_at_an_aisle_obstruction() {
    let (mut o, till) = (0..64)
        .find_map(|s| {
            let o = audit::fixture(ObjectKind::CheckoutCounter, s);
            let t = CashDrawer::sample(&o, checkout_station(&o)?, VERSION)?;
            Some((o, t))
        })
        .unwrap();
    o.yaw = 0.83;
    o.position = Vec3::new(1.2, 0., -0.7);
    let mut scene =
        IndoorManifest::generate_with_humans(93017, IndoorLayout::GroceryStore, 0.55, 0, 0.)
            .unwrap();
    scene.objects = vec![o.clone()];
    scene.indoor_motion = Some(IndoorMotionReport::new(policy(1.)));
    let mut geometry = SceneGeometry {
        architecture: default(),
        objects: vec![build_object_at_version(&o, Some(&policy(1.)), VERSION)],
        humans: vec![],
    };
    let bb = *geometry.objects[0].joints[0]
        .slide_bounds
        .as_deref()
        .unwrap();
    for gap in [1., till.travel * 0.40, 0.001] {
        if gap < 1. {
            geometry.objects[0].box_part(
                Surface::Wood,
                "obstacle",
                Vec3::new(till.front.x, till.front.y, bb.0.z - gap - 0.01),
                Vec3::splat(0.02),
                0.,
            );
        }
        motion::prepare(&mut scene, &mut geometry);
        let report = scene.indoor_motion.as_ref().unwrap();
        assert_eq!(report.mechanisms.len(), 1);
        let m = &report.mechanisms[0];
        assert_eq!((m.kind, m.object_id), (MotionKind::Cabinet, Some(o.id)));
        if gap < 0.01 {
            assert_eq!(m.rejection.as_deref(), Some("static_geometry"));
            assert!(m.swept_bounds.is_empty());
            continue;
        }
        assert_eq!(m.rejection, None);
        assert_eq!(m.swept_bounds.len(), 1);
        let stroke = m.translation_m.length();
        if gap == 1. {
            assert!((stroke - till.travel).abs() < 1e-6);
        } else {
            assert!(stroke > 0.01 && stroke < gap && m.adaptation.as_deref() == Some("shortened"));
        }
        assert!(m
            .translation_m
            .abs_diff_eq(o.transform().rotation * (Vec3::NEG_Z * stroke), 1e-6));
        let cycle = m.operation_cycle.unwrap();
        let at = |t| m.rigid_transform_at(t).unwrap().translation;
        assert_eq!(at(0.), Vec3::ZERO);
        assert_eq!(at(1.), Vec3::ZERO);
        assert_eq!(at(cycle.reaches_stop_at), at(cycle.leaves_stop_at));
        let report_json = serde_json::to_value(report).unwrap();
        motion::prepare(&mut scene, &mut geometry);
        assert_eq!(
            serde_json::to_value(scene.indoor_motion.as_ref().unwrap()).unwrap(),
            report_json
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn furnished_shops_admit_tills_on_the_cashier_side() {
    for layout in [IndoorLayout::GroceryStore, IndoorLayout::ClothingStore] {
        let mut admitted = 0;
        let mut fitted = 0;
        for seed in 93017..93023 {
            let mut scene =
                IndoorManifest::generate_with_humans(seed, layout, 0.65, 2, 0.).unwrap();
            scene.indoor_motion = Some(IndoorMotionReport::new(IndoorMotionConfig {
                max_mechanisms: 64,
                chair_fraction: 0.,
                door_fraction: 0.,
                covering_fraction: 0.,
                prop_fraction: 0.,
                cart_fraction: 0.,
                fan_fraction: 0.,
                appliance_fraction: 0.,
                ..policy(1.)
            }));
            let (mut g, _) = bevy::tasks::block_on(SceneGeometry::build(&scene));
            motion::prepare(&mut scene, &mut g);
            for o in &scene.objects {
                let Some(drawer) = checkout_station(o)
                    .and_then(|d| CashDrawer::sample(o, d, scene.generator_version))
                else {
                    continue;
                };
                fitted += 1;
                let m = scene
                    .indoor_motion
                    .as_ref()
                    .unwrap()
                    .mechanisms
                    .iter()
                    .find(|r| r.kind == MotionKind::Cabinet && r.object_id == Some(o.id))
                    .unwrap();
                if m.rejection.is_none() {
                    assert!(m.translation_m.length() <= drawer.travel + 1e-6);
                    admitted += 1;
                    eprintln!("shop {layout:?} seed {seed} admitted till {} at {:?}, travel {:.3} m, parts {:?}",o.id,o.position,m.translation_m.length(),m.semantic_labels);
                }
            }
        }
        eprintln!("{layout:?} {admitted}/{fitted} fitted drawers admitted");
        assert!(admitted >= 2);
    }
}
