use super::*;
use crate::scene::procedural_indoor::{
    layout::IndoorLayout, motion::IndoorMotionConfig, validation,
};

#[cfg(not(target_arch = "wasm32"))]
mod optical;

fn fitted_door(mechanism: DoorMechanism) -> DoorInstallation {
    (0..128)
        .map(|s| door(s, mechanism))
        .find(|d| d.program.push_pull.is_some())
        .unwrap()
}

#[test]
fn passage_sets_vary_independently_and_archived_doors_replay() {
    let mut forms = [0; 3];
    let mut double_pulls = 0;
    for mechanism in DoorMechanism::ALL {
        for seed in 0..384 {
            let mut p = DoorProgram::sample_at(seed, mechanism, passage::INTRODUCED);
            let old = DoorProgram::sample_at(seed, mechanism, 363);
            assert!(p.validate() && old.validate());
            if let Some(set) = p.push_pull.take() {
                assert!(PassageSet::eligible(&p));
                forms[match set.pull {
                    PullForm::Straight => 0,
                    PullForm::Offset { .. } => 1,
                    PullForm::Bow => 2,
                }] += 1;
                assert_eq!(PassageSet::sample(seed, &p), Some(set));
            } else if PassageSet::eligible(&p) {
                double_pulls += 1;
            }
            assert_eq!(p, old);
        }
    }
    assert!(forms.iter().all(|n| *n > 20) && double_pulls > 20);
    let d = fitted_door(DoorMechanism::Paired);
    let mut archive = serde_json::to_value(&d).unwrap();
    archive["program"]
        .as_object_mut()
        .unwrap()
        .remove("push_pull");
    let old: DoorInstallation = serde_json::from_value(archive.clone()).unwrap();
    assert_eq!(serde_json::to_value(&old).unwrap(), archive);
    assert_eq!(d.obstacles(), old.obstacles());
    let mut invalid = d.program.clone();
    invalid.push_pull.as_mut().unwrap().plate_width_m = f32::NAN;
    assert!(!invalid.validate());
    eprintln!("passage sample forms={forms:?} double_pulls={double_pulls}");
}

#[test]
fn push_sheets_and_pulls_fit_both_hands_without_hiding_glazing_or_z_fighting() {
    let mut triangles = [0; 2];
    let mut leaves = 0;
    for mechanism in [DoorMechanism::Hinged, DoorMechanism::Paired] {
        for seed in 0..160 {
            let mut d = door(seed, mechanism);
            let Some(set) = d.program.push_pull else {
                continue;
            };
            let j = Joinery::sample(&d.program);
            let plates = d.push_plates();
            assert_eq!(plates.len(), d.leaves().len());
            for plate in plates {
                let i = plate.leaf_index;
                let leaf = Leaf {
                    transform: Transform::IDENTITY,
                    ..d.leaves()[i]
                };
                let fit = Fit::new(&d, leaf, i, &j);
                let b = plate.bounds;
                assert!(b.width() >= 0.038 - 1e-6 && b.width() <= set.plate_width_m + 1e-6);
                assert!((b.height() - set.plate_height_m).abs() < 1e-6);
                assert!(
                    b.min.x > -leaf.size.x * 0.5 + 0.016 && b.max.x < leaf.size.x * 0.5 - 0.016
                );
                if let Some(hole) = fit.opening {
                    assert!(b.max.x + 0.004 < hole.min.x || b.min.x - 0.004 > hole.max.x);
                }
                if let Some(kick) = fit.protective_face(&d.program, leaf, i, plate.side, &j) {
                    assert!(kick.bounds.max.y + 0.007 < b.min.y);
                }
                let labels = labels(&j);
                let mut a = Assembly::default();
                build_leaf(&mut a, &d, leaf, i, &j, &labels);
                for xy in [
                    b.center(),
                    b.min + Vec2::new(0.012, 0.013),
                    b.max - Vec2::new(0.012, 0.013),
                ] {
                    let (z, s, l) = hit(&a, xy, plate.side, |_, _| true).unwrap();
                    assert_eq!((s, l), (plate.finish, labels.hardware.as_str()));
                    assert!((z - plate.base_z - plate.side * plate.gauge_m).abs() < 2e-6);
                    assert!(hit_at_depth(
                        &a,
                        xy,
                        plate.side,
                        |_, l| l == labels.leaf,
                        |z| z * plate.side > 0.
                    )
                    .is_none());
                }
                let (z, _, l) = hit(
                    &a,
                    b.min + Vec2::splat(plate.corner_clip_m * 0.16),
                    plate.side,
                    |_, _| true,
                )
                .unwrap();
                assert_eq!(l, labels.leaf);
                assert!((z - plate.base_z).abs() < 2e-6);
                let offset = match set.pull {
                    PullForm::Offset { inset_m } => fit.side * inset_m,
                    _ => 0.,
                };
                let xy = fit.mount + Vec2::new(offset + 0.0001, 0.0001);
                let (z, _, l) = hit(&a, xy, -plate.side, |_, _| true).unwrap();
                assert_eq!(l, labels.hardware);
                assert!(
                    (z * -plate.side - leaf.size.z * 0.5 - j.projection - set.grip_radius_m).abs()
                        < 0.0012
                );
                // Every vertex on the opposite handle stays inside the analytic collision envelope.
                for ((_, l), mesh) in &a.parts {
                    if l == &labels.hardware {
                        assert!(mesh
                            .positions
                            .iter()
                            .all(|p| p[2].abs() <= leaf.size.z * 0.5 + 0.085));
                    }
                }
            }
            for (n, arm) in triangles.iter_mut().enumerate() {
                let mut a = Assembly::default();
                d.build(&mut a, true);
                *arm += a.parts.values().map(|g| g.indices.len() / 3).sum::<usize>();
                if n == 0 {
                    leaves += d.leaves().len();
                    d.program.push_pull = None;
                }
            }
        }
    }
    assert!(leaves > 45 && triangles[0] < triangles[1]);
    eprintln!(
        "fitted leaves={leaves} installed_triangles={} double_pull_triangles={}",
        triangles[0], triangles[1]
    );
}

#[test]
fn moving_passage_sets_follow_each_leaf_and_remain_inside_the_reserved_sweep() {
    let mut d = fitted_door(DoorMechanism::Paired);
    d.center = Vec3::new(1.8, 0.14, -4.);
    d.yaw = 0.71;
    for swing in [-1., 1.] {
        d.program.swing_side = swing;
        for opening in [0., 0.47, 1.] {
            d.program.opening = opening;
            let mut a = Assembly {
                motion_policy: Some(IndoorMotionConfig {
                    door_fraction: 1.,
                    ..default()
                }),
                ..default()
            };
            d.build(&mut a, true);
            let plates = d.push_plates();
            assert_eq!(a.joints.len(), plates.len());
            let obstacles = d.obstacles();
            for (joint, plate) in a.joints.iter().zip(plates) {
                assert_eq!(joint.frame, plate.leaf_transform);
                assert_eq!(plate.side, -swing);
                for (surface, key) in &joint.parts {
                    if !key.starts_with("door_hardware#") {
                        continue;
                    }
                    let mesh = &a.parts[&(*surface, key.clone())];
                    for p in &mesh.positions {
                        let v = Vec3::from(*p);
                        assert!(obstacles
                            .iter()
                            .any(|(lo, hi)| v.cmpge(*lo).all() && v.cmple(*hi).all()));
                    }
                }
                let front = plate.base_z + plate.side * plate.gauge_m;
                let tip = plate.leaf_transform.transform_point(Vec3::new(
                    plate.bounds.min.x
                        + plate.corner_clip_m
                        + (std::f32::consts::SQRT_2 - 1.) * plate.gauge_m * 0.4,
                    plate.bounds.min.y + plate.gauge_m * 0.4,
                    front,
                ));
                assert!(joint.parts.iter().any(|key| key.0 == plate.finish
                    && key.1.starts_with("door_hardware#")
                    && a.parts[key]
                        .positions
                        .iter()
                        .any(|p| Vec3::from(*p).abs_diff_eq(tip, 1e-5))));
            }
        }
    }
}

#[test]
fn commercial_rooms_install_passage_sets_and_validate_with_furniture() {
    let (mut doors, mut sets, mut plates) = (0, 0, 0);
    for layout in [
        IndoorLayout::Hallway,
        IndoorLayout::OpenOffice,
        IndoorLayout::Conference,
        IndoorLayout::Classroom,
    ] {
        let mut qualified = false;
        for seed in 24000..24032 {
            let room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.18).unwrap();
            validation::validate_layout(&room).unwrap_or_else(|e| panic!("{layout:?}/{seed}: {e}"));
            for d in room.door_installations() {
                doors += 1;
                let count = d.push_plates().len();
                if count == 0 {
                    continue;
                }
                sets += 1;
                plates += count;
                if !qualified {
                    let geom = validation::validate_geometry(&room)
                        .unwrap_or_else(|e| panic!("{layout:?}/{seed}: {e}"));
                    eprintln!(
                        "passage geometry layout={layout:?} seed={seed} vertices={}",
                        geom.vertices
                    );
                    qualified = true;
                }
            }
        }
        assert!(qualified, "{layout:?} is missing swing passage sets");
    }
    eprintln!("commercial rooms=128 doors={doors} installations_with_hand_plates={sets} plated_leaves={plates}");
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "matched warm CPU preparation of furnished rooms, swapping only passage hardware"]
fn measure_furnished_passage_preparation() {
    use crate::scene::procedural_indoor::preparation::{PreparedIndoor, StagedAssets};
    use std::{hint::black_box, time::Instant};
    crate::headless::setup_globals(None);
    let layouts = [
        IndoorLayout::Hallway,
        IndoorLayout::OpenOffice,
        IndoorLayout::Conference,
        IndoorLayout::Classroom,
    ];
    let rooms: Vec<_> = (24000..24384)
        .filter_map(|seed| {
            let room =
                IndoorManifest::generate_with_humans(seed, layouts[seed as usize % 4], 0.65, 0, 0.)
                    .unwrap();
            room.door_installations()
                .iter()
                .any(|d| !d.push_plates().is_empty())
                .then_some(room)
        })
        .take(6)
        .collect();
    assert_eq!(rooms.len(), 6);
    let mut controls = rooms.clone();
    for room in &mut controls {
        if let Some(d) = &mut room.entry_door {
            d.program.push_pull = None;
        }
        if let Some(p) = &mut room.program {
            for d in p
                .partitions
                .iter_mut()
                .filter_map(|wall| wall.door.as_mut())
            {
                d.push_pull = None;
            }
        }
    }
    let arms = [&controls, &rooms];
    let mut times = [Vec::new(), Vec::new()];
    for pair in 0..7 {
        for arm in [pair % 2, 1 - pair % 2] {
            let start = Instant::now();
            for room in arms[arm] {
                let images = Assets::<Image>::default();
                let mats = Assets::<StandardMaterial>::default();
                let meshes = Assets::<Mesh>::default();
                black_box(
                    bevy::tasks::block_on(PreparedIndoor::build_with_materials(
                        room.clone(),
                        default(),
                        default(),
                        vec![],
                        StagedAssets::new(&images),
                        StagedAssets::new(&mats),
                        StagedAssets::new(&meshes),
                        true,
                    ))
                    .unwrap(),
                );
            }
            if pair > 0 {
                times[arm].push(start.elapsed().as_secs_f64() * 1000.);
            }
        }
    }
    eprintln!(
        "six furnished rooms seeds={:?} old_ms={:?} new_ms={:?}",
        rooms.iter().map(|r| r.seed).collect::<Vec<_>>(),
        times[0],
        times[1]
    );
}
