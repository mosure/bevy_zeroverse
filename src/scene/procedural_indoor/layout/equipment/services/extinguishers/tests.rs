use super::*;
use crate::scene::procedural_indoor::{objects::audit, validation::validate_layout};

#[test]
fn late_extinguisher_keeps_the_library_thermostat_operable() {
    let scene =
        IndoorManifest::generate_with_humans(8025, IndoorLayout::Library, 0.65, 0, 0.20).unwrap();
    validate_layout(&scene).unwrap();
    let control = scene
        .objects
        .iter()
        .find(|o| o.kind == ObjectKind::Thermostat)
        .unwrap();
    let structure = scene.camera_obstacles();
    let mut bottle = audit::fixture(ObjectKind::FireExtinguisher, 12);
    bottle.id = scene.objects.len();
    let stand = crate::scene::procedural_indoor::objects::wall::thermostat::standing_point(control);
    bottle.position = stand.with_y(control.position.y - 0.17);
    assert!(scene.thermostat_accessible(control, &structure));
    let (a, b) = control.bounds();
    let (lo, hi) = bottle.bounds();
    assert!(
        !a.cmplt(hi).all() || !b.cmpgt(lo).all(),
        "cases must be disjoint"
    );
    assert!(!scene.thermostat_accessible_with(control, &structure, Some(&bottle)));
}

#[test]
fn extinguishers_fit_furnished_rooms_preserve_walkups_and_replay() {
    let profiles = [
        IndoorLayout::Workshop,
        IndoorLayout::Kitchen,
        IndoorLayout::Hallway,
        IndoorLayout::GroceryStore,
        IndoorLayout::OpenOffice,
        IndoorLayout::Courtyard,
    ];
    let mut counts = [0; 6];
    let mut near_entry = 0;
    let mut walls = std::collections::BTreeSet::new();
    for (index, layout) in profiles.into_iter().enumerate() {
        for seed in 7100..7136 {
            let mut scene = IndoorManifest::generate_with_humans(
                seed,
                layout,
                [0.3, 0.65, 0.92][seed as usize % 3],
                0,
                0.25,
            )
            .unwrap();
            let fixtures: Vec<_> = scene
                .objects
                .iter()
                .filter(|o| o.kind == ObjectKind::FireExtinguisher)
                .collect();
            assert!(fixtures.len() <= 1);
            let Some(&o) = fixtures.first() else {
                continue;
            };
            validate_layout(&scene).unwrap_or_else(|err| panic!("{layout:?}/{seed}: {err}"));
            let unit = o.clone();
            counts[index] += 1;
            near_entry += usize::from(scene.entry_wall_attachment_clear(o));
            walls.insert((o.yaw * 8.).round() as i32);
            let body = o.bounds();
            let (lo, hi) = approach(&scene, o);
            for mut door in scene.door_installations() {
                for t in 0..=8 {
                    door.program.opening = t as f32 / 8.;
                    door.program.rotor_phase = std::f32::consts::TAU * t as f32 / 8.;
                    assert!(
                        door.leaves().iter().all(|leaf| {
                            let (a, b) = leaf.bounds(0.015);
                            [body, (lo, hi)]
                                .iter()
                                .all(|(l, h)| !a.cmplt(*h).all() || !b.cmpgt(*l).all())
                        }),
                        "door passes through unit or walkup: {layout:?}/{seed}"
                    );
                }
            }
            // A low cabinet can block the approach without touching the cylinder.
            let mut cabinet = audit::fixture(ObjectKind::Cabinet, seed);
            cabinet.id = scene.objects.len();
            cabinet.position = ((lo + hi) * 0.5).with_y(lo.y);
            cabinet.size = Vec3::new(0.20, 0.25, 0.20);
            scene.objects.push(cabinet);
            assert!(!mounted_clear_against(
                &scene,
                &unit,
                &scene.camera_obstacles()
            ));
            scene.objects.pop();
            // Restore the furnishing state just before this mount was admitted.
            scene.objects.truncate(unit.id);
            let n = scene.objects.len();
            scene.generator_version = extinguisher::VERSION - 1;
            let structure = PlacementStructure::new();
            scene.furnish_extinguisher(&structure);
            assert_eq!(scene.objects.len(), n);
            scene.generator_version = extinguisher::VERSION;
            scene.furnish_extinguisher(&structure);
            assert_eq!(scene.objects.last(), Some(&unit));
        }
    }
    assert!(counts[0] > 5 && counts[1] > 5 && counts[2] > 5 && counts[3] > 1 && counts[5] == 0);
    assert!(near_entry > 2 && near_entry < counts.iter().sum::<usize>() && walls.len() >= 3);
    eprintln!("extinguisher installations in 36 rooms per layout {profiles:?}: {counts:?}; shared-entry mounts={near_entry} wall directions={}",walls.len());
}

#[test]
#[ignore = "matched CPU furnishing and material preparation timing"]
fn measure_extinguisher_cost_in_furnished_rooms() {
    use crate::scene::procedural_indoor::preparation::{PreparedIndoor, StagedAssets};
    use std::{hint::black_box, time::Instant};
    crate::headless::setup_globals(None);
    let mut templates = Vec::new();
    for (index, layout) in [
        IndoorLayout::Workshop,
        IndoorLayout::Hallway,
        IndoorLayout::Kitchen,
    ]
    .into_iter()
    .enumerate()
    {
        templates.extend(
            (7100..7164)
                .filter_map(|seed| {
                    let mut scene = IndoorManifest::generate_with_humans(
                        seed + index as u64 * 100,
                        layout,
                        0.65,
                        0,
                        0.,
                    )
                    .unwrap();
                    let id = scene
                        .objects
                        .iter()
                        .position(|o| o.kind == ObjectKind::FireExtinguisher)?;
                    scene.objects.truncate(id);
                    Some(scene)
                })
                .take(2),
        );
    }
    assert_eq!(templates.len(), 6);
    let mut timings = [Vec::new(), Vec::new()];
    let mut place_us = Vec::new();
    for trial in 0..5 {
        for enabled in [trial % 2, 1 - trial % 2] {
            let start = Instant::now();
            for scene in &templates {
                let mut room = scene.clone();
                if enabled == 1 {
                    let start = Instant::now();
                    room.furnish_extinguisher(&PlacementStructure::new());
                    place_us.push(start.elapsed().as_micros());
                    assert_eq!(room.objects.len(), scene.objects.len() + 1);
                }
                let owners = (
                    Assets::<Image>::default(),
                    Assets::<StandardMaterial>::default(),
                    Assets::<Mesh>::default(),
                );
                black_box(
                    bevy::tasks::block_on(PreparedIndoor::build_with_materials(
                        room,
                        default(),
                        default(),
                        vec![],
                        StagedAssets::new(&owners.0),
                        StagedAssets::new(&owners.1),
                        StagedAssets::new(&owners.2),
                        true,
                    ))
                    .unwrap(),
                );
            }
            if trial > 0 {
                timings[enabled].push(start.elapsed().as_secs_f64() * 1000.);
            }
        }
    }
    place_us.sort();
    eprintln!(
        "paired six furnished rooms baseline_ms={:?} installed_ms={:?} placement_median_us={}",
        timings[0],
        timings[1],
        place_us[place_us.len() / 2]
    );
}
