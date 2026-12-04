//! Paired CPU qualification on matched garden envelopes.
use super::*;
use std::{hint::black_box, time::Instant};

#[test]
#[ignore = "alternating paired CPU timing on identical prepared envelopes"]
fn benchmark_courtyard_furnishing() {
    let mut rooms: Vec<_> = (700..764)
        .map(|seed| {
            let mut s = IndoorManifest::generate_with_humans(
                seed,
                IndoorLayout::Courtyard,
                [0.05, 0.55, 0.94][seed as usize % 3],
                0,
                0.,
            )
            .unwrap();
            s.objects.clear();
            s.humans.clear();
            s.assembly_diagnostics.programs.clear();
            s
        })
        .collect();
    let mut times = [vec![], vec![]];
    let mut geometries = [vec![], vec![]];
    for pass in 0..5 {
        for (i, room) in rooms.iter_mut().enumerate() {
            for arm in [(i + pass) % 2, 1 - (i + pass) % 2] {
                room.objects.clear();
                room.assembly_diagnostics.programs.clear();
                room.generator_version = 341 + arm as u32;
                let start = Instant::now();
                room.furnish_courtyard();
                let layout = start.elapsed().as_nanos();
                let start = Instant::now();
                for o in &room.objects {
                    black_box(
                        crate::scene::procedural_indoor::objects::build_object_at_version(
                            o,
                            None,
                            room.generator_version,
                        ),
                    );
                }
                let geometry = start.elapsed().as_nanos();
                if pass > 0 {
                    times[arm].push(layout as f64 / 1e6);
                    geometries[arm].push(geometry as f64 / 1e6);
                }
            }
        }
    }
    // Include the actual camera admission, occupants and complete mesh build
    // on a smaller matched panel. Both arms start from the same sampled shell.
    let mut prepared = [vec![], vec![]];
    for pass in 0..4 {
        for (i, base) in rooms.iter().take(36).enumerate() {
            for arm in [(pass + i) % 2, 1 - (pass + i) % 2] {
                let mut room = base.clone();
                room.objects.clear();
                room.assembly_diagnostics = default();
                room.human_density = 0.35;
                room.generator_version = 341 + arm as u32;
                let start = Instant::now();
                room.furnish_public_programs();
                room.furnish_neighbor();
                room.select_primary_room();
                let after_furnish = Instant::now();
                crate::scene::procedural_indoor::humans::populate(&mut room, 0.35);
                room.settle_seating();
                room.record_program_services();
                room.assign_assembly_finishes();
                for (index, human) in room.humans.iter_mut().enumerate() {
                    human.id = room.objects.len() + index;
                }
                room.meter_indoor_lighting();
                let after_people = Instant::now();
                room.sample_cameras(3).unwrap();
                let after_rig = Instant::now();
                let (mesh, _) = bevy::tasks::block_on(
                    crate::scene::procedural_indoor::preparation::SceneGeometry::build(&room),
                );
                black_box(&mesh);
                if pass > 0 {
                    prepared[arm].push(start.elapsed().as_secs_f64() * 1000.);
                }
                if pass == 3 {
                    let d = &room.camera_diagnostics;
                    eprintln!(
                        "seed={} gen={} tables={} humans={} furnish_ms={:.3} people_light_ms={:.3} rig_ms={:.3} mesh_ms={:.3} reference={} peer={} rejections={:?}/{:?} restarts={}",
                        room.seed, room.generator_version,
                        room.objects.iter().filter(|o| o.kind == ObjectKind::Table).count(),
                        room.humans.len(),
                        (after_furnish - start).as_secs_f64() * 1000.,
                        (after_people - after_furnish).as_secs_f64() * 1000.,
                        (after_rig - after_people).as_secs_f64() * 1000.,
                        after_rig.elapsed().as_secs_f64() * 1000.,
                        d.reference_proposals, d.peer_proposals, d.reference_rejections, d.peer_rejections, d.group_restarts
                    );
                    if arm == 1 && i.is_multiple_of(10) {
                        let direct = IndoorManifest::generate_with_humans(
                            room.seed,
                            room.layout,
                            room.density,
                            3,
                            room.human_density,
                        )
                        .unwrap();
                        assert!(direct.objects == room.objects, "objects for {}", room.seed);
                        assert!(direct.humans == room.humans, "people for {}", room.seed);
                        assert!(direct.cameras == room.cameras, "rig for {}", room.seed);
                    }
                }
            }
        }
    }
    for (name, panels) in [
        ("layout_ms", times),
        ("all_furnishing_mesh_ms", geometries),
        ("furnish_people_3c_and_complete_mesh_ms", prepared),
    ] {
        for (arm, mut samples) in panels.into_iter().enumerate() {
            samples.sort_unstable_by(f64::total_cmp);
            let n = samples.len();
            eprintln!(
                "{name} generator {} n={n} mean={:.3} median={:.3} p95={:.3}",
                341 + arm,
                samples.iter().sum::<f64>() / n as f64,
                samples[n / 2],
                samples[n * 95 / 100]
            );
        }
    }
}

#[test]
#[ignore = "paired CPU furnishing, occupied plant meshes and architectural envelope"]
fn measure_courtyard_garden_builds() {
    measure_courtyard_builds(
        crate::scene::procedural_indoor::envelope::courtyard::LANDSCAPED_COURT_VERSION,
    );
}

#[test]
#[ignore = "paired CPU courtyard construction including the adjoining exterior"]
fn measure_courtyard_open_frontages() {
    measure_courtyard_builds(
        crate::scene::procedural_indoor::envelope::courtyard::frontage::INTRODUCED,
    );
}

fn measure_courtyard_builds(version: u32) {
    use crate::scene::procedural_indoor::{envelope, objects};
    let mut times = [Vec::new(), Vec::new()];
    let mut triangles = [Vec::new(), Vec::new()];
    for seed in 0..48 {
        let base = IndoorManifest::generate_with_humans(
            seed,
            IndoorLayout::Courtyard,
            [0., 0.65, 1.][seed as usize % 3],
            0,
            0.,
        )
        .unwrap();
        for round in 0..3 {
            let first = (seed as usize + round) % 2;
            for arm in [first, 1 - first] {
                let mut s = base.clone();
                s.objects.clear();
                s.assembly_diagnostics.programs.clear();
                s.generator_version = version - 1 + arm as u32;
                s.envelope = Some(envelope::EnvelopeProgram::sample(&mut s));
                let start = Instant::now();
                s.furnish_courtyard();
                let envelope = envelope::construction::build(&s);
                let mut tris = envelope
                    .parts
                    .values()
                    .map(|g| g.indices.len() / 3)
                    .sum::<usize>();
                for o in &s.objects {
                    let a = objects::build_object_at_version(o, None, s.generator_version);
                    tris += a.parts.values().map(|g| g.indices.len() / 3).sum::<usize>();
                    black_box(a);
                }
                black_box(envelope);
                if round > 0 {
                    times[arm].push(start.elapsed().as_secs_f64() * 1000.);
                    triangles[arm].push(tris);
                }
            }
        }
    }
    for (arm, samples) in times.iter_mut().enumerate() {
        samples.sort_by(f64::total_cmp);
        triangles[arm].sort_unstable();
        eprintln!("courtyard generator {}: {} warm builds over 48 room envelopes, median {:.2} ms, p90 {:.2} ms, mean {:.2} ms, median {} triangles",version-1+arm as u32,samples.len(),samples[samples.len()/2],samples[9*samples.len()/10],samples.iter().sum::<f64>()/samples.len() as f64,triangles[arm][samples.len()/2]);
    }
}
