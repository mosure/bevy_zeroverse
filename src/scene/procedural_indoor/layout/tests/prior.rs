use super::*;

#[test]
fn mixed_prior_preserves_coverage_furnishing_rng_and_workplace_seeds() {
    use IndoorLayout::*;
    const SAMPLES: usize = 132_000;
    let mut counts = [0usize; IndoorLayout::PROFILES.len()];
    let mut previous_counts = counts;
    let mut reassigned = 0;
    for i in 0..SAMPLES {
        // Include two disjoint ranges to exercise all 64 bits of a room seed.
        let seed = if i < SAMPLES / 2 {
            i as u64
        } else {
            (1u64 << 48) + (i - SAMPLES / 2) as u64
        };
        let mut rng = stream(seed, 0);
        let mut control = rng.clone();
        let old =
            super::super::prior::previous_profile(seed, &IndoorLayout::PROFILES, &mut control);
        let new = IndoorLayout::sample_profile(seed, &IndoorLayout::PROFILES, &mut rng);
        assert_eq!(rng.random::<u64>(), control.random::<u64>());
        if matches!(old, OpenOffice | Coworking | Conference) {
            assert_eq!(old, new, "seed {seed}");
        }
        reassigned += usize::from(old != new);
        counts[new as usize - 1] += 1;
        previous_counts[old as usize - 1] += 1;
    }
    // Rounded analytical proposal probabilities, independent of the seed panel.
    for p in IndoorLayout::PROFILES {
        let percent: f64 = match p {
            OpenOffice => 8.29,
            Conference => 7.11,
            Coworking => 5.93,
            FitnessRoom => 4.37,
            LockerRoom => 1.99,
            RehearsalRoom => 1.34,
            Laundromat => 1.36,
            CyclingStudio => 0.69,
            Gymnasium => 0.92,
            YogaStudio => 1.38,
            Restaurant | GroceryStore | ClothingStore | Hallway | StairHall | Courtyard => 2.76,
            Lounge | Training | Breakroom | Reception | Library | Workshop | Studio
            | Kitchenette | Kitchen | ElevatorLanding | Cafe | Cafeteria | Classroom
            | LectureHall | Showroom | Gallery | PublicSuite => 2.94,
            Mixed => unreachable!(),
        };
        let share = percent / 100.;
        let n = SAMPLES as f64;
        let count = counts[p as usize - 1] as f64;
        assert!(
            (count - n * share).abs() < 5. * (n * share * (1. - share)).sqrt() + n * 0.00005,
            "{p:?} observed {count} / {SAMPLES}, target {percent}%"
        );
        println!(
            "prior {p:?} before {} after {} total {SAMPLES}",
            previous_counts[p as usize - 1],
            count
        );
    }
    // Preserve most existing seed assignments while materially changing the mix.
    assert!(
        (SAMPLES / 10..SAMPLES / 6).contains(&reassigned),
        "{reassigned}"
    );
    println!("changed {reassigned} of {SAMPLES} seed assignments");
}

#[test]
#[ignore = "consecutive four-camera Mixed rooms, including rejected requests"]
fn audit_mixed_room_requests() {
    use std::hash::{DefaultHasher, Hasher};
    use std::time::Instant;
    let mut proposed = [0; IndoorLayout::PROFILES.len()];
    let mut accepted = proposed;
    let mut open_workspaces = 0;
    let mut boardrooms = 0;
    for seed in 910_000..910_512 {
        let profile =
            IndoorLayout::sample_profile(seed, &IndoorLayout::PROFILES, &mut stream(seed, 0));
        let index = profile as usize - 1;
        proposed[index] += 1;
        let t = Instant::now();
        let result = IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 4, 0.25);
        let elapsed = t.elapsed().as_secs_f64();
        match result {
            Ok(mut scene) => {
                assert_eq!(profile, scene.layout);
                assert_eq!(scene.cameras.len(), 4);
                validate_layout(&scene).unwrap_or_else(|e| panic!("{seed} {profile:?}: {e}"));
                accepted[index] += 1;
                let program = scene.program.as_ref().unwrap();
                open_workspaces += usize::from(
                    matches!(profile, IndoorLayout::OpenOffice | IndoorLayout::Coworking)
                        && program.partitions.is_empty()
                        && scene
                            .objects
                            .iter()
                            .any(|o| !o.neighbor && o.kind == ObjectKind::Desk),
                );
                boardrooms += usize::from(program.executive_boardroom.is_some());
                // Compare the rest of the complete serialized manifest across prior revisions.
                scene.generator_version = 0;
                let mut digest = DefaultHasher::new();
                digest.write(&serde_json::to_vec(&scene).unwrap());
                println!(
                    "room {seed} {profile:?} ok {:016x} {elapsed:.6}",
                    digest.finish()
                );
            }
            Err(reason) => println!("room {seed} {profile:?} rejected {elapsed:.6} {reason}"),
        }
    }
    for (i, profile) in IndoorLayout::PROFILES.iter().enumerate() {
        println!(
            "profile {profile:?} proposed {} accepted {}",
            proposed[i], accepted[i]
        );
    }
    println!("unpartitioned offices with desks {open_workspaces}, installed executive boardrooms {boardrooms}");
    assert!(open_workspaces > 0 && boardrooms > 0);
    assert!(
        accepted.iter().all(|n| *n > 0),
        "missing program: {accepted:?}"
    );
    let total: usize = proposed.iter().sum();
    assert!(accepted.iter().sum::<usize>() * 100 >= 95 * total);
}
