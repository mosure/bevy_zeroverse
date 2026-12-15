use super::*;
use crate::scene::procedural_indoor::layout::wall_runs::installation_walls;

#[test]
fn perimeter_sampling_weights_free_metres_without_imposing_one_grid() {
    let runs = [
        Run {
            wall: 0,
            start: -0.5,
            length: 1.,
        },
        Run {
            wall: 1,
            start: -4.,
            length: 4.,
        },
        Run {
            wall: 2,
            start: -7.5,
            length: 15.,
        },
    ];
    let mut counts = [0; 3];
    let mut sizes = std::collections::BTreeSet::new();
    let mut first = [0; 10];
    for seed in 0..2048 {
        let sample = || {
            let mut sites = Vec::new();
            distribute(
                &runs,
                &mut sites,
                30,
                &mut sampling::Domain::Electrical.rng(seed),
            );
            sites
        };
        let sites = sample();
        assert_eq!(sites, sample());
        sizes.insert(sites.len());
        let mut meters = 0.;
        for run in &runs {
            for s in sites.iter().filter(|s| s.wall == run.wall) {
                assert!((run.start..run.start + run.length).contains(&s.along));
                counts[s.wall] += 1;
                if s == &sites[0] {
                    first[((meters + s.along - run.start) / 2.) as usize] += 1;
                }
            }
            meters += run.length;
        }
    }
    assert!(first.iter().all(|&n| (145..265).contains(&n)), "{first:?}");
    assert!(sizes.len() >= 9, "{sizes:?}");
    let total = counts.iter().sum::<usize>() as f32;
    for (n, r) in counts.into_iter().zip(runs) {
        assert!(
            (n as f32 / total - r.length / 20.).abs() < 0.015,
            "{counts:?}"
        );
    }
}

#[test]
fn exhaustive_and_empty_runs_respect_the_remaining_plate_budget() {
    let runs = [Run {
        wall: 0,
        start: 0.,
        length: 400.,
    }];
    let mut rng = sampling::Domain::Electrical.rng(1);
    let mut sites = Vec::new();
    distribute(&[], &mut sites, 29, &mut rng);
    assert!(sites.is_empty());
    distribute(&runs, &mut sites, 29, &mut rng);
    assert_eq!(sites.len(), 29);
    let full = sites.clone();
    distribute(&runs, &mut sites, 29, &mut rng);
    assert_eq!(sites, full);
}

#[test]
fn installations_clear_tall_trim_and_share_power_without_crowding() {
    use crate::scene::procedural_indoor::validation;
    let mut served = 0;
    let mut raised = 0;
    let mut wired = 0;
    let mut lifted = 0;
    for (seed, layout) in [
        (450013, IndoorLayout::Mixed),
        (450092, IndoorLayout::Mixed),
        (450218, IndoorLayout::Kitchen),
    ] {
        let scene = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.2).unwrap();
        validation::validate_layout(&scene).unwrap();
        let program = electrical_parameters(&scene);
        let plan = plan(&scene, &program, &installation_walls(&scene));
        assert!(program.switches + plan.sites.len() <= MAX_PLATES);
        let plates: Vec<_> = scene
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::WallOutlet)
            .collect();
        served += usize::from(!plates.is_empty());
        for (i, plate) in plates.iter().enumerate() {
            assert!(scene.wall_attachment_clear(plate));
            assert!(plates[..i].iter().all(|other| other
                .position
                .xz()
                .distance(plate.position.xz())
                >= plan.edge_gap + (plate.size.x + other.size.x) * 0.5 - 1e-5));
            let h = plate.position.y - scene.floor_height(plate.position.xz());
            if h > 0.7 {
                raised += 1;
            } else {
                let center = h + plate.size.y * 0.5;
                assert!((center - plan.outlet_center).abs() <= plan.tolerance + 1e-4);
                lifted += usize::from(center > program.outlet_height + 0.05);
            }
            wired += scene
                .objects
                .iter()
                .filter(|o| o.kind == ObjectKind::Cable && o.cable_target == Some(plate.id))
                .count();
        }
    }
    assert_eq!(served, 3);
    assert!(
        lifted > 0 && raised > 0 && wired > 0,
        "{lifted} {raised} {wired}"
    );
}
