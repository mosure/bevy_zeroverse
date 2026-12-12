use super::*;
use crate::scene::procedural_indoor::layout::IndoorLayout;

#[test]
fn exposed_utility_runs_replay_preserve_ducts_and_reserve_their_roof_penetrations() {
    let mut exposed = 0;
    let mut previous = [0usize; 3];
    let mut current = [0usize; 3];
    let mut jackets = std::collections::BTreeSet::new();
    let mut paired = [false; 2];
    let mut timings = Vec::new();
    let mut example = None;
    for seed in 51_200..51_456 {
        let mut scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        scene
            .ceiling_installation
            .as_ref()
            .unwrap()
            .validate(&scene)
            .unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        scene.ceiling_installation = None;
        scene.objects.clear();
        scene.rug_supports.clear();
        scene.program.as_mut().unwrap().primary_zone = None;
        // Compare the two utility policies on the same shell. Later fixture
        // layouts can legitimately reserve different grid cells for vents.
        scene.generator_version = VERSION;
        let plan = CeilingInstallation::sample(&scene);
        scene.generator_version = VERSION - 1;
        let prior = CeilingInstallation::sample(&scene);
        if !plan.exposed_slab || scene.envelope.as_ref().unwrap().courtyard.is_some() {
            assert_eq!(plan, prior);
            continue;
        }
        exposed += 1;
        assert_eq!(plan.framing, prior.framing);
        assert!(plan.modules.starts_with(&prior.modules));
        assert!(plan.modules.len() - prior.modules.len() <= 2);
        for (index, kind) in [
            CeilingSystem::UtilityPipe,
            CeilingSystem::Conduit,
            CeilingSystem::CableTray,
        ]
        .into_iter()
        .enumerate()
        {
            let has = |p: &CeilingInstallation| {
                p.modules
                    .iter()
                    .any(|m| m.system == kind && m.size.xz().max_element() >= 1.50)
            };
            previous[index] += usize::from(has(&prior));
            current[index] += usize::from(has(&plan));
        }
        for m in &plan.modules[prior.modules.len()..] {
            let Some(CeilingShape::UtilityPipe(pipe)) = m.detail.as_ref().map(|d| &d.shape) else {
                continue;
            };
            if example.is_none() {
                let saved = serde_json::to_vec(m).unwrap();
                assert_eq!(m, &serde_json::from_slice::<CeilingModule>(&saved).unwrap());
                example = Some((seed, scene.layout));
            }
            jackets.insert(format!("{:?}", pipe.finish));
            paired[usize::from(pipe.paired)] = true;
            let tops = m.pipe_penetrations().unwrap();
            let g = m.geometry(&scene);
            for (lo, hi) in tops {
                let near_roof = g
                    .parts
                    .values()
                    .flat_map(|g| &g.positions)
                    .copied()
                    .map(Vec3::from_array)
                    .filter(|p| {
                        p.xz().cmpge(lo.xz()).all()
                            && p.xz().cmple(hi.xz()).all()
                            && (p.y - scene.ceiling_height(p.xz())).abs() < 0.015
                    })
                    .count();
                assert!(near_roof >= 8, "seed {seed}: pipe ends at ceiling");
            }
            for p in g
                .parts
                .values()
                .flat_map(|g| &g.positions)
                .copied()
                .map(Vec3::from_array)
            {
                assert!(
                    m.obstacles()
                        .any(|(a, b)| p.cmpge(a - 0.004).all() && p.cmple(b + 0.004).all()),
                    "seed {seed}: unreserved pipe vertex {p}"
                );
            }
        }
        scene.generator_version = VERSION;
        let mut replay = prior;
        let reservations = Reservations::new(&scene);
        let start = std::time::Instant::now();
        fit(&scene, &mut replay, &reservations);
        timings.push(start.elapsed().as_micros());
        assert_eq!(plan, replay);
    }
    timings.sort_unstable();
    eprintln!("{exposed} covered exposed rooms. >=1.5 m pipes/conduit/trays formerly {previous:?}, now {current:?}. Pipe fixture {example:?}. Utility fit p50/p95 {} / {} us.",timings[timings.len()/2],timings[timings.len()*95/100]);
    assert!(
        exposed >= 75
            && current[0] > exposed / 4
            && current[1] > previous[1]
            && current[2] > previous[2]
    );
    assert_eq!(jackets.len(), 3);
    assert_eq!(paired, [true, true]);
}
