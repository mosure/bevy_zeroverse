use super::*;
use crate::scene::procedural_indoor::layout::IndoorLayout;

#[derive(Debug, Default)]
struct Coverage {
    any: usize,
    long: usize,
    primary: usize,
}

impl Coverage {
    fn record(&mut self, plan: &CeilingInstallation, primary: (Vec2, Vec2)) {
        let ducts = || {
            plan.modules.iter().filter(|m| {
                matches!(
                    m.system,
                    CeilingSystem::RoundDuct | CeilingSystem::RectangularDuct
                )
            })
        };
        self.any += usize::from(ducts().next().is_some());
        self.long += usize::from(ducts().any(|m| m.size.xz().max_element() * 0.94 >= 2.));
        self.primary +=
            usize::from(ducts().any(|m| {
                m.center.xz().cmpge(primary.0).all() && m.center.xz().cmple(primary.1).all()
            }));
    }
}

#[test]
fn covered_exposed_rooms_fit_visible_ducts_without_displacing_existing_services() {
    let mut old = Coverage::default();
    let mut current = Coverage::default();
    let mut exposed = 0;
    let mut fitted = [0usize; 2];
    let mut fit_us = Vec::new();
    for seed in (41_100..41_356).chain(732_000..732_256) {
        let mut scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        let primary = scene.primary_room_bounds();
        scene
            .ceiling_installation
            .as_ref()
            .unwrap()
            .validate(&scene)
            .unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        if [41_106, 41_110].contains(&seed) {
            crate::scene::procedural_indoor::validation::validate_geometry(&scene).unwrap();
        }
        scene.ceiling_installation = None;
        // Replay the installation phase before rugs, furniture and room selection.
        scene.rug_supports.clear();
        scene.objects.clear();
        scene.program.as_mut().unwrap().primary_zone = None;
        scene.generator_version = VERSION;
        let plan = CeilingInstallation::sample(&scene);
        scene.generator_version = VERSION - 1;
        let prior = CeilingInstallation::sample(&scene);
        if !plan.exposed_slab || scene.envelope.as_ref().unwrap().courtyard.is_some() {
            assert_eq!(plan, prior, "finished roof or open courtyard, seed {seed}");
            continue;
        }
        exposed += 1;
        old.record(&prior, primary);
        current.record(&plan, primary);
        assert_eq!(plan.framing, prior.framing);
        assert!(plan.modules.starts_with(&prior.modules), "seed {seed}");
        let added = &plan.modules[prior.modules.len()..];
        assert!(added.len() <= 2);
        for m in added {
            let (lo, hi) = m.body_bounds();
            assert!(scene.program.as_ref().unwrap().zones.iter().any(|z| lo
                .xz()
                .cmpge(z.min)
                .all()
                && hi.xz().cmple(z.max).all()));
            assert!(m.size.xz().max_element() >= 1.65 && m.size.y >= MIN_TRUNK_DEPTH);
            assert_eq!(
                m.suspension.as_ref().unwrap().len(),
                4,
                "duct saddles, seed {seed}"
            );
            let section = usize::from(m.system == CeilingSystem::RectangularDuct);
            fitted[section] += 1;
        }
        scene.generator_version = VERSION;
        let reserved = Reservations::new(&scene);
        let mut replay = prior;
        let start = std::time::Instant::now();
        fit_missing_runs(&scene, &mut replay, &reserved);
        fit_us.push(start.elapsed().as_micros());
        assert_eq!(replay, plan, "seed {seed} replay");
    }
    fit_us.sort_unstable();
    eprintln!("{exposed} covered exposed Mixed rooms. Previous {old:?}, current {current:?}. Additional round/rectangular {fitted:?}. Supplemental placement only, median {} us, p95 {} us.", fit_us[fit_us.len()/2], fit_us[fit_us.len()*95/100]);
    assert!(exposed >= 150);
    assert!(current.any * 100 >= exposed * 90 && current.long * 100 >= exposed * 85);
    assert!(current.primary * 100 >= exposed * 80);
    assert!(current.long > old.long && current.primary > old.primary);
    assert!(fitted.into_iter().all(|n| n > 10));
}

#[test]
fn fully_reserved_overhead_space_cannot_admit_a_recovery_duct() {
    let scene =
        IndoorManifest::generate_with_humans(6, IndoorLayout::OpenOffice, 0.65, 0, 0.).unwrap();
    let mut reserved = Reservations::new(&scene);
    reserved
        .fixtures
        .push((Vec3::splat(-100.), Vec3::splat(100.)));
    let mut plan = CeilingInstallation::default();
    for z in &scene.program.as_ref().unwrap().zones {
        assert!(!fit_bay(
            &scene,
            &mut plan,
            &reserved,
            &[],
            z,
            &mut stream(scene.seed, 1)
        ));
    }
    assert!(plan.modules.is_empty());
}

#[test]
fn a_light_splits_a_lane_and_a_low_beam_redirects_it() {
    let mut scene =
        IndoorManifest::generate_with_humans(6, IndoorLayout::OpenOffice, 0.65, 0, 0.).unwrap();
    scene.envelope = None;
    let reserved = Reservations {
        fixtures: vec![(Vec3::new(-0.5, 2.8, -0.2), Vec3::new(0.5, 3.8, 0.2))],
        fixture_bodies: Vec::new(),
        structure: Vec::new(),
        partitions: Vec::new(),
    };
    let lane = lane::Lane {
        axis: 0,
        at: 0.,
        width: 0.60,
        span: Vec2::new(-3., 6.),
    };
    let mut cuts = Vec::new();
    let beam = [(Vec3::new(1., 2.75, -1.), Vec3::new(4.8, 3.4, 1.))];
    let air = lane.clear_span(
        &scene,
        &reserved,
        &beam,
        2.60,
        std::iter::empty(),
        &mut cuts,
    );
    assert!(air.abs_diff_eq(Vec2::new(0.545, 6.), 1e-5));
    let beside = lane.clear_span(
        &scene,
        &reserved,
        &beam,
        2.90,
        std::iter::empty(),
        &mut cuts,
    );
    assert!(beside.abs_diff_eq(Vec2::new(-3., -0.545), 1e-5));
}
