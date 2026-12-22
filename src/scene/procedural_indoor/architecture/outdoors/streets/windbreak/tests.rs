use super::*;
use crate::scene::procedural_indoor::layout::IndoorLayout;

#[test]
fn patio_windbreaks_keep_their_roots_and_break_up_the_trunk_line() {
    let mut leaders = [0; 3];
    let mut triangles = 0;
    let mut offsets = Vec::new();
    const BASE: Vec3 = Vec3::new(17., 0.15, -13.);
    for seed in 0..384 {
        let mut r = stream(seed, 3702);
        let h = r.random_range(2.3..9.4);
        let habit = [Habit::Vase, Habit::Spreading, Habit::FlatTopped][seed as usize % 3];
        let spread = (habit.radius_ratio(&mut r) * h).min(r.random_range(0.7..2.4));
        let mut tree = Assembly::default();
        canopy::build(&mut tree, BASE, habit, spread, h, &mut r);
        let n = qualification::check(&tree);
        assert!(n <= 450);
        triangles += n;
        let wood = tree
            .parts
            .iter()
            .find(|((s, _), _)| *s == Surface::Bark)
            .unwrap()
            .1;
        // The first three six-sided rings mark the foot, the short
        // vertical section and the first fork, with a repeated UV seam.
        let ring = |i: usize| {
            wood.positions[i * 7..i * 7 + 6]
                .iter()
                .map(|p| Vec3::from_array(*p) - BASE)
                .sum::<Vec3>()
                / 6.
        };
        let fork = ring(2);
        assert!(ring(0).length() < 1e-5 && ring(1).xz().length() < 1e-5);
        assert!((0.15..0.56).contains(&(fork.y / h)));
        offsets.push(fork.xz().length() / spread);
        // A closed tube has a cap vertex on each end. Each leader
        // meets the trunk at the same physical fork.
        let forks = wood
            .positions
            .iter()
            .filter(|p| (Vec3::from_array(**p) - BASE).distance(fork) < 1e-5)
            .count()
            - 1;
        leaders[forks - 1] += 1;
        for p in tree.parts.values().flat_map(|g| &g.positions) {
            let v = Vec3::from_array(*p) - BASE;
            assert!(v.xz().length() <= spread + 1e-5 && (-1e-5..=h + 1e-5).contains(&v.y));
        }
    }
    offsets.sort_by(f32::total_cmp);
    eprintln!("384 garden trees stems {leaders:?}, fork offset relative to radius p10 {:.3} p90 {:.3}, mean triangles {:.1}", offsets[38],offsets[345],triangles as f32/384.);
    assert!(leaders.iter().all(|n| *n > 70));
    assert!(offsets[38] < 0.08 && offsets[345] > 0.18);
}

fn across_terrace(
    row: &Belt,
    windows: &[WindowView],
    sites: &[Parcel],
    terraces: &[midground::Terrace],
) -> bool {
    let sight = Footprint::oriented(row.center, Vec2::ZERO, 0.);
    windows.iter().any(|w| {
        let faces = (row.center - w.center).dot(w.normal) > 0.;
        let crosses = |s: &Parcel| {
            Footprint::oriented(s.center, s.size, s.yaw).obstructs_view(w.center, sight)
        };
        faces
            && sites.iter().any(|s| matches!(s.kind, 2 | 3) && crosses(s))
            && !sites.iter().any(|s| s.kind == 0 && crosses(s))
            && !terraces
                .iter()
                .any(|t| t.footprint().obstructs_view(w.center, sight))
    })
}

#[test]
fn courtyard_windbreaks_respect_access_sky_and_district_stock() {
    let mut open = 0;
    let mut planted = 0;
    let mut trees = 0;
    let mut forms = [0; 4];
    let mut peaks = [0; 2];
    let mut patios = [0; 4];
    let mut styles = [0usize; 3];
    let mut enclosed = [0usize; 2];
    let mut peak = 0;
    for (layout, seed) in [IndoorLayout::Courtyard, IndoorLayout::Mixed]
        .into_iter()
        .flat_map(|l| (0..256).map(move |s| (l, s)))
    {
        let mut scene = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.).unwrap();
        let district = District::sample(&scene);
        let ExteriorPlan {
            sites,
            windows,
            rows,
            ..
        } = ExteriorPlan::new(&scene, &district);
        let mut doors: Vec<_> = sites
            .iter()
            .enumerate()
            .filter(|(_, p)| p.kind == 0)
            .filter_map(|(i, p)| {
                buildings::main_entrance(p, &Building::in_scene(&scene, p)).map(|d| (i, d))
            })
            .collect();
        let sides = strips(&scene, district.paving_width);
        let mut out = Vec::new();
        ground::measure(&scene, &windows, &district, &sites, &mut doors, &mut out);
        let paths = access::plan(&sides, &sites, &rows, &doors);
        let apron = ground::forecourts(&scene, &windows, &district);
        let landscape = plan(&scene, &district, &windows, &sites, &rows, &paths);
        let belts = &landscape.trees;
        let exposed = scene
            .envelope
            .as_ref()
            .and_then(|e| e.courtyard)
            .is_some_and(|r| r.open_edges(scene.room_size).contains(&true));
        if !exposed {
            assert_eq!(
                plan(&scene, &district, &[], &sites, &rows, &paths),
                Plan::default()
            );
            assert!(belts.len() <= 2);
            for b in belts {
                assert!(
                    across_terrace(b, &windows, &sites, &rows),
                    "patio {seed}: {b:?}"
                );
            }
        }
        scene.world_yaw = 1.38;
        assert_eq!(
            landscape,
            plan(&scene, &district, &windows, &sites, &rows, &paths)
        );
        scene.generator_version = OPEN_EDGE_VERSION - 1;
        assert_eq!(
            plan(&scene, &district, &windows, &sites, &rows, &paths),
            Plan::default()
        );
        scene.generator_version = OPEN_EDGE_VERSION;
        let limit =
            0.965 * crate::scene::procedural_indoor::architecture::background::radius(&scene);
        let boundaries = &landscape.boundaries;
        assert!(boundaries.len() <= 3);
        enclosed[usize::from(exposed)] += usize::from(!boundaries.is_empty());
        let mut occupied = apron.clone();
        occupied.extend(paths.iter().map(|w| w.span));
        occupied.extend(rows.iter().map(midground::Terrace::footprint));
        occupied.extend(
            sites
                .iter()
                .map(|p| Footprint::oriented(p.center, p.size, p.yaw)),
        );
        occupied.extend(
            sides
                .iter()
                .map(|s| Footprint::oriented((s.min + s.max) * 0.5, s.max - s.min, 0.)),
        );
        occupied.extend(belts.iter().map(|b| b.footprint()));
        let mut added = 0;
        for &s in boundaries {
            styles[s.style as usize] += 1;
            let p = Footprint::oriented(s.center, s.size, s.yaw);
            assert!(occupied.iter().all(|&q| !p.overlaps(q, 0.65)));
            occupied.push(p);
            let mut a = Assembly::default();
            s.build(&mut a);
            added += qualification::check(&a);
            let mut extrema = [f32::MAX, f32::MIN];
            for v in a
                .parts
                .values()
                .flat_map(|g| &g.positions)
                .copied()
                .map(Vec3::from_array)
            {
                let local = Vec2::from_angle(s.yaw).rotate(v.xz() - s.center);
                assert!(
                    local.abs().cmple(s.size * 0.5 + 1e-4).all(),
                    "{seed} {s:?} at {v}"
                );
                assert!(v.length() < limit);
                extrema[0] = extrema[0].min(v.y - ground::GRADE);
                extrema[1] = extrema[1].max(v.y - ground::GRADE);
            }
            assert!(
                extrema[0] < 0. && extrema[1] <= s.height + 1e-4 && extrema[1] > 0.70 * s.height
            );
        }
        peak = peak.max(added);
        let mut triangles = 0;
        let mut total = 0;
        for (i, &b) in belts.iter().enumerate() {
            let p = b.footprint();
            assert!(belts[..i].iter().all(|v| !p.overlaps(v.footprint(), 0.65)));
            assert!(sites
                .iter()
                .all(|s| !p.overlaps(Footprint::oriented(s.center, s.size, s.yaw), 0.65)));
            assert!(paths.iter().all(|w| !p.overlaps(w.span, 0.65)));
            assert!(rows.iter().all(|row| !p.overlaps(row.footprint(), 0.65)));
            assert!(apron.iter().all(|a| !p.overlaps(*a, 0.65)));
            for side in &sides {
                let strip =
                    Footprint::oriented((side.min + side.max) * 0.5, side.max - side.min, 0.);
                assert!(!p.overlaps(strip, 0.65));
            }
            let mut a = Assembly::default();
            b.build(&mut a);
            let mut roots = 0;
            let soil = a
                .parts
                .iter()
                .find(|((s, _), _)| *s == Surface::Soil)
                .unwrap()
                .1;
            let top = soil.positions.iter().map(|v| v[1]).fold(f32::MIN, f32::max);
            for ((surface, _), g) in &a.parts {
                for &point in &g.positions {
                    let v = Vec3::from_array(point);
                    let local = Vec2::from_angle(b.yaw).rotate(v.xz() - b.center);
                    assert!(
                        local.abs().cmple(b.size * 0.5 + 0.0001).all(),
                        "{seed}: {v} {b:?}"
                    );
                    assert!(v.length() < limit && v.y <= b.height + 0.0001);
                    if *surface != Surface::Soil {
                        assert!(v.y >= top - 0.0001);
                        roots += usize::from(*surface == Surface::Bark && (v.y - top).abs() < 1e-4);
                    }
                }
            }
            assert!(roots >= 6 * b.count);
            triangles += qualification::check(&a);
            total += b.count;
            if exposed {
                forms[b.habit as usize] += b.count;
            }
        }
        if !exposed {
            assert!(total <= vista::MAX_STEMS && triangles <= 3300);
            patios[0] += 1;
            patios[1] += usize::from(!belts.is_empty());
            patios[2] += total;
            patios[3] = patios[3].max(triangles);
            continue;
        }
        open += 1;
        planted += usize::from(!belts.is_empty());
        trees += total;
        peaks[0] = peaks[0].max(total);
        peaks[1] = peaks[1].max(triangles);
        assert!(total <= MAX_TREES && triangles <= 6900);
    }
    eprintln!("courtyard windbreaks {planted}/{open} openings, {trees} trees {forms:?}, peak trees/triangles {peaks:?}");
    assert!(planted > open / 2 && planted + 6 < open);
    assert!(trees > 4 * planted && forms.into_iter().all(|n| n > 12));
    let [rooms, lots, stems, stem_peak] = patios;
    eprintln!("window views {lots}/{rooms} planted, {stems} trees, peak {stem_peak} triangles");
    assert!(lots >= 24 && lots < rooms && stems >= lots * 2);
    eprintln!("garden boundaries: {enclosed:?} installed, {styles:?} masonry/timber/hedge spans, peak {peak} triangles");
    assert!(enclosed[0] > 60 && enclosed[0] + 45 < rooms);
    assert!(enclosed[1] > open / 2 && enclosed[1] + 6 < open);
    assert!(styles.into_iter().all(|n| n >= 24));
    assert!(peak <= 1050);
}
