use super::*;
use crate::scene::procedural_indoor::layout::IndoorLayout;

#[test]
fn patio_paths_end_at_the_dining_approach_without_displacing_a_door_path() {
    let mut decks = 0;
    let mut doors = 0;
    let mut joined = 0;
    let mut longest = 0_f32;
    for seed in 0..256 {
        let room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        let d = District::sample(&room);
        let ExteriorPlan {
            sites,
            windows,
            rows,
            ..
        } = ExteriorPlan::new(&room, &d);
        let sides = strips(&room, d.paving_width);
        let mut entries: Vec<_> = sites
            .iter()
            .enumerate()
            .filter(|(_, p)| p.kind == 0)
            .filter_map(|(i, p)| {
                buildings::main_entrance(p, &Building::in_scene(&room, p)).map(|t| (i, t))
            })
            .collect();
        let before = access::plan(&sides, &sites, &rows, &entries);
        let n = entries.len();
        let mut stats = Vec::new();
        ground::measure(&room, &windows, &d, &sites, &mut entries, &mut stats);
        decks += entries.len() - n;
        entries.sort_by_key(|&(i, _)| i);
        let paths = access::plan(&sides, &sites, &rows, &entries);
        assert_eq!(before.len(), paths.iter().filter(|w| !w.to_patio).count());
        for (w, t) in before.iter().zip(&paths) {
            assert_eq!((w.start, w.end), (t.start, t.end));
            doors += 1;
        }
        let mut a = Assembly::default();
        access::pave(&mut a, &paths, "floor");
        super::super::qualification::check(&a);
        for (i, w) in paths.iter().enumerate().filter(|(_, w)| w.to_patio) {
            let &(source, landing) = entries
                .iter()
                .find(|&&(j, _)| sites[j].seed == w.seed)
                .unwrap();
            assert_eq!(sites[source].kind, 2);
            let at = (w.start[0] + w.start[1]) * 0.5;
            assert!((at - landing.threshold - landing.outward * 0.003).length() < 1e-5);
            assert!((w.start[0].distance(w.start[1]) - 0.76).abs() < 1e-5);
            assert!(paths[..i]
                .iter()
                .all(|other| !w.span.overlaps(other.span, 0.09)));
            for (j, site) in sites.iter().enumerate() {
                let p = crate::scene::procedural_indoor::footprint::Footprint::oriented(
                    site.center,
                    site.size,
                    site.yaw,
                );
                assert!(j == source || !w.span.overlaps(p, 0.24));
            }
            for v in w.end {
                let strip = &sides[w.side];
                assert!((v - strip.lip()).dot(strip.outward).abs() < 1e-5);
            }
            joined += 1;
            longest = longest.max(w.length());
        }
    }
    eprintln!("walks to {joined}/{decks} dining decks, longest {longest:.1}m, {doors} door paths unchanged");
    assert!(joined > 12 && joined < decks && doors > 64 && longest > 3.);
}

#[test]
fn approaches_land_on_thresholds_and_clear_the_real_kerb_and_railing() {
    let room =
        IndoorManifest::generate_with_humans(44214, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    let district = District::sample(&room);
    let width = district.paving_width;
    let sides = strips(&room, width);
    let lip = sides[2].lip();
    let entry = Entrance {
        threshold: lip + Vec2::new(0.23, -3.5),
        outward: Vec2::from_angle(0.13).rotate(Vec2::Y),
        width: 1.14,
    };
    let site = Parcel {
        center: entry.threshold - entry.outward * 1.25,
        size: Vec2::new(3., 2.5),
        yaw: entry.outward.x.atan2(entry.outward.y),
        kind: 0,
        seed: 88,
    };
    let paths = access::plan(&sides, std::slice::from_ref(&site), &[], &[(0, entry)]);
    let path = &paths[0];
    assert_eq!(paths.len(), 1);
    assert_eq!(path.side, 2);
    assert!(((path.start[0] + path.start[1]) * 0.5).distance(entry.threshold) < 0.004);
    assert!(path
        .end
        .iter()
        .all(|v| ((v - lip).dot(sides[2].outward)).abs() < 1e-5));
    let mut assembly = Assembly::default();
    build(
        &mut assembly,
        &room,
        &district,
        &[],
        std::slice::from_ref(&site),
        &[],
        &[(0, entry)],
    );
    super::super::qualification::check(&assembly);
    for ((_, label), g) in &assembly.parts {
        if label != "other_structure" {
            continue;
        }
        for triangle in g.indices.as_chunks::<3>().0 {
            let v = triangle.map(|i| Vec3::from_array(g.positions[i as usize]));
            if v.iter().all(|p| (p.z - lip.y).abs() < 0.20) {
                assert!(
                    v.iter().all(|p| p.x <= lip.x + path.opening[0] + 0.021)
                        || v.iter().all(|p| p.x >= lip.x + path.opening[1] - 0.021),
                    "path blocked by {label}"
                );
            }
        }
    }
    let obstacle = Parcel {
        center: lip + Vec2::new(0., -1.65),
        size: Vec2::new(9., 1.50),
        yaw: 0.,
        kind: 1,
        seed: 89,
    };
    assert!(access::plan(&sides, &[site, obstacle], &[], &[(0, entry)]).is_empty());
    assert_eq!(
        access::intervals(0., 4., &[[-3., 1.], [0.5, 1.5], [2., 3.]]).collect::<Vec<_>>(),
        [(1.5, 2.), (3., 4.)]
    );
}

#[test]
fn walks_use_emitted_exterior_doors_across_a_population() {
    let mut connected = 0;
    for seed in (57300..57332).chain([44214, 57496]) {
        let room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        let ExteriorPlan { sites, rows, .. } = ExteriorPlan::new(&room, &District::sample(&room));
        let entries: Vec<_> = sites
            .iter()
            .enumerate()
            .filter(|(_, p)| p.kind == 0)
            .filter_map(|(i, p)| {
                let mut a = Assembly::default();
                let b = Building::in_scene(&room, p);
                let planned = buildings::main_entrance(p, &b);
                let emitted = buildings::build(&mut a, p, &b, None);
                assert_eq!(planned.is_some(), emitted.is_some());
                let entry = emitted?;
                let forecast = planned.unwrap();
                assert!((entry.width - forecast.width).abs() < 1e-5);
                assert!(entry.outward.distance(forecast.outward) < 1e-5);
                assert!(entry.threshold.distance(forecast.threshold) < 1e-5);
                let has_frame = a.parts.keys().any(|(_, l)| l.starts_with("door#"));
                assert!(has_frame);
                Some((i, entry))
            })
            .collect();
        let sides = strips(&room, District::sample(&room).paving_width);
        let walks = access::plan(&sides, &sites, &rows, &entries);
        connected += usize::from(!walks.is_empty());
        assert!(walks.len() <= 5);
        for (i, walk) in walks.iter().enumerate() {
            assert!(walks[..i].iter().all(|p| !walk.span.overlaps(p.span, 0.09)));
            assert!(rows
                .iter()
                .all(|p| !walk.span.overlaps(p.footprint(), 0.11)));
        }
    }
    assert!(
        connected >= 18,
        "only {connected} of 34 rooms had a feasible door approach"
    );
}
