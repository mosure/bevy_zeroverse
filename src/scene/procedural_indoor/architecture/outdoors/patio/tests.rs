use super::*;
use crate::scene::procedural_indoor::{
    architecture::outdoors::qualification::check, layout::IndoorLayout,
};

#[test]
fn patio_installations_fit_rotated_decks_and_replay_with_supported_materials() {
    let mut types = [0; 4];
    let mut max_triangles = 0;
    for seed in 0..192 {
        let p = Parcel {
            center: Vec2::new(11., -5.),
            size: Vec2::new(
                2.1 + 0.16 * (seed % 21) as f32,
                2.2 + 0.17 * (seed % 17) as f32,
            ),
            yaw: seed as f32 * 0.21,
            kind: 2,
            seed,
        };
        let p = seating::patio_frame(&p, TERRACE_VERSION);
        assert!(Dining::fit(&p, TERRACE_VERSION - 1).is_none());
        let Some(dining) = Dining::fit(&p, TERRACE_VERSION) else {
            types[0] += 1;
            continue;
        };
        let mut mesh = Assembly::default();
        dining.build(&mut mesh, &p, TERRACE_VERSION);
        max_triangles = max_triangles.max(check(&mesh));
        let mut replay = Assembly::default();
        Dining::fit(&p, TERRACE_VERSION)
            .unwrap()
            .build(&mut replay, &p, TERRACE_VERSION);
        assert_eq!(mesh.parts.len(), replay.parts.len());
        let frame = ground::Frame::new(p.center, p.yaw);
        let mut labels = std::collections::BTreeSet::new();
        for (key, g) in &mesh.parts {
            assert_eq!(g.positions, replay.parts[key].positions);
            assert_eq!(g.indices, replay.parts[key].indices);
            labels.insert(key.1.split('#').next().unwrap());
            for &[x, y, z] in &g.positions {
                let at = frame.local(Vec2::new(x, z));
                assert!(
                    at.abs().cmple(p.size * 0.5 - 0.05).all()
                        && (ground::PATIO - 1e-5..3.05).contains(&y),
                    "off patio {seed}: {at:?} {y}"
                );
            }
        }
        let use_index = match &dining.furniture {
            Furniture::Picnic { .. } => {
                assert!(labels.contains("bench"));
                1
            }
            Furniture::Cafe(cafe) => {
                assert!(labels.contains("chair"));
                assert!((2..=4).contains(&cafe.seats.len()));
                assert_eq!(labels.contains("other_structure"), cafe.shade.is_some());
                2 + usize::from(cafe.shade.is_some())
            }
        };
        assert!(labels.contains("table"));
        types[use_index] += 1;
    }
    assert!(types.iter().all(|&n| n >= 8), "{types:?}");
    assert!(max_triangles < 9_000, "{max_triangles}");
    eprintln!("192 patio fixtures [garden, picnic, cafe, shaded cafe] {types:?}; maximum dining triangles {max_triangles}");
}

#[test]
fn patio_parasol_frames_fill_their_bores_without_changing_the_dining_plan() {
    let mut posts = std::collections::BTreeSet::new();
    for seed in 0..512 {
        let p = Parcel {
            center: Vec2::ZERO,
            size: Vec2::new(5., 4.),
            yaw: 0.,
            kind: 2,
            seed,
        };
        let Some(now) = Dining::fit(&p, OPEN_EDGE_VERSION) else {
            continue;
        };
        let Furniture::Cafe(cafe) = &now.furniture else {
            continue;
        };
        let Some(shade) = &cafe.shade else { continue };
        let prior = Dining::fit(&p, TERRACE_VERSION).unwrap();
        assert_eq!(now.local_center, prior.local_center);
        assert_eq!(now.angle, prior.angle);
        let Furniture::Cafe(c) = prior.furniture else {
            panic!("lost terrace")
        };
        let old_shade = c.shade.unwrap();
        assert_eq!(old_shade.mast, 0.021);
        assert_eq!(old_shade.radius, shade.radius);
        assert_eq!(c.seats.len(), cafe.seats.len());
        posts.insert((shade.mast * 10000.).round() as u32);

        let mut a = Assembly::default();
        cafe.build(&mut a, seed, Transform::IDENTITY);
        let radius_at = |part: &str, y: f32| {
            a.parts
                .iter()
                .filter(|((_, label), _)| label.split('#').next() == Some(part))
                .flat_map(|(_, g)| &g.positions)
                .filter(|p| (p[1] - y).abs() < 1e-5)
                .map(|p| p[0].hypot(p[2]))
                .fold(f32::INFINITY, f32::min)
        };
        let bore = radius_at("table", cafe.height);
        let pole_foot = a
            .parts
            .iter()
            .filter(|((_, name), _)| name.starts_with("other_structure#"))
            .flat_map(|(_, g)| &g.positions)
            .map(|p| p[1])
            .fold(f32::INFINITY, f32::min);
        assert!((0.024..0.048).contains(&(cafe.height - pole_foot)));
        let post = radius_at("other_structure", pole_foot);
        assert!((post - shade.mast).abs() < 1e-6);
        assert!((bore - post - 0.003).abs() < 1e-6);
        // Inspect the sleeve immediately below the installed top. This
        // can be a short socket rather than a full-height pedestal.
        let sleeve = a
            .parts
            .iter()
            .filter(|((_, name), _)| name.starts_with("table#"))
            .flat_map(|(_, g)| &g.positions)
            .filter(|p| p[1] < pole_foot && p[1] > pole_foot - 0.032)
            .map(|p| p[0].hypot(p[2]))
            .fold(f32::INFINITY, f32::min);
        assert!(sleeve >= bore + 0.0059 && sleeve < 0.069);
        // The old 42 mm pole could disappear completely between pixel centres.
        // A three-metre canopy should read as supported even in a wide shot.
        let focal_px = if shade.radius >= 1.5 { 264. } else { 370. };
        assert!(2. * post * (PI / 12.).cos() * focal_px / 25. > 1.);
    }
    assert!(posts.len() >= 32, "{posts:?}");
}

#[test]
fn patio_program_population_in_actual_neighborhoods() {
    let mut uses = [0; 4];
    let mut room_types = [0; 5];
    let mut old_area = Vec::new();
    let mut new_area = Vec::new();
    for seed in 0..96 {
        let room = IndoorManifest::generate_with_humans(
            seed,
            IndoorLayout::Courtyard,
            [0., 0.65, 1.][seed as usize % 3],
            0,
            0.,
        )
        .unwrap();
        crate::scene::procedural_indoor::validation::validate_layout(&room)
            .unwrap_or_else(|e| panic!("courtyard {seed}: {e}"));
        let roof = room.envelope.as_ref().unwrap().courtyard.unwrap();
        let side = roof.galleries(room.room_size);
        let kind = match side.into_iter().filter(|&b| b).count() {
            1 => 0,
            2 if side[0] => 2,
            2 => 1,
            3 => 3,
            4 => 4,
            _ => unreachable!(),
        };
        room_types[kind] += 1;
        let plan = ExteriorPlan::new(&room, &District::sample(&room));
        new_area.push(roof.open_area_m2() / room.room_size.xz().element_product());
        let mut prior = room.clone();
        prior.generator_version = TERRACE_VERSION - 1;
        let old = super::super::super::super::envelope::EnvelopeProgram::sample(&mut prior)
            .courtyard
            .unwrap();
        old_area.push(old.open_area_m2() / room.room_size.xz().element_product());
        for p in plan.sites.iter().filter(|p| p.kind == 2) {
            let p = seating::patio_frame(p, room.generator_version);
            let index = match Dining::fit(&p, room.generator_version).map(|d| d.furniture) {
                None => 0,
                Some(Furniture::Picnic { .. }) => 1,
                Some(Furniture::Cafe(cafe)) => 2 + usize::from(cafe.shade.is_some()),
            };
            uses[index] += 1;
        }
    }
    assert!(room_types.iter().all(|&n| n >= 4) && uses.iter().all(|&n| n >= 6));
    for areas in [&mut new_area, &mut old_area] {
        areas.sort_unstable_by(f32::total_cmp);
    }
    eprintln!("96 furnished courtyards [single, L, opposite, U, cloister] {room_types:?}; opening fraction p10/p50/p90 {:.3}/{:.3}/{:.3} prior {:.3}/{:.3}/{:.3}; exterior patios [garden, picnic, cafe, shaded cafe] {uses:?}",new_area[9],new_area[48],new_area[86],old_area[9],old_area[48],old_area[86]);
}

#[test]
#[ignore = "paired CPU construction timings on 24 fixed furnished rooms"]
fn paired_patio_exterior_construction_cost() {
    use std::{hint::black_box, time::Instant};
    let mut elapsed = [Vec::new(), Vec::new()];
    let mut triangles = [Vec::new(), Vec::new()];
    for seed in 0..24 {
        let mut room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        let mut totals = [0.; 2];
        for pass in 0..3 {
            let first = (seed as usize + pass) % 2;
            for arm in [first, 1 - first] {
                room.generator_version = TERRACE_VERSION - 1 + arm as u32;
                let start = Instant::now();
                let mut assembly = Assembly::default();
                super::super::build(&mut assembly, &room);
                let t = start.elapsed().as_secs_f64() * 1000.;
                if pass > 0 {
                    totals[arm] += t;
                }
                if pass == 2 {
                    triangles[arm].push(
                        assembly
                            .parts
                            .values()
                            .map(|g| g.indices.len() / 3)
                            .sum::<usize>(),
                    );
                }
                black_box(assembly);
            }
        }
        for arm in 0..2 {
            elapsed[arm].push(totals[arm] / 2.);
        }
    }
    for arm in 0..2 {
        let t = &mut elapsed[arm];
        t.sort_unstable_by(f64::total_cmp);
        triangles[arm].sort_unstable();
        eprintln!("generator {} complete exterior CPU mesh ms median {:.2} p90 {:.2} total {:.1}, median triangles {}",
            TERRACE_VERSION-1 + arm as u32,(t[11]+t[12])*0.5,t[21],t.iter().sum::<f64>(),
            (triangles[arm][11]+triangles[arm][12])/2);
    }
}

#[test]
fn patio_borders_leave_every_diner_approach_and_shade_clear() {
    use crate::scene::procedural_indoor::envelope::courtyard::OPEN_EDGE_VERSION;
    let mut room =
        IndoorManifest::generate_with_humans(0, IndoorLayout::Courtyard, 0.65, 0, 0.).unwrap();
    let mut counts = [0; 3];
    let mut uses = [0; 3];
    for seed in 0..256 {
        let mut r = stream(seed, 0x6749);
        let p = Parcel {
            center: Vec2::new(4., -12.),
            size: Vec2::new(r.random_range(2.6..6.2), r.random_range(2.6..6.2)),
            yaw: r.random_range(-PI..PI),
            kind: 2,
            seed,
        };
        let Some(set) = Dining::fit(&p, room.generator_version) else {
            continue;
        };
        room.seed = seed;
        room.generator_version = OPEN_EDGE_VERSION - 1;
        assert!(set.border(&p, &room).is_empty());
        room.generator_version = OPEN_EDGE_VERSION;
        let mut plants = set.border(&p, &room);
        assert_eq!(plants, set.border(&p, &room));
        counts[plants.len()] += 1;
        if plants.is_empty() {
            continue;
        }
        uses[match &set.furniture {
            Furniture::Picnic { .. } => 0,
            Furniture::Cafe(c) => 1 + usize::from(c.shade.is_some()),
        }] += 1;
        let frame = ground::Frame::new(p.center, p.yaw);
        let mut deck = Assembly::default();
        let bed = ground::patio(&mut deck, &p, &mut plants, room.generator_version).unwrap();
        assert!(bed.inflate(0.08).intersect(set.with_access(&p)).is_empty());
        assert!(Divider::fit(&p, &set, &plants, room.generator_version).is_none());
        for plant in &plants {
            assert!(
                plant.position.y < ground::PATIO && bed.contains(frame.local(plant.position.xz()))
            );
        }
        let mut planted = Assembly::default();
        garden(&mut planted, &p, &plants, room.generator_version, None);
        for &point in planted.parts.values().flat_map(|g| &g.positions) {
            let at = frame.local(Vec3::from_array(point).xz());
            assert!(
                at.abs().cmplt(0.5 * p.size).all() && !set.with_access(&p).contains(at),
                "lot {seed}, plant enters the dining area at {at}"
            );
        }
        check(&planted);
        check(&deck);
    }
    eprintln!(
        "256 patio samples, dining by border plant count {counts:?} and planted by use {uses:?}"
    );
    assert!(counts.iter().all(|&n| n > 8) && uses.iter().all(|&n| n > 4));
}

#[test]
fn patio_dividers_leave_a_route_to_the_edge_and_fit_each_rotated_deck() {
    let mut counts = [0; 4];
    let mut deck_edges = [0; 4];
    let mut uses = [0; 3];
    let mut observed = 0;
    let mut max_cost = 0;
    for seed in 0..1024 {
        let mut r = stream(seed, 0xd29);
        let p = Parcel {
            center: Vec2::new(12., -9.),
            size: Vec2::new(r.random_range(2.32..7.5), r.random_range(2.18..6.2)),
            yaw: r.random_range(-PI..PI),
            kind: 2,
            seed,
        };
        let Some(table) = Dining::fit(&p, OPEN_EDGE_VERSION) else {
            continue;
        };
        let clear = table.with_access(&p);
        let landing = table.approach(&p);
        let frame = ground::Frame::new(p.center, p.yaw);
        assert!(landing.outward.is_normalized());
        assert!((landing.width - 0.76).abs() < 1e-5);
        for dist in [-0.38, 0., 0.38] {
            let point = frame.local(landing.threshold + landing.outward.perp() * dist);
            assert!(clear.inflate(1e-5).contains(point));
            assert!((p.size * 0.5 - point.abs()).min_element().abs() < 1e-5);
        }
        assert!(clear.contains(table.reserved.min) && clear.contains(table.reserved.max));
        let margin = p.size * 0.5 - clear.min.abs().max(clear.max.abs());
        let edge = usize::from(margin.y < margin.x);
        assert!(margin[edge].abs() < 1e-5);
        deck_edges[edge * 2 + usize::from(clear.min[edge].abs() < clear.max[edge].abs())] += 1;
        assert!(Divider::fit(&p, &table, &[], OPEN_EDGE_VERSION - 1).is_none());
        let divider = Divider::fit(&p, &table, &[], OPEN_EDGE_VERSION);
        assert_eq!(divider, Divider::fit(&p, &table, &[], OPEN_EDGE_VERSION));
        let mut metrics = Vec::new();
        Divider::measure(divider.as_ref(), &mut metrics);
        let has = |key| metrics.iter().any(|&(k, n)| k == key && n != 0.);
        let planted = has("exterior_patio_raised_planters");
        let screened = has("exterior_patio_screens");
        assert_eq!(divider.is_some(), planted || screened);
        counts[usize::from(planted) + 2 * usize::from(screened)] += 1;
        let Some(d) = divider else { continue };
        uses[match &table.furniture {
            Furniture::Picnic { .. } => 0,
            Furniture::Cafe(cafe) => 1 + usize::from(cafe.shade.is_some()),
        }] += 1;
        let mut a = Assembly::default();
        d.build(&mut a, &p, seed);
        let tris = check(&a);
        assert!(tris <= 1320, "lot {seed}: {tris}");
        max_cost = max_cost.max(tris);
        let mut embedded = false;
        let mut growth = false;
        let mut slats = false;
        for ((surface, label), g) in &a.parts {
            growth |= matches!(surface, Surface::Leaf | Surface::LeafLight);
            slats |= label.starts_with("other_structure");
            for &xyz in &g.positions {
                let pt = Vec3::from_array(xyz);
                let at = frame.local(pt.xz());
                assert!(
                    at.abs().cmplt(p.size * 0.5 - 0.060).all()
                        && !clear.inflate(0.060).contains(at),
                    "lot {seed}: {at} enters perimeter or route {clear:?}"
                );
                assert!((ground::PATIO - 0.010..ground::PATIO + 1.63).contains(&pt.y));
                embedded |= pt.y < ground::PATIO;
            }
        }
        assert!(embedded);
        assert_eq!(planted, growth);
        assert_eq!(screened, slats);
        observed += 1;
    }
    eprintln!("{observed} dividers, [bare, planter, screen, combined] {counts:?}, exits {deck_edges:?}, meal uses {uses:?}, peak {max_cost} triangles");
    assert!(counts.into_iter().all(|n| n > 32));
    assert!(deck_edges.into_iter().all(|n| n > 40));
    assert!(uses.into_iter().all(|n| n > 30));
}
