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
        let plan = ExteriorPlan::new(&room, &District::sample(seed));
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
