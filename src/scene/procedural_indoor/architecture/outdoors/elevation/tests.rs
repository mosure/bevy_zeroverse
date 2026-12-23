use super::*;
use crate::scene::procedural_indoor::layout::{AdjoiningAlcove, AdjoiningReturn, AdjoiningSpace};

fn office() -> IndoorManifest {
    let mut room =
        IndoorManifest::generate_with_humans(7652317, IndoorLayout::OpenOffice, 0.65, 0, 0.)
            .unwrap();
    room.generator_version = VERSION;
    assert!(!window_openings(&room).is_empty());
    room
}

#[test]
fn elevation_follows_the_site_without_locking_a_use_to_one_level() {
    let mut room = office();
    let mut rates = vec![];
    for layout in [
        IndoorLayout::Restaurant,
        IndoorLayout::Lounge,
        IndoorLayout::OpenOffice,
    ] {
        room.layout = layout;
        let mut counts = [0; 4];
        let mut grade_streets = 0;
        let (mut no_solar, mut frequent_solar) = (0, 0);
        for seed in 10000..11024 {
            room.seed = seed;
            let level = District::sample(&room).elevation;
            counts[level.storeys as usize] += 1;
            if level.storeys == 0 {
                assert_eq!(level.rise, 0.);
                assert_eq!(level.solar_fraction, 0.);
                grade_streets += usize::from(level.street.is_some());
            } else {
                assert!(level.street.is_some());
                assert!((0.0..=0.41).contains(&level.solar_fraction));
                no_solar += usize::from(level.solar_fraction == 0.);
                frequent_solar += usize::from(level.solar_fraction > 0.25);
                assert!((2.83..3.85).contains(&(level.rise / f32::from(level.storeys))));
            }
        }
        assert!(counts.iter().all(|&v| v > 3), "{layout:?} {counts:?}");
        assert!(grade_streets > 20 && grade_streets < counts[0] / 3);
        assert!(no_solar > 3 && frequent_solar > 3);
        rates.push(1. - counts[0] as f32 / 1024.);
    }
    assert!(
        rates[0] > 0.06 && rates[2] < 0.69 && rates.windows(2).all(|x| x[1] - x[0] > 0.10),
        "{rates:?}"
    );
    let mut room = office();
    let expected = District::sample(&room).elevation;
    assert_eq!(expected.storeys, 3);
    room.world_yaw = 1.85;
    assert_eq!(expected, District::sample(&room).elevation);
    room.generator_version = VERSION - 1;
    assert_eq!(District::sample(&room).elevation, Elevation::default());
    room.generator_version = VERSION;
    room.layout = IndoorLayout::Courtyard;
    assert_eq!(District::sample(&room).elevation, Elevation::default());
}

#[test]
fn lifted_foundations_follow_the_grade_loop_even_at_stepped_returns() {
    let mut room = office();
    for kind in 0..4 {
        room.adjoining = Some(AdjoiningSpace {
            depth_m: 2.7,
            side_return: (kind == 1 || kind == 2).then_some(AdjoiningReturn {
                split_x_m: 0.4,
                positive_x: kind == 2,
                extra_depth_m: 1.3,
            }),
            alcove: (kind == 3).then_some(AdjoiningAlcove {
                min_x_m: -0.8,
                max_x_m: 1.2,
                extra_depth_m: 1.7,
            }),
            ..default()
        });
        let district = District::sample(&room);
        let mut a = Assembly::default();
        let perimeter = ground::grade(&mut a, &room, &window_openings(&room), &district);
        let mut length = 0.;
        for &[p, q] in &perimeter {
            assert_eq!(p.y, ground::GRADE);
            assert!(p != q && (p.x == q.x || p.z == q.z));
            assert_eq!(
                perimeter.iter().filter(|edge| edge[0] == q).count(),
                1,
                "open at {q}"
            );
            length += p.distance(q);
        }
        let expected =
            2. * (room.room_size.x + room.room_size.z + 2. + room.adjoining_space().max_depth());
        assert!(
            (length - expected).abs() < 1e-4,
            "kind={kind} perimeter={perimeter:?}"
        );
        let n = perimeter.len();
        let site = district.elevation;
        site.place(&mut a, perimeter);
        let tall = a
            .parts
            .values()
            .flat_map(|g| {
                g.indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|tri| tri.map(|k| Vec3::from(g.positions[k as usize])))
            })
            .filter(|t| {
                t.iter().any(|p| p.y == EXTERIOR_APRON_Y)
                    && t.iter().any(|p| p.y == ground::GRADE - site.rise)
            })
            .count();
        assert_eq!(tall, 2 * n);
        qualification::check(&a);
    }
}

#[test]
fn distant_streets_fit_between_lots_and_the_inscribed_sky() {
    let mut room = office();
    let mut peak = 0;
    let mut planted = [0; 2];
    for seed in 0..40 {
        room.seed = seed;
        room.room_size.x = 5. + (seed % 5) as f32 * 4.;
        room.room_size.z = 4. + (seed % 9) as f32 * 2.35;
        let mut district = District::sample(&room);
        let storeys = (seed % 4) as u8;
        let site = Elevation {
            storeys,
            rise: f32::from(storeys) * [3.84, 2.84][(seed as usize / 4) % 2],
            street: Some(if storeys == 0 { 9.85 } else { 4.85 }),
            solar_fraction: 0.41,
        };
        district.elevation = site;
        let mut a = Assembly::default();
        buildings::skyline::build(&mut a, &room, &district);
        site.place(&mut a, vec![]);
        peak = peak.max(qualification::check(&a));
        // Planter boxes on the sidewalk finish below 55 cm. The longer
        // beds should remain above them and support a crown on each lot,
        // whether they stand in the street or on the roof across from us.
        let fraction = buildings::skyline::planted_fraction(&room, &district);
        let beds = a
            .parts
            .iter()
            .filter(|((s, _), _)| *s == Surface::Soil)
            .flat_map(|(_, g)| g.positions.as_chunks::<4>().0)
            .filter(|face| face.iter().all(|p| p[1] > 0.70))
            .count();
        assert_eq!(beds > 0, fraction > 0.);
        if beds > 0 {
            planted[usize::from(storeys > 0)] += 1;
            let count = beds as f32 / fraction;
            assert!((14.0..=24.0).contains(&count.round()) && (count - count.round()).abs() < 1e-4);
            assert!(a
                .parts
                .iter()
                .any(|((s, _), g)| *s == Surface::Bark && g.positions.iter().any(|p| p[1] > 0.7)));
        }
        let sky = super::super::super::background::radius(&room);
        let inner = site.radius(&room);
        for ((_, name), g) in &a.parts {
            for vertex in &g.positions {
                let p = Vec3::from(*vertex);
                assert!(
                    p.length() < sky * 0.977,
                    "seed={seed} {name} beyond shell {p:?}"
                );
                assert!(
                    p.xz().length() >= inner,
                    "seed={seed} {name} in near lots {p:?}"
                );
            }
        }
    }
    assert!(planted.into_iter().all(|n| n > 0));
    assert!(peak < 32_000, "{peak} triangles");
}

#[test]
fn low_roofs_still_close_the_street_below_the_clerestory() {
    use crate::scene::procedural_indoor::envelope::ray_triangle;

    // A line out of the upper sash of studio 7651567, eight degrees
    // down, used to reach the sphere below the local horizon. Trace
    // only the far row so a closer tree or screen cannot hide the bug.
    let mut room =
        IndoorManifest::generate_with_humans(7_651_567, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    room.generator_version = VERSION;
    let district = District::sample(&room);
    assert_eq!(district.elevation.storeys, 3);
    let mut a = Assembly::default();
    buildings::skyline::build(&mut a, &room, &district);
    district.elevation.place(&mut a, vec![]);
    let p = Vec3::new(9.855493, 2.4410362, 0.6315972);
    let ray = Vec3::new(0.8812342, -0.13917309, 0.45172685);
    for turn in [-0.025, 0., 0.025] {
        let d = Quat::from_rotation_y(turn) * ray;
        assert!(a.parts.values().any(|g| {
            g.indices.as_chunks::<3>().0.iter().any(|indices| {
                let tri = indices.map(|i| Vec3::from(g.positions[i as usize]));
                let [a, b, c] = tri;
                (b - a).cross(c - a).dot(d) < 0. && ray_triangle(p, d, tri).is_some()
            })
        }));
    }
}

/// Representative, paired CPU audit of just the geometry shared by RGB,
/// geometry annotations and the shadow casters. Interleave both versions to
/// avoid measuring a cold allocator for one population and a warm one for the other.
#[test]
#[ignore = "paired exterior CPU construction and mesh integrity over 192 sites"]
fn compare_exterior_assembly_at_the_same_apertures() {
    use std::time::Instant;
    for seed in 7_651_001..7_651_193 {
        let mut room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        room.generator_version = VERSION;
        let level = District::sample(&room).elevation;
        let mut sizes = [(0, 0); 2];
        let mut micros = [0_u128; 2];
        for (i, version) in [0, 1, 1, 0].into_iter().enumerate() {
            let k = version ^ (seed as usize & 1);
            room.generator_version = VERSION - 1 + k as u32;
            let mut a = Assembly::default();
            let t = Instant::now();
            super::super::build(&mut a, &room);
            micros[k] += t.elapsed().as_micros();
            if i < 2 {
                sizes[k] = (qualification::check(&a), a.parts.len());
                if k == 1 && level.storeys > 0 {
                    assert!(a.parts.values().any(|g| g
                        .positions
                        .iter()
                        .any(|p| p[1] == ground::GRADE - level.rise)));
                }
            } else {
                assert_eq!(
                    sizes[k],
                    (
                        a.parts.values().map(|g| g.indices.len() / 3).sum(),
                        a.parts.len()
                    )
                );
            }
        }
        println!(
            "SITE {seed} {:?} {} {} {} {} {} {} {}",
            room.layout,
            level.storeys,
            micros[0] / 2,
            micros[1] / 2,
            sizes[0].0,
            sizes[1].0,
            sizes[0].1,
            sizes[1].1
        );
    }
}
