use super::*;
use std::collections::BTreeSet;

fn parcel(seed: u64) -> Parcel {
    Parcel {
        center: Vec2::new(9.3, -6.4),
        size: Vec2::new(5.4, 4.1),
        yaw: 0.37,
        kind: 2,
        seed,
    }
}

fn to_world(p: &Parcel, local: Vec2) -> Vec2 {
    p.center + (Quat::from_rotation_y(p.yaw) * Vec3::new(local.x, 0., local.y)).xz()
}

#[test]
fn seeded_courtyard_seating_fits_the_planting_and_its_own_access_space() {
    let mut counts = [0; 3];
    let mut bearings = BTreeSet::new();
    let mut frames = BTreeSet::new();
    let mut tilted = 0;
    let mut shortest = f32::INFINITY;
    let mut longest = 0.0_f32;
    for seed in 0..384 {
        let original = parcel(seed);
        let p = patio_frame(&original, FIRST_VERSION);
        let turn = ((p.yaw - original.yaw) / FRAC_PI_2).round() as i32;
        frames.insert(turn);
        let archived = patio_frame(&original, FIRST_VERSION - 1);
        assert_eq!((archived.size, archived.yaw), (original.size, original.yaw));
        for (x, z) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
            let world = to_world(&p, Vec2::new(x, z) * p.size);
            let delta = world - original.center;
            let local = Quat::from_rotation_y(-original.yaw) * Vec3::new(delta.x, 0., delta.y);
            assert!(local.xz().abs().abs_diff_eq(original.size * 0.5, 2e-5));
        }
        let bed = Rect::from_center_size(Vec2::new(0.32, -0.42), Vec2::new(1.65, 1.05));
        let seats = plan(&p, Some(bed), &[]);
        let repeat = plan(&p, Some(bed), &[]);
        let count = seats.iter().flatten().count();
        counts[count] += 1;
        if let [Some(a), Some(b)] = &seats {
            assert!(a.reserved.inflate(0.079).intersect(b.reserved).is_empty());
        }
        for (seat, copy) in seats.iter().flatten().zip(repeat.iter().flatten()) {
            assert_eq!(seat.object, copy.object);
            let o = &seat.object;
            let yaw = o.yaw - p.yaw;
            let cardinal = (yaw / FRAC_PI_2).round();
            bearings.insert((cardinal as i32).rem_euclid(4));
            tilted += usize::from((yaw - cardinal * FRAC_PI_2).abs() > 0.055);
            shortest = shortest.min(o.size.x);
            longest = longest.max(o.size.x);
            assert!((0.40..0.58).contains(&o.size.z));
            assert!((0.40..0.62).contains(&seat.approach));
            let mut physical = Rect::EMPTY;
            for x in [-o.size.x * 0.5, o.size.x * 0.5] {
                for z in [-o.size.z * 0.5, o.size.z * 0.5 + seat.approach] {
                    let world = o.transform().transform_point(Vec3::new(x, 0., z));
                    let delta = world.xz() - p.center;
                    let local = Quat::from_rotation_y(-p.yaw) * Vec3::new(delta.x, 0., delta.y);
                    physical = physical.union_point(local.xz());
                }
            }
            assert!(physical.min.abs_diff_eq(seat.reserved.min, 2e-5));
            assert!(physical.max.abs_diff_eq(seat.reserved.max, 2e-5));
            assert!(physical.intersect(bed.inflate(0.044)).is_empty());
            assert!(physical.min.cmpge(-p.size * 0.5 + 0.059).all());
            assert!(physical.max.cmple(p.size * 0.5 - 0.059).all());
        }
    }
    assert!(counts.iter().all(|&n| n > 15), "{counts:?}");
    assert_eq!((frames.len(), bearings.len()), (4, 4));
    assert!(tilted > 160 && shortest < 1.25 && longest > 2.7);
    let p = parcel(0);
    for seed in 0..64 {
        let mut r = stream(seed, 8);
        let blocked = Rect::from_center_size(Vec2::ZERO, p.size - 0.6);
        assert!(fit(&p, blocked, None, &mut r).is_none());
    }
}

#[test]
fn a_rotated_canopy_overhanging_its_bed_keeps_the_seat_and_approach_clear() {
    let mut installed = 0;
    for seed in 0..64 {
        let p = parcel(seed);
        let mut r = stream(seed, 19);
        let mut plant = fit(&p, Rect::EMPTY, None, &mut r).unwrap().object;
        let center = Vec2::new(-0.4, 0.3);
        let world = to_world(&p, center);
        plant.position = Vec3::new(world.x, -0.04, world.y);
        plant.kind = ObjectKind::Plant;
        plant.size = Vec3::new(2.31, 1.66, 0.96);
        plant.yaw = p.yaw + seed as f32 * 0.31;
        let bed = Rect::from_center_size(center, Vec2::splat(0.62));
        let mut expected = bed;
        for x in [-plant.size.x * 0.5, plant.size.x * 0.5] {
            for z in [-plant.size.z * 0.5, plant.size.z * 0.5] {
                let at = plant.transform().transform_point(Vec3::new(x, 0., z)).xz() - p.center;
                let local = Quat::from_rotation_y(-p.yaw) * Vec3::new(at.x, 0., at.y);
                expected = expected.union_point(local.xz());
            }
        }
        let plants = [plant];
        let bounds = planting(&p, Some(bed), &plants);
        assert!(bounds.min.abs_diff_eq(expected.min, 2e-5));
        assert!(bounds.max.abs_diff_eq(expected.max, 2e-5));
        for seat in plan(&p, Some(bed), &plants).into_iter().flatten() {
            assert!(seat.reserved.intersect(expected.inflate(0.044)).is_empty());
            installed += 1;
        }
    }
    assert!(installed >= 40);
}

// A top face directly beneath the sampled board must cover the bearing
// point. Checking triangle winding excludes the board's own bottom face.
fn top_at(a: &Assembly, point: Vec2, height: f32) -> bool {
    use crate::scene::procedural_indoor::envelope::ray_triangle;
    let origin = Vec3::new(point.x, height + 0.01, point.y);
    a.parts.values().any(|g| {
        g.indices.as_chunks::<3>().0.iter().any(|tri| {
            let p = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
            p.iter().all(|v| (v.y - height).abs() < 2e-6)
                && (p[1] - p[0]).cross(p[2] - p[0]).y > 0.
                && ray_triangle(origin, Vec3::NEG_Y, p).is_some()
        })
    })
}

#[test]
fn outdoor_sections_bear_on_matching_furniture_members_and_use_bench_semantics() {
    let mut modes = BTreeSet::new();
    for seed in 0..96 {
        let p = parcel(seed);
        let mut r = stream(seed, 41);
        let seat = fit(&p, Rect::EMPTY, None, &mut r).unwrap();
        let o = &seat.object;
        let program = bench::parameters(o);
        let across_depth = program.slats && program.longitudinal;
        let extent = if across_depth { o.size.z } else { o.size.x };
        let pitch = extent / program.divisions as f32;
        let span = program.span * o.size.xz();
        let underside = program.seat_height - program.seat_thickness;
        let mut local = Assembly::default();
        bench::build(&mut local, o, FIRST_VERSION);
        crate::scene::procedural_indoor::objects::audit::check(o, &local).unwrap();
        modes.insert((program.slats, across_depth, program.seat));
        if !program.slats && program.divisions > 1 {
            assert!((0.00399..=0.01201).contains(&(pitch * program.gap_fraction)));
        }
        for i in 0..program.divisions {
            let offset = pitch * (i as f32 + 0.5) - extent * 0.5;
            for sign in [-1., 1.] {
                let point = if across_depth {
                    Vec2::new(sign * span.x, offset)
                } else if program.divisions > 1 {
                    Vec2::new(offset, sign * span.y)
                } else {
                    Vec2::new(sign * span.x, 0.)
                };
                assert!(
                    top_at(&local, point, underside),
                    "unsupported section {i} on {seed}"
                );
                assert!(
                    top_at(&local, point, program.seat_height),
                    "uneven seat {seed}"
                );
            }
        }
        let mut world = Assembly::default();
        seat.build(&mut world, FIRST_VERSION);
        assert!(world.parts.keys().all(|(s, l)| matches!(
            s,
            Surface::Metal | Surface::WoodEdge | Surface::Concrete
        ) && l.split('#').next() == Some("bench")));
        let mut archive = Assembly::default();
        legacy(&mut archive, &p);
        assert!(archive
            .parts
            .keys()
            .all(|(_, l)| l.split('#').next() == Some("chair")));
    }
    assert_eq!(modes.len(), 4, "{modes:?}");
}

#[test]
fn courtyard_pocket_trees_root_in_real_soil_and_respect_bench_approaches() {
    use crate::scene::procedural_indoor::{
        envelope::{courtyard::LANDSCAPED_COURT_VERSION, ray_triangle},
        layout::IndoorLayout,
    };
    let mut outcomes = [0; 3];
    let mut with_seats = 0;
    for seed in 0..96 {
        let mut room = IndoorManifest::generate_with_humans(
            seed,
            IndoorLayout::Courtyard,
            [0., 0.65, 1.][seed as usize % 3],
            0,
            0.,
        )
        .unwrap();
        let d = District::sample(&room);
        let lots = ExteriorPlan::new(&room, &d);
        let sites = trees::sites(&room, &lots.sites);
        let mut installed = 0;
        assert!(sites.len() <= 3);
        assert!(sites.iter().filter(|&&i| lots.sites[i].kind == 2).count() <= 1);
        for (i, lot) in lots.sites.iter().enumerate().filter(|(_, p)| p.kind == 2) {
            let p = patio_frame(lot, room.generator_version);
            if patio::Dining::fit(&p, room.generator_version).is_some() {
                outcomes[0] += 1;
                continue;
            }
            let (mut plants, tree) = garden_stock(&room, &p, sites.contains(&i));
            let Some(t) = tree else {
                outcomes[1] += 1;
                continue;
            };
            outcomes[2] += 1;
            installed += 1;
            let mut deck = Assembly::default();
            let bed = ground::patio(&mut deck, &p, &mut plants, room.generator_version);
            let root = plants[t.stem].position;
            let hit = deck
                .parts
                .iter()
                .filter(|((s, _), _)| *s == Surface::Soil)
                .flat_map(|(_, g)| {
                    g.indices.as_chunks::<3>().0.iter().filter_map(|tri| {
                        ray_triangle(
                            root + Vec3::Y,
                            Vec3::NEG_Y,
                            tri.map(|k| Vec3::from_array(g.positions[k as usize])),
                        )
                    })
                })
                .min_by(f32::total_cmp)
                .unwrap();
            assert!((hit - 1.).abs() < 0.00001 && root.y < ground::PATIO - 0.04);
            let mut grove = Assembly::default();
            garden(&mut grove, &p, &plants, room.generator_version, Some(&t));
            let apex = root + Vec3::Y * t.canopy.height;
            assert!(grove
                .parts
                .iter()
                .filter(|((s, _), _)| *s == Surface::LeafLight)
                .flat_map(|(_, g)| &g.positions)
                .any(|&v| (Vec3::from_array(v).y - apex.y).abs() < 0.00001));
            let center = ground::Frame::new(p.center, p.yaw).local(root.xz());
            let crown = Rect::from_center_half_size(center, Vec2::splat(t.canopy.radius));
            let lot = Rect::from_center_size(Vec2::ZERO, p.size);
            assert!(lot.contains(crown.min) && lot.contains(crown.max));
            for seat in plan(&p, bed, &plants).into_iter().flatten() {
                assert!(seat.reserved.intersect(crown).is_empty());
                with_seats += 1;
            }
        }
        let mut measurements = Vec::new();
        ground::measure(
            &room,
            &lots.windows,
            &d,
            &lots.sites,
            &mut Vec::new(),
            &mut measurements,
        );
        assert_eq!(
            measurements
                .iter()
                .filter(|(name, _)| *name == "exterior_patio_specimen_trees")
                .map(|(_, n)| *n as usize)
                .sum::<usize>(),
            installed
        );
        room.generator_version = LANDSCAPED_COURT_VERSION - 1;
        assert!(trees::sites(&room, &lots.sites)
            .iter()
            .all(|&i| lots.sites[i].kind == 1));
    }
    eprintln!("96 neighborhoods, patio uses [dining, low planting, specimen tree] {outcomes:?}, benches with an approach beside these crowns {with_seats}");
    assert!(outcomes[2] >= 8 && with_seats >= 3);
}
