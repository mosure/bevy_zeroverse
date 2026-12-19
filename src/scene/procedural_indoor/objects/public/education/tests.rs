use super::*;
use crate::scene::procedural_indoor::objects::{audit, build_object};
mod motion;

// Independent +Z ray/triangle intersection in door space.
fn front_depth(g: &Geometry, x: f32, y: f32) -> Option<f32> {
    let mut front = None;
    for tri in g.indices.as_chunks::<3>().0 {
        let at = |i: usize| Vec3::from(g.positions[tri[i] as usize]);
        let a = at(0);
        let b = at(1) - a;
        let c = at(2) - a;
        let d = Vec2::new(x, y) - a.truncate();
        let det = b.truncate().perp_dot(c.truncate());
        if det.abs() < 1e-12 {
            continue;
        }
        let u = d.perp_dot(c.truncate()) / det;
        let v = b.truncate().perp_dot(d) / det;
        if u >= 0. && v >= 0. && u + v <= 1. {
            let z = a.z + u * b.z + v * c.z;
            front = Some(front.map_or(z, |f: f32| f.max(z)));
        }
    }
    front
}

#[test]
fn punched_and_formed_stock_have_open_throats_and_folded_returns() {
    let mut families = std::collections::BTreeSet::new();
    for seed in 0..112 {
        let mut r = stream(seed, 731);
        let v = VentStock::sample(&mut r);
        let size = Vec3::new(
            r.random_range(0.18..0.52),
            r.random_range(0.27..1.70),
            r.random_range(0.014..0.023),
        );
        let rows = r.random_range(2..=6);
        let mut g = Geometry::default();
        v.build(&mut g, size, rows);
        families.insert((v.upper, v.lower, v.hooded));
        let centers: Vec<_> = v.centers(size.y, rows).collect();
        assert!(centers.windows(2).all(|p| p[1] - p[0] > v.slot_height_m));
        let n = centers.len();
        let reveals = n * if v.hooded { 12 } else { 8 };
        assert_eq!(g.positions.len(), 64 + 32 * n + 4 * reveals);
        assert_eq!(g.indices.len(), 108 + 108 * n + 6 * reveals);
        for y in centers {
            let x = size.x * 0.043;
            assert!(front_depth(&g, x, y - 0.44 * v.slot_height_m).is_none());
            let hood = front_depth(&g, x, y + 0.20 * v.slot_height_m);
            if v.hooded {
                assert!(hood.is_some_and(|z| z > size.z * 0.5 + 0.001));
            } else {
                assert!(hood.is_none());
            }
            assert!((front_depth(&g, size.x * 0.44, y).unwrap() - size.z * 0.5).abs() < 2e-6);
        }
        assert!(g.indices.len() / 3 < 1300);
    }
    assert_eq!(families.len(), 6);
}

#[test]
fn installed_banks_fit_the_admitted_volume_and_glazed_latches_land_on_stiles() {
    let mut fronts = std::collections::BTreeSet::new();
    let mut hands = std::collections::BTreeSet::new();
    for seed in 0..128 {
        let mut o = audit::fixture(ObjectKind::Locker, seed);
        o.size = super::super::dimensions(ObjectKind::Locker, seed);
        let p = parameters(&o);
        let fit = p.fittings.as_ref().unwrap();
        fronts.insert(p.front);
        let mesh = build_object(&o);
        audit::check(&o, &mesh).unwrap_or_else(|e| panic!("{seed}: {e}"));
        if let Some(label) = fit.case_label() {
            assert!(mesh
                .parts
                .keys()
                .any(|(s, k)| *s == Surface::Metal && k.starts_with(&label)));
        }
        let old = parameters_at(&o, FITTED_VERSION - 1);
        assert!(old.fittings.is_none());
        for (i, b) in p.bays.iter().enumerate() {
            let side = fit.handing.latch_side(i);
            hands.insert(side > 0.);
            if p.front != 2 {
                continue;
            }
            for (row, limits) in b.levels.windows(2).enumerate() {
                let lo = limits[0] + if row > 0 { p.panel_m * 0.5 } else { 0. };
                let hi = limits[1]
                    - if row + 1 < b.angles.len() {
                        p.panel_m * 0.5
                    } else {
                        0.
                    };
                let mut closed = p.clone();
                closed.bays[i].angles[row] = 0.;
                let mut leaf = Assembly::default();
                fit.door(
                    &mut leaf,
                    &o,
                    &closed,
                    [i, row],
                    "locker",
                    false,
                    &mut fronts::DoorStock::default(),
                );
                let w = b.width - 0.006;
                let stile = fit.stile_width_m.min(w * 0.17);
                let center = b.left + b.width * 0.5;
                let y = fit.handle_y(lo, hi);
                let latch = center + side * (w - stile) * 0.5;
                // Offset from the small latch while still over its structural stile.
                let solid = &leaf.parts[&(p.finish, "locker".to_owned())];
                let glass = &leaf.parts[&(Surface::ContainerGlass, "locker".to_owned())];
                assert!(front_depth(solid, latch, y + 0.07).is_some());
                assert!(front_depth(glass, latch, y).is_none());
                assert!(front_depth(glass, center, y).is_some());
                assert!(front_depth(solid, center, y).is_none());
                // There is no open slit between the panes and their frames.
                let join = center + side * (w * 0.5 - stile);
                assert!(front_depth(glass, join - side * 0.0004, y).is_some());
                assert!(front_depth(solid, join + side * 0.0017, y).is_some());
            }
        }
    }
    assert_eq!(fronts.len(), 4);
    assert_eq!(hands.len(), 2);
}

#[test]
fn bound_volumes_and_stacks_stay_inside_their_own_shelf() {
    let mut filled = 0;
    for seed in 0..80 {
        let mut o = audit::fixture(ObjectKind::Locker, seed);
        o.size = super::super::dimensions(ObjectKind::Locker, seed);
        let p = parameters(&o);
        for (bay, b) in p.bays.iter().enumerate() {
            for (row, limits) in b.levels.windows(2).enumerate() {
                let lo = limits[0] + if row > 0 { p.panel_m * 0.5 } else { 0. };
                let hi = limits[1]
                    - if row + 1 < b.angles.len() {
                        p.panel_m * 0.5
                    } else {
                        0.
                    };
                let mut a = Assembly::default();
                contents::build(
                    &mut a,
                    &o,
                    &p,
                    bay,
                    row,
                    (lo, hi),
                    crate::scene::procedural_indoor::layout::GENERATOR_VERSION,
                );
                if a.parts.is_empty() {
                    continue;
                }
                filled += 1;
                let (min, max) = a.bounds();
                assert!((min.y - lo).abs() < 0.001 && max.y < hi);
                assert!(
                    min.x >= b.left + 0.002 && max.x <= b.left + b.width - 0.002,
                    "shelf side in {seed}: {min:?} {max:?}"
                );
                assert!(
                    min.z >= -o.size.z * 0.5 + p.panel_m
                        && max.z <= -o.size.z * 0.5 + p.body_depth_m - 0.002
                );
            }
        }
    }
    assert!(filled > 80);
}

#[test]
fn free_locker_decks_never_displace_bound_volumes() {
    let mut mixed = 0;
    let mut multiple_prints = 0;
    for seed in 0..64 {
        let mut o = audit::fixture(ObjectKind::Locker, seed);
        o.variant = WALL_BANK;
        o.size = super::super::dimensions(ObjectKind::Locker, seed);
        let p = parameters(&o);
        let empty: Vec<_> = p.free_decks(&o).map(|d| (d.bay, d.tier)).collect();
        let mut books = 0;
        for (bay, b) in p.bays.iter().enumerate() {
            for (row, &open) in b.open.iter().enumerate() {
                let mut mesh = Assembly::default();
                contents::build(
                    &mut mesh,
                    &o,
                    &p,
                    bay,
                    row,
                    b.opening(row, p.panel_m),
                    changing::STORAGE_VERSION,
                );
                if !mesh.parts.is_empty() {
                    assert!(!empty.contains(&(bay, row)));
                    books += 1;
                    let mut titles = 0;
                    for ((surface, _), g) in &mesh.parts {
                        if *surface == Surface::PrintedPaper {
                            // Each jacket starts a new UV chart. Repeating a
                            // title would put two starts in this print slot.
                            assert_eq!(g.uvs.iter().filter(|&&p| p == [0., 1.]).count(), 1);
                            titles += 1;
                        }
                    }
                    multiple_prints += usize::from(titles >= 2);
                }
                if !open && p.front == 1 {
                    assert!(!empty.contains(&(bay, row)));
                }
            }
        }
        mixed += usize::from(books > 0 && !empty.is_empty());
    }
    assert!(multiple_prints > 8);
    assert!(mixed > 10);
}

#[test]
fn changing_locker_fittings_stay_inside_their_own_compartment_and_keep_its_label() {
    let mut furnished = 0;
    let mut empty = 0;
    for seed in 0..40 {
        let mut o = audit::fixture(ObjectKind::Locker, seed);
        o.size = super::super::dimensions(ObjectKind::Locker, seed);
        o.variant = CHANGING | WALL_BANK;
        let p = parameters(&o);
        audit::check(&o, &build_object(&o)).unwrap();
        for (bay, b) in p.bays.iter().enumerate() {
            for row in 0..b.open.len() {
                let bounds = b.opening(row, p.panel_m);
                let mut a = Assembly::default();
                changing::fittings(&mut a, &o, &p, bay, row, "locker");
                if a.parts.is_empty() {
                    empty += 1;
                    continue;
                }
                furnished += 1;
                let rear = -o.size.z * 0.5 + p.panel_m;
                for ((_, label), g) in a.parts {
                    assert_eq!(label, "locker");
                    for point in g.positions {
                        assert!(
                            point[0] >= b.left - 0.0002
                                && point[0] <= b.left + b.width + 0.0002
                                && point[1] >= bounds.0
                                && point[1] <= bounds.1
                                && point[2] >= rear - 0.0002
                                && point[2] < rear + p.body_depth_m - p.panel_m
                        );
                    }
                }
            }
        }
    }
    assert!(furnished > 10 && empty > 10);
}
