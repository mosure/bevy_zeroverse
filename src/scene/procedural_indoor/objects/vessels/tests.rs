use super::*;
use crate::scene::procedural_indoor::objects::audit;
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn sampled_vessels_have_closed_shells_contact_feet_and_open_mouths() {
    let mut finishes = BTreeSet::new();
    let mut flutes = BTreeSet::new();
    let mut feet = BTreeSet::new();
    let mut triangles = Vec::new();
    for kind in [ObjectKind::Bowl, ObjectKind::Vase] {
        for seed in 0..128 {
            let mut o = audit::fixture(kind, seed);
            o.finish_seed = Some(seed);
            let p = parameters(&o);
            let mut a = Assembly::default();
            build(&mut a, &o, FITTED);
            let check = audit::check(&o, &a).unwrap_or_else(|e| panic!("{kind:?}/{seed}: {e}"));
            assert_eq!(check.batches, 1);
            assert_eq!(check.min_y_m, 0.);
            assert!((a.bounds().1.y - o.size.y).abs() < 1e-6);
            triangles.push(check.triangles);
            let g = a.parts.values().next().unwrap();
            let mut foot = 0;
            let mut center_top = 0.0_f32;
            for p in &g.positions {
                if p[1] == 0. && p[0].hypot(p[2]) > 0.001 {
                    foot += 1;
                }
                if p[0].hypot(p[2]) < 1e-7 {
                    center_top = center_top.max(p[1]);
                }
            }
            assert!(foot >= 3 && center_top > p.foot_recess_m && center_top < o.size.y * 0.25);
            assert!(
                g.indices.as_chunks::<3>().0.iter().all(|t| {
                    let [a, b, c] = t.map(|i| Vec2::from_array(g.uvs[i as usize]));
                    (b - a).perp_dot(c - a).abs() > 1e-12
                }),
                "{kind:?}/{seed}: zero-area PBR chart"
            );
            if seed < 16 {
                // Weld only coincident spatial vertices. UV wraps and shading
                // creases may split a vertex but every oriented edge needs a mate.
                let key =
                    |i: u32| g.positions[i as usize].map(|x| if x == 0. { 0 } else { x.to_bits() });
                let mut edges = BTreeMap::new();
                for t in g.indices.as_chunks::<3>().0 {
                    for j in 0..3 {
                        let (a, b) = (key(t[j]), key(t[(j + 1) % 3]));
                        let (pair, sign) = if a < b { ((a, b), 1) } else { ((b, a), -1) };
                        let entry = edges.entry(pair).or_insert((0, 0));
                        entry.0 += 1;
                        entry.1 += sign;
                    }
                }
                assert!(
                    edges.values().all(|e| *e == (2, 0)),
                    "{kind:?}/{seed}: open shell"
                );
            }
            finishes.insert(p.finish);
            flutes.insert(p.relief > 0.);
            feet.insert(p.foot_recess_m > 0.);
        }
    }
    assert_eq!((finishes.len(), flutes.len(), feet.len()), (4, 2, 2));
    triangles.sort_unstable();
    assert!(triangles.last().copied().unwrap() <= 8_000);
}

#[test]
fn turned_shoulders_stay_inside_control_radii_and_pass_through_every_station() {
    let knots = [
        (0., 0.36),
        (0.1, 0.41),
        (0.38, 0.97),
        (0.59, 0.78),
        (0.80, 0.32),
        (1., 0.43),
    ];
    for pair in knots.windows(2) {
        let [(a, ra), (b, rb)] = [pair[0], pair[1]];
        for j in 0..33 {
            let t = a + (b - a) * (j as f32 / 32.);
            let r = profile_radius(&knots, t);
            assert!(r >= ra.min(rb) - 1e-6 && r <= ra.max(rb) + 1e-6);
        }
    }
    for (t, r) in knots {
        assert!((profile_radius(&knots, t) - r).abs() < 1e-6);
    }
}

/// Scale the meridian by the least apothem across all sides. This is a
/// lower bound on separation even across the ridges of a fluted wall.
fn clearance(outer: &[Vec2], inner: &[Vec2]) -> f32 {
    let nearest = |vertices: &[Vec2], edges: &[Vec2]| {
        let mut squared = f32::INFINITY;
        for &v in vertices {
            for pair in edges.windows(2) {
                let delta = pair[1] - pair[0];
                let t = ((v - pair[0]).dot(delta) / delta.length_squared()).clamp(0., 1.);
                squared = squared.min(v.distance_squared(pair[0] + delta * t));
            }
        }
        squared
    };
    nearest(outer, inner).min(nearest(inner, outer)).sqrt()
}

#[test]
fn shallow_bowls_and_pinched_necks_keep_an_open_bore_and_wall_thickness() {
    for kind in [ObjectKind::Bowl, ObjectKind::Vase] {
        let sizes = if kind == ObjectKind::Bowl {
            [
                (100., 22.),
                (100., 42.),
                (299., 125.),
                (299., 66.),
                (137., 38.),
                (280., 97.),
            ]
        } else {
            [
                (65., 42.25),
                (65., 182.),
                (230., 150.),
                (230., 644.),
                (174., 58.),
                (75., 58.),
            ]
        };
        let mut styles = BTreeSet::new();
        let mut outlines = BTreeSet::new();
        let mut elongated = 0;
        for seed in 0..4096 {
            let mut o = audit::fixture(kind, seed);
            let (d, h) = sizes[seed as usize % sizes.len()];
            o.size = Vec3::new(d, h, d) * 0.001;
            let p = parameters(&o);
            let cut = Section::sample(&o, &p);
            styles.insert(cut.form as u8);
            outlines.insert(cut.outline as u8);
            elongated += usize::from(cut.axes.min_element() < 0.95);
            let ring = cut.ring(&p);
            let mut scale = 1_f32;
            for i in 0..cut.sides as usize {
                let a = ring.facet_point(i, 0.);
                let b = ring.facet_point(i, 1.);
                assert!(a.length() <= 1.00001);
                scale = scale.min(a.perp_dot(b).abs() / a.distance(b));
            }
            let profile = cut.shell(o.size.y, &p, &ring);
            let top = profile.iter().position(|v| v.1 >= o.size.y - 1e-6).unwrap();
            let base = profile.iter().rposition(|v| v.1 == 0.).unwrap();
            let xy = |&(r, y): &(f32, f32)| Vec2::new(scale * r, y);
            let outer: Vec<_> = profile[base..top - 1].iter().map(xy).collect();
            let inner: Vec<_> = profile[top + 2..profile.len() - 1].iter().map(xy).collect();
            assert!(outer.windows(2).all(|p| p[0].y < p[1].y));
            assert!(inner.windows(2).all(|p| p[0].y > p[1].y));
            assert!(inner.iter().all(|p| p.x > 0.002), "{kind:?}/{seed}");
            assert!(inner.last().unwrap().y > p.foot_recess_m + 0.001);
            for (a, b) in inner.iter().rev().zip(&outer[1..]) {
                assert_eq!(a.y, b.y);
                assert!(a.x < b.x);
            }
            let gap = clearance(&outer, &inner);
            assert!(gap > 0.001, "{kind:?}/{seed}: {gap} m {cut:?}");
        }
        assert_eq!(styles.len(), 6);
        assert_eq!(outlines.len(), 5);
        assert!((500..2200).contains(&elongated));
    }
}

#[test]
fn fitting_a_foot_preserves_variation_at_both_ends_of_the_stock_range() {
    for (kind, profiles) in [
        (ObjectKind::Vase, 0..6),
        // Straight-sided ramekins get their base width from the rim.
        (ObjectKind::Bowl, 0..4),
    ] {
        let o = audit::fixture(kind, 21);
        let mut p = parameters(&o);
        for profile in profiles {
            p.profile = profile;
            let radii = [0.32, 0.34, 0.68, 0.71].map(|foot| {
                p.foot = foot;
                Section::sample(&o, &p).outside(o.size.y)[0].0
            });
            assert!(radii.windows(2).all(|r| r[0] < r[1]), "{kind:?}/{profile}");
        }
    }
}

#[test]
fn fitted_stock_expands_outlines_at_fixed_size_with_less_mesh_work() {
    for kind in [ObjectKind::Bowl, ObjectKind::Vase] {
        let mut shapes = Vec::new();
        let mut old_cost = 0;
        let mut new_cost = 0;
        for seed in 0..72 {
            let o = audit::fixture(kind, seed);
            let old = build_object_at_version(&o, None, FITTED - 1);
            let a = build_object(&o);
            old_cost += old.parts.values().map(|g| g.indices.len()).sum::<usize>();
            new_cost += a.parts.values().map(|g| g.indices.len()).sum::<usize>();
            shapes.push(audit::descriptor(&o, &a));
            if seed % 8 == 0 {
                let mut recolored = o.clone();
                recolored.finish_seed = Some(seed ^ 19);
                let repeat = build_object(&recolored);
                let before = a.parts.values().next().unwrap();
                let after = repeat.parts.values().next().unwrap();
                assert_eq!(before.positions, after.positions);
                assert_eq!(before.normals, after.normals);
                assert_eq!(before.indices, after.indices);
                // The shared material pass shifts the origin of metal UVs.
                // Changing the finish cannot stretch or rotate a chart.
                let delta = |a: &[f32; 2], b: &[f32; 2]| Vec2::from(*a) - Vec2::from(*b);
                let shift = delta(&before.uvs[0], &after.uvs[0]);
                assert_eq!(before.uvs.len(), after.uvs.len());
                assert!(before
                    .uvs
                    .iter()
                    .zip(&after.uvs)
                    .all(|(a, b)| (delta(a, b) - shift).abs().max_element() < 1e-6));
            }
        }
        assert!(new_cost < old_cost);
        assert!(audit::representatives(&shapes, 0.03).len() >= 60);
    }
}
