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
            let profile = cut.shell(o.size.y, &p, &ring).profile;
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
            // Measure the vessel alone at the original stock size.
            // A fitted arrangement reserves part of its height for stems.
            let mut o = audit::fixture(kind, seed);
            o.variant = (seed % 3) as u32;
            let old = build_object_at_version(&o, None, FITTED - 1);
            let a = build_object(&o);
            assert_eq!(a.parts.len(), 1);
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

#[test]
fn arrangements_reach_the_lip_inside_the_neck_and_stay_on_their_support() {
    use crate::scene::procedural_indoor::materials::{finish_slot, registered_finish};
    let mut finishes = BTreeSet::new();
    let mut forms = BTreeSet::new();
    let mut bouquets = BTreeSet::new();
    let mut grasses = BTreeSet::new();
    let mut disc_finishes = BTreeSet::new();
    for seed in 0..768 {
        let mut o = audit::fixture(ObjectKind::Vase, seed);
        o.variant = 3 + (seed / 3 % 4) as u32;
        let w = [0.075, 0.115, 0.23][seed as usize % 3];
        let h = [0.145_f32.max(w * 0.92), w * 2.1, w * 2.8][seed as usize / 12 % 3];
        o.size = Vec3::new(w, h, w);
        let plan = Arrangement::sample(&o, CUT_STEMS).unwrap();
        let p = parameters(&plan.vessel);
        let pot = Section::sample(&plan.vessel, &p);
        let bore = pot
            .shell(plan.vessel.size.y, &p, &pot.ring(&p))
            .bore_radius();
        assert!(bore.is_finite() && bore > 0.);
        let a = build_object_at_version(&o, None, CUT_STEMS);
        let check = audit::check(&o, &a).unwrap();
        let daisy = plan.kind == cut::Kind::Daisies;
        assert_eq!(check.batches, if daisy { 4 } else { 3 });
        if plan.kind == cut::Kind::Grasses {
            let dye = |part| {
                a.parts
                    .keys()
                    .find_map(|(s, key)| {
                        if *s == part {
                            finish_slot(*s, key)
                        } else {
                            None
                        }
                    })
                    .unwrap()
            };
            grasses.insert((dye(Surface::Leaf), dye(Surface::LeafLight)));
        }
        assert_eq!(check.min_y_m, 0.);
        assert!((a.bounds().1.y - h).abs() < 1e-6);
        let mut found = 0;
        for ((surface, label), part) in &a.parts {
            assert_eq!(part_label(label), o.kind.class_name());
            if let Some(slot) = finish_slot(*surface, label) {
                assert!(registered_finish(*surface, slot), "{surface:?}/{slot}");
                if *surface == Surface::LeafLight {
                    finishes.insert(slot);
                } else if daisy
                    && *surface == Surface::Leaf
                    && part.positions.iter().all(|p| p[1] > plan.vessel.size.y)
                {
                    disc_finishes.insert(slot);
                }
            }
            if !matches!(surface, Surface::Leaf | Surface::LeafLight) {
                continue;
            }
            let top = plan.vessel.size.y;
            for &[x, y, z] in &part.positions {
                let r = x.hypot(z);
                assert!(r <= 0.481 * w && y <= h + 1e-6);
                if y <= top + 0.0001 {
                    assert!(*surface == Surface::Leaf && r < bore && y > 0.);
                    found += 1;
                }
            }
            // Every edge crossing the lip must have room too, including
            // edges entering a tilted cross-section from below.
            for t in part.indices.as_chunks::<3>().0 {
                let [a, b, c] = t.map(|n| Vec3::from_array(part.positions[n as usize]));
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    if (u.y > top) != (v.y > top) {
                        let r = u.lerp(v, (top - u.y) / (v.y - u.y)).xz().length();
                        assert!(r < bore, "{seed}, r={r}, bore={bore}");
                    }
                }
            }
            assert!(part.indices.len() < 3 * 1250);
        }
        assert!(found > 0);
        bouquets.insert((o.variant, found));
        forms.insert(format!("{:?}", pot.form));
        if seed < 32 {
            let replay = build_object_at_version(&o, None, CUT_STEMS);
            let mut other_finish = o.clone();
            other_finish.finish_seed = Some(seed ^ 19);
            let recolored = build_object_at_version(&other_finish, None, CUT_STEMS);
            assert_eq!(recolored.parts.len(), a.parts.len());
            for (k, g) in &a.parts {
                let other = &replay.parts[k];
                assert_eq!(other.positions, g.positions);
                assert_eq!(other.normals, g.normals);
                assert_eq!(other.uvs, g.uvs);
                assert_eq!(other.indices, g.indices);
                // Recolouring may change the vessel's surface key.
                // It must not reshape either the vessel or the cut stems.
                assert!(recolored.parts.values().any(|part| {
                    part.positions == g.positions
                        && part.normals == g.normals
                        && part.indices == g.indices
                }));
            }
            assert_eq!(
                build_object_at_version(&o, None, CUT_STEMS - 1).parts.len(),
                1
            );
        }
    }
    assert!(finishes.len() >= 7 && bouquets.len() >= 14 && forms.len() >= 5);
    assert_eq!(grasses.len(), 5);
    assert_eq!(disc_finishes.len(), 2);
}

#[test]
fn a_vase_can_stay_empty_and_exhibits_and_painting_subjects_stay_intact() {
    use ObjectKind::*;
    let mut venues = BTreeMap::new();
    for seed in 0..512 {
        let mut o = audit::fixture(Vase, seed);
        o.variant = (seed % 3) as u32;
        for support in [
            ExhibitPlinth,
            SideTable,
            Bookcase,
            Desk,
            CoffeeTable,
            Table,
            WallShelf,
            Cabinet,
            DrawerUnit,
        ] {
            let mut item = o.clone();
            dress(&mut item, support);
            if matches!(support, ExhibitPlinth | SideTable | Bookcase) {
                assert_eq!(item, o);
                continue;
            }
            *venues.entry(support as usize).or_insert(0) += usize::from(item.variant >= 3);
            let mut short = o.clone();
            short.size.y = 0.12;
            let v = short.variant;
            dress(&mut short, support);
            assert_eq!(short.variant, v);
        }
    }
    assert!(venues.values().all(|c| (100..465).contains(c)));
    assert!(venues[&(CoffeeTable as usize)] > venues[&(Desk as usize)] + 130);
}
