use super::*;
use crate::scene::procedural_indoor::{
    objects::build_object_at_version,
    plants::pots::{self as stock, Vessel, FORMED},
};

/// Count exact edges in physical space. UV seams and hard edges duplicate
/// vertices, but a solid must still have one triangle on each side of an edge.
fn closed(a: &Assembly, seed: u64) {
    let key = |v: [f32; 3]| v.map(|x| if x == 0. { 0 } else { x.to_bits() });
    let mut edges = std::collections::HashMap::new();
    for g in a.parts.values() {
        for tri in g.indices.as_chunks::<3>().0 {
            let [i, j, k] = tri.map(|i| key(g.positions[i as usize]));
            for (p, q) in [(i, j), (j, k), (k, i)] {
                assert_ne!(p, q, "collapsed side {seed}");
                let count = edges.entry((p.min(q), p.max(q))).or_insert([0; 2]);
                count[usize::from(p < q)] += 1;
            }
        }
    }
    assert!(
        edges.values().all(|&n| n == [1, 1]),
        "open or doubled seam {seed}"
    );
}

#[test]
fn filled_shells_seal_the_mouth_and_leave_no_hidden_contact_disks() {
    let mut old = 0;
    let mut new = 0;
    let mut forms = BTreeSet::new();
    let mut sections = BTreeSet::new();
    let mut trays = 0;
    let mut independent = [0; 2];
    for seed in 0..384 {
        let mut o = audit::fixture(ObjectKind::Plant, seed);
        o.variant = seed as u32 % SPECIES;
        o.size = sample_size(o.variant, seed % 2 == 0, &mut stream(seed, 6418));
        let p = PotProfile::sample(seed);
        let g = Growth::sample(seed);
        let (r, h) = p.dimensions(&o, &g);
        let mut before = Assembly::default();
        let prior = stock::legacy(
            &mut before,
            Surface::Ceramic,
            r,
            h,
            g.pot_taper,
            &p,
            "other_prop",
        );
        let shape = Vessel::fit(seed, &p, g.pot_taper, r, h);
        let mut a = Assembly::default();
        let fill = shape.build(&mut a, Surface::Ceramic, &p, "other_prop");
        let l = audit::check(&o, &a).unwrap_or_else(|e| panic!("{seed}: {e}"));
        assert!(l.min_y_m.abs() < 1e-6 && l.max_envelope_overrun_m < 1e-5);
        old += audit::check(&o, &before).unwrap().triangles;
        new += l.triangles;
        assert_eq!(a.parts.len(), 2);
        assert_eq!(
            (fill.level, fill.roots, fill.radius),
            (prior.level, prior.roots, prior.radius)
        );
        closed(&a, seed);
        forms.insert(format!("{:?}/{:?}", shape.body, shape.rim));
        sections.insert(if p.sides < 16 {
            0
        } else if shape.relief == 0. {
            1
        } else {
            2
        });
        let body = &a.parts[&(Surface::Ceramic, "other_prop".into())];
        let soil = &a.parts[&(Surface::Soil, "other_prop".into())];
        assert_eq!(soil.indices.len(), 3 * p.sides as usize);
        assert!(soil.positions.iter().all(|p| p[1] == fill.level));
        assert!(soil.normals.iter().all(|n| n[1] > 0.999));
        let ray = Vec3::new(0.064 * r, h * 1.1, -0.017 * r);
        let hits = |batch: &Assembly| {
            crossings(
                &batch.parts[&(Surface::Ceramic, "other_prop".into())],
                ray,
                Vec3::NEG_Y,
            )
        };
        if let Some(t) = &shape.tray {
            trays += 1;
            if t.independent_round {
                independent[usize::from(p.sides < 16)] += 1;
            }
            assert!(t.inner_radius_m > shape.foot_radius_m && t.height_m > t.seat_m);
            let prior_contacts = hits(&before);
            assert_eq!(
                prior_contacts
                    .iter()
                    .filter(|&&x| (ray.y - x - t.seat_m).abs() < 1e-6)
                    .count(),
                2
            );
        }
        let base = hits(&a);
        assert_eq!(base.len(), 1, "unexpected pad {seed}");
        assert!((base[0] - ray.y).abs() < 1e-6);
        // At a section through solid fill the only radial boundary is
        // the external wall. Just above the soil there must be two.
        for i in 0..5 {
            let dir = radial((i as f32 + 0.213) * TAU / 5.);
            for (offset, expected) in [(-0.006, 1), (0.006, 2)] {
                let at = Vec3::Y * (fill.level + offset * h);
                let wall = crossings(body, at, dir);
                assert_eq!(wall.len(), expected, "{seed} {i} {offset} {wall:?}");
                if expected == 2 {
                    assert!(wall[0] > fill.radius * (PI / fill.sides as f32).cos() - 1e-6);
                }
            }
        }
    }
    eprintln!("384 filled pots, {trays} trays, {old} -> {new} triangles");
    assert_eq!(forms.len(), 12);
    assert_eq!(sections.len(), 3);
    assert!(independent.iter().all(|&n| n >= 12), "{independent:?}");
    assert!(independent.iter().sum::<usize>() < trays / 2);
    assert!(trays > 160 && new * 10 < old * 9);
}

#[test]
fn pot_changes_preserve_foliage_roots_and_all_grains() {
    for seed in 0..85 {
        let mut o = audit::fixture(ObjectKind::Plant, seed);
        o.variant = seed as u32 % SPECIES;
        let before = build_object_at_version(&o, None, FORMED - 1);
        let after = build_object_at_version(&o, None, FORMED);
        assert!(before.parts.keys().eq(after.parts.keys()));
        for (key, g) in &before.parts {
            let m = &after.parts[key];
            match key.0 {
                Surface::Terracotta
                | Surface::Ceramic
                | Surface::Concrete
                | Surface::Plastic
                | Surface::Metal => continue,
                Surface::Soil => {
                    // In fine loam the bed and the grains share one batch.
                    // Trim just the original three bed bands or new top disk.
                    let p = PotProfile::sample(o.seed);
                    let bed = soil::Medium::sample(&o).label(soil::Layer::Bed);
                    let has_bed = key.1 == bed || bed == "other_prop";
                    let k = if p.sides < 16 {
                        2 * p.sides
                    } else {
                        p.sides + 1
                    } as usize;
                    let (a, b) = if has_bed { (6 * k, 2 * k) } else { (0, 0) };
                    assert_eq!(g.positions[a..], m.positions[b..]);
                    assert_eq!(g.normals[a..], m.normals[b..]);
                    assert_eq!(g.uvs[a..], m.uvs[b..]);
                    let (i, j) = if has_bed {
                        (12 * p.sides as usize, 3 * p.sides as usize)
                    } else {
                        (0, 0)
                    };
                    assert!(g.indices[i..]
                        .iter()
                        .map(|x| *x - a as u32)
                        .eq(m.indices[j..].iter().map(|x| *x - b as u32)));
                }
                _ => {
                    assert_eq!(g.positions, m.positions);
                    assert_eq!(g.normals, m.normals);
                    assert_eq!(g.uvs, m.uvs);
                    assert_eq!(g.indices, m.indices);
                }
            }
        }
    }
}

/// Compare first surfaces with both diameter and height divided out. Even
/// equally sized pots must remain distinguishable without foliage or colour.
#[test]
fn vessel_shape_varies_after_removing_scale_and_finish() {
    let shapes = |version| {
        let mut rows = Vec::new();
        for seed in 0..128 {
            let mut o = audit::fixture(ObjectKind::Plant, seed);
            o.variant = 0;
            o.size = Vec3::new(0.9, 1.7, 0.9);
            o.finish_seed = Some(17);
            let mut a = build_object_at_version(&o, None, version);
            a.parts.retain(|(s, _), _| {
                matches!(
                    s,
                    Surface::Terracotta
                        | Surface::Ceramic
                        | Surface::Concrete
                        | Surface::Plastic
                        | Surface::Metal
                )
            });
            assert_eq!(a.parts.len(), 1);
            let (lo, hi) = a.bounds();
            assert!(lo.y.abs() < 1e-6);
            let radius = a
                .parts
                .values()
                .flat_map(|g| &g.positions)
                .map(|p| p[0].hypot(p[2]))
                .fold(0f32, f32::max);
            o.size = Vec3::new(2. * radius, hi.y, 2. * radius);
            rows.push(audit::descriptor(&o, &a));
        }
        let mut nearest = vec![1f32; rows.len()];
        for (i, row) in rows.iter().enumerate() {
            for (j, other) in rows[..i].iter().enumerate() {
                let d = audit::distance(row, other);
                nearest[i] = nearest[i].min(d);
                nearest[j] = nearest[j].min(d);
            }
        }
        nearest.sort_by(f32::total_cmp);
        (
            nearest[nearest.len() / 2],
            audit::representatives(&rows, 0.075).len(),
        )
    };
    let (old_distance, old_count) = shapes(FORMED - 1);
    let (distance, count) = shapes(FORMED);
    eprintln!("Normalized vessels: nearest {old_distance} -> {distance}, representatives {old_count} -> {count}");
    assert!(distance > old_distance * 1.08 && count >= old_count + 8);
}
