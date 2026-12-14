use super::*;
use crate::scene::procedural_indoor::humans::HumanOutfit;
use std::collections::HashSet;

/// Follow the two boundaries in the *posed* dressed mesh. Neither UVs nor
/// the tailor's rest-space distance field enters this measurement.
fn widths(b: &HumanAssembly, neck: bool) -> Vec<f32> {
    let keys = |s| {
        b.parts[&s]
            .positions
            .iter()
            .map(|p| p.map(f32::to_bits))
            .collect::<HashSet<_>>()
    };
    let skin = keys(HumanSurface::Skin);
    let fabric = keys(HumanSurface::Top);
    let trim = &b.parts[&HumanSurface::Shirt];
    let mut inner = Vec::new();
    let mut outer = Vec::new();
    for t in trim.indices.as_chunks::<3>().0 {
        let [a, b, c] = t.map(|i| trim.positions[i as usize]);
        for (p, q) in [(a, b), (b, c), (c, a)] {
            if skin.contains(&p.map(f32::to_bits)) && skin.contains(&q.map(f32::to_bits)) {
                inner.push((Vec3::from(p), Vec3::from(q)));
            }
            if fabric.contains(&p.map(f32::to_bits)) {
                outer.push(Vec3::from(p));
            }
        }
    }
    assert!(
        inner.len() > 16 && outer.len() > 24,
        "sewn edges: {},{}",
        inner.len(),
        outer.len()
    );
    outer
        .iter()
        .filter(|p| (p.distance(b.local_joints[3]) < 0.198) == neck)
        .map(|&p| {
            inner
                .iter()
                .map(|&(a, b)| {
                    let side = b - a;
                    p.distance(
                        a + side
                            * ((p - a).dot(side) / side.length_squared().max(1e-15)).clamp(0., 1.),
                    )
                })
                .fold(f32::INFINITY, f32::min)
        })
        .collect()
}

#[test]
fn fitted_tee_binding_stays_narrow_across_the_shoulders() {
    let mut cohorts: [[Vec<f32>; 2]; 2] = Default::default();
    for seed in [0, 1, 4, 7, 11, 33, 57, 82] {
        let mut h = actor(seed);
        h.outfit = HumanOutfit::Tee;
        let a = h.appearance.as_mut().unwrap();
        a.garment.fit_top(h.seed, h.outfit);
        a.garment.neck_binding_width_m = None;
        a.garment.binding_width_m = Some(0.013);
        a.garment.upper_panels = None;
        let old = build_gesturing(&h);
        h.appearance.as_mut().unwrap().garment.neck_binding_width_m = Some(0.013);
        let new = build_gesturing(&h);
        assert_eq!(old.local_joints, new.local_joints);
        assert_eq!(
            old.parts[&HumanSurface::Skin].positions,
            new.parts[&HumanSurface::Skin].positions
        );
        for (arm, b) in [&old, &new].into_iter().enumerate() {
            for (n, cohort) in cohorts.iter_mut().enumerate() {
                let mut w = widths(b, n == 0);
                w.sort_by(f32::total_cmp);
                let size = h.stature / 1.75;
                eprintln!(
                    "TRIM {n} {seed} {arm} {:.5} {:.5} {:.5} {:.5}",
                    w[0] / size,
                    w[w.len() / 2] / size,
                    w[95 * w.len() / 100] / size,
                    w[w.len() - 1] / size
                );
                cohort[arm].extend(w.into_iter().map(|w| w / size));
            }
        }
    }
    for (n, cohort) in cohorts.into_iter().enumerate() {
        let widest = cohort.map(|mut w| {
            w.sort_by(f32::total_cmp);
            w[99 * w.len() / 100]
        });
        eprintln!("RIBBING_P99 {n} {widest:?}");
        assert!(widest[1] < 0.022 && widest[1] < widest[0] * 0.80);
    }
}

#[test]
fn flat_stitching_keeps_the_fitted_cut_and_both_endpoint_bindings() {
    let mut triangles = [0; 2];
    for seed in [0, 12, 22, 72, 86, 138, 203, 601] {
        let mut h = actor(seed);
        let width = h
            .appearance
            .as_ref()
            .unwrap()
            .garment
            .stitch_width_m
            .unwrap();
        assert!((0.001..0.0045).contains(&width));
        let new = build_gesturing(&h);
        h.appearance.as_mut().unwrap().garment.stitch_width_m = None;
        let old = build_gesturing(&h);
        assert_eq!(old.local_joints, new.local_joints);
        for (&surface, g) in &old.parts {
            if surface != HumanSurface::Seam {
                let m = &new.parts[&surface];
                assert!(
                    m.positions == g.positions
                        && m.uvs == g.uvs
                        && m.indices == g.indices
                        && m.normals == g.normals,
                    "{surface:?} changed on {seed}"
                );
            }
        }
        for (arm, b) in [&old, &new].into_iter().enumerate() {
            let g = &b.parts[&HumanSurface::Seam];
            let bones = &b.activity_skin.as_ref().unwrap().parts[&HumanSurface::Seam];
            assert_eq!(g.positions.len(), bones.len());
            assert!(g.positions.iter().all(|p| Vec3::from_array(*p).is_finite()));
            assert!(g
                .normals
                .iter()
                .all(|p| Vec3::from_array(*p).is_normalized()));
            triangles[arm] += g.indices.len() / 3;
        }
    }
    println!("stitched detail triangles across 8 dressed adults {triangles:?}");
    assert!(triangles[1] * 5 < triangles[0]);
}

/// Direction changes measured either side of each neckline vertex. Compare
/// at a physical distance along the edge to avoid counting tiny slivers
/// introduced when an opening nearly passes through an Anny vertex.
fn neckline_turns(body: &HumanAssembly) -> Vec<f32> {
    use std::collections::BTreeMap;
    let skin = body.parts[&HumanSurface::Skin]
        .positions
        .iter()
        .map(|p| p.map(f32::to_bits))
        .collect::<HashSet<_>>();
    let mut neighbors = BTreeMap::<[u32; 3], Vec<[u32; 3]>>::new();
    for s in [HumanSurface::Top, HumanSurface::Shirt] {
        let Some(cloth) = body.parts.get(&s) else {
            continue;
        };
        for tri in cloth.indices.as_chunks::<3>().0 {
            let [a, b, c] = tri.map(|i| cloth.positions[i as usize].map(f32::to_bits));
            for (a, b) in [(a, b), (b, c), (c, a)] {
                if a != b && skin.contains(&a) && skin.contains(&b) {
                    neighbors.entry(a).or_default().push(b);
                    neighbors.entry(b).or_default().push(a);
                }
            }
        }
    }
    let pos = |key: [u32; 3]| Vec3::from_array(key.map(f32::from_bits));
    let direction = |key, other| {
        let mut from = key;
        let mut to = other;
        let mut length = 0.010;
        for _ in 0..10 {
            let d = pos(from).distance(pos(to));
            if d >= length {
                return (pos(from).lerp(pos(to), length / d) - pos(key)).try_normalize();
            }
            length -= d;
            let &[a, b] = neighbors.get(&to)?.as_slice() else {
                return None;
            };
            (from, to) = (to, if from == a { b } else { a });
        }
        None
    };
    neighbors
        .iter()
        .filter_map(|(&key, n)| {
            if pos(key).distance(body.local_joints[3]) > 0.20 {
                return None;
            }
            let &[a, b] = n.as_slice() else {
                return None;
            };
            let (s, t) = (direction(key, a)?, direction(key, b)?);
            Some((-s.dot(t)).clamp(-1., 1.).acos().to_degrees())
        })
        .collect()
}

#[test]
fn a_loose_top_turns_back_smoothly_at_the_neck() {
    let mut turns = [vec![], vec![]];
    let mut samples = 0;
    for seed in 0..16 {
        let mut h = actor(seed);
        let after = build(&h);
        h.appearance.as_mut().unwrap().garment.facing_depth_m = None;
        let before = build(&h);
        assert_eq!(before.local_joints, after.local_joints);
        let pair = [&before, &after].map(neckline_turns);
        if pair.iter().any(|points| points.len() < 8) {
            eprintln!(
                "short neckline chain {seed} {:?} {:?}",
                h.outfit,
                pair.each_ref().map(Vec::len)
            );
            continue;
        }
        samples += 1;
        for (j, mut a) in pair.into_iter().enumerate() {
            a.sort_by(f32::total_cmp);
            eprintln!(
                "FACING {seed} {:?} {j} {} {:.1} {:.1} {:.1}",
                h.outfit,
                a.len(),
                a[a.len() / 2],
                a[a.len() * 95 / 100],
                a[a.len() - 1]
            );
            turns[j].extend(a);
        }
    }
    assert!(samples >= 14);
    let p95 = turns.map(|mut v| {
        v.sort_by(f32::total_cmp);
        v[v.len() * 95 / 100]
    });
    eprintln!("FACING_P95 {p95:?}");
    assert!(p95[1] < 44. && p95[1] < 0.70 * p95[0]);
}
