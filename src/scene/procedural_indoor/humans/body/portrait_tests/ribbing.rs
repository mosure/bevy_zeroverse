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
    for (triangle, t) in trim.indices.as_chunks::<3>().0.iter().enumerate() {
        // Turn-down tips overlap the shirt and turn back to its colour on
        // their lower edge. They are intentionally long and meet their own
        // bevel, not the strip sewn into the neckline.
        if b.collar_wings
            .iter()
            .any(|(part, span)| *part == HumanSurface::Shirt && span.contains(&(triangle * 3)))
        {
            continue;
        }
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

#[test]
fn turned_sleeves_share_skin_bindings_through_gestures_and_strides() {
    use crate::scene::procedural_indoor::humans::activity::{fast, Clip, SupportedActivity};
    use HumanSurface::{Skin, Top};

    for pose in [HumanPoseKind::SeatedTalking, HumanPoseKind::StandingWalking] {
        let mut tested = 0;
        let mut travel = 0.0_f32;
        for seed in 0..128 {
            let h = sample_person(
                seed,
                0,
                Vec3::ZERO,
                0.,
                pose,
                pose.seated().then_some(1),
                false,
            );
            let mut plain = h.clone();
            let s = plain
                .appearance
                .as_mut()
                .unwrap()
                .garment
                .sleeves
                .as_mut()
                .unwrap();
            if s.turnup_m == 0. {
                continue;
            }
            let width = s.turnup_m;
            s.turnup_m = 0.;
            let plain = build_impl(&plain, reference(), false, Some(ActivityRig::Body)).0;
            let dressed = build_impl(&h, reference(), false, Some(ActivityRig::Body)).0;
            assert_eq!(plain.local_joints, dressed.local_joints);
            assert_eq!(plain.parts[&Skin].positions, dressed.parts[&Skin].positions);
            let g = &dressed.parts[&Top];
            let extra = (g.indices.len() - plain.parts[&Top].indices.len()) / 3;
            assert!((40..1300).contains(&extra), "seed {seed} {extra}");
            assert!(g
                .normals
                .iter()
                .all(|&v| Vec3::from_array(v).is_normalized()));
            let clip = if pose.seated() {
                Clip::new(&SupportedActivity::sample(&h, 1.).unwrap(), &h, &dressed)
            } else {
                fast::walking_fixture(&h, &dressed)
            };
            let (shared, distance) = legwear::shared_ring(&dressed, Top, Skin, &clip);
            assert_eq!(shared, legwear::shared_ring(&plain, Top, Skin, &clip).0);
            assert!(shared > 32, "lost sleeve seams on {seed}");
            travel = travel.max(distance);
            println!("Cuffs {seed} {:?} {pose:?}, {width:.3} m, {extra} added cloth faces, {shared} shared positions, {distance:.3} m",h.outfit);
            tested += 1;
            if tested == 6 {
                break;
            }
        }
        assert_eq!(tested, 6);
        assert!(travel > 0.020, "{pose:?} {travel}");
    }
}

/// Measure the span of the finished sleeve seam along the posed upper
/// arm, with no access to the tailor's signed distance field.
#[test]
fn short_sleeve_ends_square_to_the_worn_upper_arm() {
    let mut spans = [Vec::new(), Vec::new()];
    let mut edges = 0;
    for seed in 0..16 {
        let mut h = actor(seed);
        h.outfit = HumanOutfit::Tee;
        let a = h.appearance.as_mut().unwrap();
        a.garment.fit_top(h.seed, h.outfit);
        a.garment.binding_width_m = None;
        a.garment.upper_panels = None;
        a.sleeve_coverage = 0.16;
        let mut old = h.clone();
        old.appearance.as_mut().unwrap().garment.sleeves = None;
        for (arm, person) in [&old, &h].into_iter().enumerate() {
            let mesh = build_gesturing(person);
            let skin: HashSet<_> = mesh.parts[&HumanSurface::Skin]
                .positions
                .iter()
                .map(|p| p.map(f32::to_bits))
                .collect();
            let shirt = &mesh.parts[&HumanSurface::Top].positions;
            for shoulder in [5, 9] {
                let root = mesh.local_joints[shoulder];
                let limb = mesh.local_joints[shoulder + 1] - root;
                let center = root + limb * 0.54;
                let axis = limb.normalize();
                let points: Vec<_> = shirt
                    .iter()
                    .filter_map(|&p| {
                        let v = Vec3::from(p);
                        (v.distance(center) < 0.125 && skin.contains(&p.map(f32::to_bits)))
                            .then(|| (v - root).dot(axis))
                    })
                    .collect();
                assert!(
                    points.len() >= 12,
                    "seed {seed}, arm {arm}/{shoulder}, samples {}",
                    points.len()
                );
                let min = points.iter().copied().fold(f32::INFINITY, f32::min);
                let max = points.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                spans[arm].push(1000. * (max - min));
                edges += points.len();
            }
        }
    }
    let stats = spans.map(|mut s| {
        s.sort_by(f32::total_cmp);
        [s[0], s[s.len() / 2], s[s.len() - 1]]
    });
    println!("Short sleeves, {edges} edge samples, span along worn upper arm before and after (mm), min median max {stats:?}");
    // Keep the slight rake of a worn edge. The old forearm-based
    // cut sliced some hems diagonally for more than 10 cm.
    assert!((0.7..7.).contains(&stats[1][1]) && stats[1][2] < 17.);
    assert!(stats[1][1] < stats[0][1] * 0.15);
}

#[test]
fn shirt_facings_and_collar_stands_do_not_flare_over_the_shoulders() {
    use crate::scene::procedural_indoor::humans::garments::ShirtCollar;
    for (i, outfit) in [HumanOutfit::Polo, HumanOutfit::Shirt]
        .into_iter()
        .enumerate()
    {
        let mut spans: [Vec<f32>; 2] = Default::default();
        for seed in 0..12 {
            let mut h = actor(seed);
            h.outfit = outfit;
            let a = h.appearance.as_mut().unwrap();
            a.garment.fit_top(seed, outfit);
            a.garment.upper_panels = None;
            a.garment.binding_width_m = Some(0.016);
            a.garment.sleeves.as_mut().unwrap().turnup_m = 0.;
            if i == 1 {
                a.garment.collar = Some(ShirtCollar::Band { height_m: 0.026 });
            } else if matches!(a.garment.collar, Some(ShirtCollar::Band { .. })) {
                continue;
            }
            let mut old = h.clone();
            old.appearance.as_mut().unwrap().garment.sleeves = None;
            for (s, person) in [&old, &h].into_iter().enumerate() {
                let b = build_gesturing(person);
                spans[s].extend(widths(&b, true).into_iter().map(|w| w * 1.75 / h.stature));
            }
        }
        let ranges = spans.map(|mut x| {
            assert!(x.len() > 120);
            x.sort_by(f32::total_cmp);
            [
                x[x.len() / 2],
                x[95 * x.len() / 100],
                x[99 * x.len() / 100],
                x[x.len() - 1],
            ]
        });
        println!("Fitted {outfit:?} neck trim p50 p95 p99 max in rest metres {ranges:?}");
        assert!(ranges[1][2] < ranges[0][2] * 0.85 && ranges[1][2] < [0.028, 0.038][i]);
    }
}
