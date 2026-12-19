//! Orange, lime and pink grapefruit wheels. The membranes and pith replace
//! part of the cut face, so close views have no coplanar decals.
use super::*;

pub(super) fn slice(
    a: &mut Assembly,
    center: Vec2,
    floor: f32,
    radius: f32,
    thickness: f32,
    r: &mut impl Rng,
) {
    let flesh = match r.random_range(0..10) {
        0..=2 => "food#finish100",
        3..=4 => "food#finish101",
        _ => "food#finish102",
    };
    let segments: usize = r.random_range(7..=10);
    let phase = r.random_range(0.0..TAU);
    let step = TAU / segments as f32;
    let core = r.random_range(0.08..0.19);
    let inside = r.random_range(0.80..0.92);
    let mut outline = [Vec2::ZERO; 30];
    let outline = &mut outline[..3 * segments];
    for (i, arc) in outline.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let a = phase + step * (i as f32 + r.random_range(-0.065..0.065));
        arc[0] = Vec2::from_angle(a) * radius;
        arc[1] = Vec2::from_angle(a + step * r.random_range(0.045..0.09)) * radius;
        arc[2] = Vec2::from_angle(a + step * 0.53) * radius;
    }
    let h = thickness * 0.5;
    let tf = Transform::from_xyz(center.x, floor + h, center.y);
    let point =
        |v: Vec2, scale: f32, y: f32| tf.transform_point(Vec3::new(v.x * scale, y, v.y * scale));
    let edges = || {
        outline
            .iter()
            .copied()
            .zip(outline.iter().copied().cycle().skip(1))
            .enumerate()
    };
    // Share the existing food materials. One lookup per finish per slice.
    let pulp = a.part(Surface::Ceramic, flesh);
    pulp.slab_cap(outline, 1., Vec2::ZERO, -h, &tf, |v| v);
    for (i, (p, q)) in edges() {
        pulp.metric_quad(
            [
                point(p, 1., -h),
                point(p, 1., h),
                point(q, 1., h),
                point(q, 1., -h),
            ],
            Vec3::new(p.x, 0., p.y),
        );
        if i % 3 != 0 {
            pulp.metric_quad(
                [
                    point(p, core, h),
                    point(q, core, h),
                    point(q, inside, h),
                    point(p, inside, h),
                ],
                Vec3::Y,
            );
        }
    }
    let pith = a.part(Surface::Paper, "food#finish104");
    pith.slab_cap(outline, core, Vec2::ZERO, h, &tf, |v| v);
    for (i, (p, q)) in edges() {
        pith.metric_quad(
            [
                point(p, inside, h),
                point(q, inside, h),
                point(q, 1., h),
                point(p, 1., h),
            ],
            Vec3::Y,
        );
        if i % 3 == 0 {
            pith.metric_quad(
                [
                    point(p, core, h),
                    point(q, core, h),
                    point(q, inside, h),
                    point(p, inside, h),
                ],
                Vec3::Y,
            );
        }
    }
}

#[test]
fn coloured_segments_close_into_a_single_supported_portion() {
    use std::collections::{BTreeMap, BTreeSet};
    let mut colours = BTreeSet::new();
    for seed in 0..64 {
        let mut a = Assembly::default();
        let center = Vec2::new(-0.021, 0.034);
        slice(&mut a, center, 0.005, 0.03, 0.012, &mut stream(seed, 121));
        assert_eq!(a.parts.len(), 2);
        let mut edges = BTreeMap::new();
        let mut triangles = 0;
        for ((surface, key), g) in &a.parts {
            if *surface == Surface::Ceramic {
                colours.insert(key.clone());
            }
            for &[x, y, z] in &g.positions {
                assert!((Vec2::new(x, z) - center).length() <= 0.030001);
                assert!((0.004999..0.017001).contains(&y));
            }
            for triangle in g.indices.as_chunks::<3>().0 {
                let [p, q, r] = triangle.map(|i| g.positions[i as usize].map(f32::to_bits));
                for (from, to) in [(p, q), (q, r), (r, p)] {
                    assert_ne!(from, to);
                    *edges.entry((from, to)).or_insert(0) += 1;
                }
                triangles += 1;
            }
        }
        assert!(triangles <= 240);
        for (&(p, q), &occurrences) in &edges {
            assert_eq!(occurrences, 1);
            assert_eq!(edges.get(&(q, p)), Some(&1));
        }
    }
    assert_eq!(colours.len(), 3);
}
