use super::*;
use crate::scene::procedural_indoor::{
    layout::ObjectKind,
    objects::{audit, build_object_at_version},
};
use std::collections::BTreeSet;

#[test]
fn the_blade_keeps_one_rib_and_a_positive_base_to_tip_gradient() {
    let mut windows = BTreeSet::new();
    let mut reversed = 0;
    let w = Atlas::for_plant(97, VERSION).0.unwrap();
    for i in 0..512 {
        let mut uv = [[0.5, 0.], [0., 0.5], [0.5, 0.5], [1., 0.5], [0.5, 1.]];
        w.remap(&mut uv, i);
        assert!(uv.iter().flatten().all(|c| (0.0..=1.).contains(c)));
        assert_eq!([uv[0][0], uv[2][0], uv[4][0]], [0.5; 3]);
        assert!((uv[1][0] + uv[3][0] - 1.).abs() < 1e-6);
        assert!((uv[1][0] - uv[3][0]).abs() > 0.58);
        assert!(uv[4][1] - uv[0][1] > 0.51);
        assert!((0.5 * (uv[4][1] + uv[0][1]) - uv[2][1]).abs() < 1e-6);
        assert_eq!(uv[1][1], uv[2][1]);
        assert_eq!(uv[3][1], uv[2][1]);
        reversed += usize::from(uv[1][0] > uv[3][0]);
        windows.insert([uv[0][1], uv[4][1], uv[1][0]].map(|c| (c * 64.) as i32));
    }
    assert!(windows.len() > 475 && (190..330).contains(&reversed));
}

#[test]
fn variation_changes_only_leaf_coordinates_and_preserves_shared_fan_edges() {
    for variant in 0..SPECIES {
        let mut changed = 0;
        for seed in 0..8 {
            let mut o = audit::fixture(ObjectKind::Plant, seed);
            o.variant = variant;
            let old = build_object_at_version(&o, None, VERSION - 1);
            let a = build_object_at_version(&o, None, VERSION);
            let b = build_object_at_version(&o, None, VERSION);
            assert!(old.parts.keys().eq(a.parts.keys()));
            let mut distinct = BTreeSet::new();
            for (key, g) in a.parts {
                let prev = &old.parts[&key];
                assert_eq!(prev.positions, g.positions);
                assert_eq!(prev.normals, g.normals);
                assert_eq!(prev.indices, g.indices);
                assert_eq!(g.uvs, b.parts[&key].uvs);
                if prev.uvs == g.uvs {
                    continue;
                }
                assert!(matches!(
                    key.0,
                    Surface::Leaf | Surface::LeafLight | Surface::LeafVariegated
                ));
                changed += 1;
                let n = match variant {
                    1 | 10 | 15 => 14,
                    4 => 20,
                    14 => 29,
                    _ => 23,
                };
                assert_eq!(g.uvs.len() % n, 0);
                let mut prior: Option<usize> = None;
                for (i, blade) in g.uvs.chunks_exact(n).enumerate() {
                    for (&[u, v], &[x, y]) in blade.iter().zip(&prev.uvs[n * i..]) {
                        assert!(u.is_finite() && v.is_finite());
                        assert!((0.0..=1.).contains(&v) || !(0.0..=1.).contains(&y));
                        if x == 0.5 {
                            assert_eq!(u, 0.5);
                        }
                    }
                    assert!(blade[0][1] < blade[n - 1][1]);
                    let start = i * n;
                    if variant == 15 {
                        if let Some(j) = prior.filter(|&j| g.positions[j] == g.positions[start]) {
                            for (right, left) in [(0, 0), (3, 1), (6, 4)] {
                                assert_eq!(g.positions[j + right], g.positions[start + left]);
                                assert_eq!(g.uvs[j + right], g.uvs[start + left]);
                            }
                        }
                        prior = Some(start);
                    }
                    let key = [blade[0][1], blade[n - 1][1], blade[1][0]].map(f32::to_bits);
                    assert!(
                        distinct.insert(key),
                        "duplicate window in {}",
                        species_name(variant)
                    );
                }
            }
        }
        assert_eq!(
            changed > 0,
            !matches!(variant, 3 | 7..=9),
            "{}",
            species_name(variant)
        );
    }
}

#[test]
fn mature_and_light_leaflets_share_stock_without_repeating_a_stamp() {
    let mut first = BTreeSet::new();
    for seed in 0..64 {
        let atlas = Atlas::for_plant(seed, VERSION);
        let mut crops = BTreeSet::new();
        for (surface, count) in [(Surface::Leaf, 420), (Surface::LeafLight, 112)] {
            let w = atlas.batch(surface).0.unwrap();
            for i in 0..count {
                let mut blade = [[0.5, 0.], [0.06, 0.5], [0.94, 0.5], [0.5, 1.]];
                w.remap(&mut blade, i);
                let region = [blade[0][1], blade[3][1], blade[2][0] - blade[1][0]];
                if i == 0 {
                    assert!(first.insert(region.map(f32::to_bits)));
                }
                // Even when the leaf occupies only a few dozen pixels,
                // one of the base, tip or signed width should still vary.
                crops.insert(region.map(|v| (v * 32.).round() as i32));
            }
        }
        assert!(
            crops.len() > 520,
            "seed {seed} kept {} distinct windows",
            crops.len()
        );
    }
}
