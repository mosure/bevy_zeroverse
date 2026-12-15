use super::*;
use crate::scene::procedural_indoor::{
    layout::ObjectKind,
    objects::{audit, build_object_at_version},
};
use std::collections::BTreeSet;

#[cfg(not(target_arch = "wasm32"))]
mod optical;

fn specimen(v: u32, seed: u64) -> IndoorObject {
    let mut o = audit::fixture(ObjectKind::Plant, seed);
    o.variant = v;
    o.size = sample_size(v, seed.is_multiple_of(2), &mut stream(seed, 88503));
    o
}

fn foliage(s: Surface) -> bool {
    matches!(
        s,
        Surface::Leaf | Surface::LeafLight | Surface::LeafVariegated
    )
}

#[test]
fn sword_blades_start_inside_the_mouth_and_open_above_the_rim() {
    let mut crowns = BTreeSet::new();
    let mut counts = BTreeSet::new();
    let mut finishes = BTreeSet::new();
    for seed in 0..128 {
        let o = specimen(2, seed);
        let growth = Growth::sample(seed);
        let pot = PotProfile::sample(seed);
        let (r, h) = pot.dimensions(&o, &growth);
        let fill = pots::Fill::new(r, h, &pot);
        let habit = Sword::sample(seed, &growth);
        let mesh = build_object_at_version(&o, None, CANOPY_VERSION);
        audit::check(&o, &mesh).unwrap();
        let mut roots = BTreeSet::new();
        let mut reaches = BTreeSet::new();
        let mut total = 0;
        let mut high = 0_f32;
        for ((s, _), g) in &mesh.parts {
            if !foliage(*s) {
                continue;
            }
            finishes.insert(*s);
            let (blades, remainder) = g.positions.as_chunks::<23>();
            assert!(remainder.is_empty());
            for (blade, uv) in blades.iter().zip(g.uvs.as_chunks::<23>().0) {
                let root = Vec3::from_array(blade[0]);
                assert!((root.y - fill.level).abs() < 1e-6);
                for p in &blade[..4] {
                    assert!(Vec3::from_array(*p).xz().length() < fill.roots);
                }
                assert!(blade[1..].iter().all(|p| p[1] >= h - 1e-6));
                let tip = Vec3::from_array(blade[22]);
                high = high.max(tip.y);
                roots.insert((root.xz().length() / r * 100.).round() as i32);
                reaches.insert(((tip - root).xz().length() / o.size.x * 100.).round() as i32);
                assert_eq!(uv[0], [0.5, 0.]);
                assert_eq!(uv[22], [0.5, 1.]);
                for row in uv[1..22].as_chunks::<3>().0 {
                    assert!(row[0][0] < 0.5 && row[1][0] == 0.5 && row[2][0] > 0.5);
                }
                total += 1;
            }
        }
        assert!(high > o.size.y * 0.80);
        assert_eq!(habit.blades, total);
        assert!(
            roots.len() >= 3 && reaches.len() >= 3,
            "{seed} {roots:?} {reaches:?}"
        );
        crowns.insert(habit.crowns);
        counts.insert(total);
    }
    assert_eq!(crowns, BTreeSet::from([1, 2, 3]));
    assert!(counts.len() >= 9 && finishes.len() == 2);
}

#[test]
fn bamboo_sprays_vary_and_attach_to_the_emitted_twigs() {
    use crate::scene::procedural_indoor::envelope::ray_triangle;
    let mut stalks = BTreeSet::new();
    let mut counts = BTreeSet::new();
    let mut heights = BTreeSet::new();
    for seed in 0..64 {
        let o = specimen(10, seed);
        let growth = Growth::sample(seed);
        let habit = Bamboo::sample(seed, &growth);
        let mesh = build_object_at_version(&o, None, CANOPY_VERSION);
        let stats = audit::check(&o, &mesh).unwrap();
        assert!(stats.triangles < 14_000);
        let (_, rim) = pot_dimensions(&o, &growth);
        let bark = mesh
            .parts
            .iter()
            .find(|((s, _), _)| *s == Surface::Bark)
            .unwrap()
            .1;
        let mut leaves = 0;
        let mut low = o.size.y;
        for ((s, _), g) in &mesh.parts {
            if !foliage(*s) {
                continue;
            }
            assert_eq!(g.positions.len() % 14, 0);
            assert!(g.positions.iter().all(|p| p[1] > rim));
            for row in g.positions.as_chunks::<14>().0 {
                let root = Vec3::from_array(row[0]);
                low = low.min(root.y);
                // The shoot terminates at a cap centre or the blade emerges
                // from inside a twig. Check the actual bark triangles.
                if leaves % 13 == 0
                    && !bark
                        .positions
                        .iter()
                        .any(|&p| Vec3::from_array(p).distance_squared(root) < 1e-13)
                {
                    let mut above = false;
                    let mut below = false;
                    for tri in bark.indices.as_chunks::<3>().0 {
                        let points = tri.map(|i| Vec3::from_array(bark.positions[i as usize]));
                        if points.iter().all(|v| v.x < root.x)
                            || points.iter().all(|v| v.x > root.x)
                        {
                            continue;
                        }
                        let near =
                            |d| ray_triangle(root, d, points).is_some_and(|t| t < o.size.x * 0.025);
                        above |= near(Vec3::Y);
                        below |= near(Vec3::NEG_Y);
                        if above && below {
                            break;
                        }
                    }
                    assert!(above && below, "{seed} leaf {leaves} at {root:?}");
                }
                leaves += 1;
            }
        }
        stalks.insert(habit.culms);
        counts.insert(leaves);
        heights.insert(((low - rim) / (o.size.y - rim) * 100.).round() as i32);
    }
    assert!(stalks.len() >= 5 && counts.len() >= 35 && heights.len() >= 15);
}

#[test]
fn foliage_revisions_keep_archived_plants_and_finish_independent_skeletons() {
    for variant in [2, 6, 10, 13, 16] {
        for seed in 0..8 {
            let mut o = specimen(variant, seed);
            let old = build_object_at_version(&o, None, CANOPY_VERSION - 1);
            let current = build_object_at_version(&o, None, CANOPY_VERSION);
            let mut changed = false;
            for (key, g) in &old.parts {
                if foliage(key.0) || key.0 == Surface::Bark {
                    changed |= current
                        .parts
                        .get(key)
                        .is_none_or(|new| new.positions != g.positions);
                } else {
                    let new = &current.parts[key];
                    assert_eq!(g.positions, new.positions);
                    assert_eq!(g.normals, new.normals);
                    assert_eq!(g.indices, new.indices);
                    assert_eq!(g.uvs, new.uvs);
                }
            }
            assert!(changed);
            o.finish_seed = Some(o.seed ^ 0x89ff);
            let recolored = build_object_at_version(&o, None, CANOPY_VERSION);
            let points = |a: &Assembly| {
                let mut p = a
                    .parts
                    .values()
                    .flat_map(|g| g.positions.iter().map(|v| v.map(f32::to_bits)))
                    .collect::<Vec<_>>();
                p.sort_unstable();
                p
            };
            assert_eq!(points(&current), points(&recolored));
        }
    }
}
