use super::*;

/// Rasterize only foliage. An upright leader with one or two needle tufts
/// can have perfect object bounds and almost no visible green in elevation.
fn silhouette(tree: &Canopy, dir: Vec2) -> ([usize; 2], usize) {
    const W: usize = 64;
    const H: usize = 96;
    let mut a = Assembly::default();
    tree.build(&mut a);
    let mut cells = [[false; W]; H];
    let mut count = 0;
    for ((surface, _), g) in &a.parts {
        count += g.indices.len() / 3;
        if *surface == Surface::Bark {
            continue;
        }
        assert!(g.normals.iter().all(|&n| Vec3::from_array(n).is_finite()));
        let project = |i: u32| {
            let d = Vec3::from_array(g.positions[i as usize]) - tree.root;
            if tree.planting.is_some() {
                assert!(
                    d.y <= tree.height + 0.00001 && d.xz().length() <= tree.radius + 0.00001,
                    "seed {}, {d:?} {tree:?}",
                    tree.seed
                );
            }
            Vec2::new(
                (d.xz().dot(dir) / tree.radius * 0.5 + 0.5) * W as f32,
                (d.y / tree.height - tree.clear_stem) / (1. - tree.clear_stem) * H as f32,
            )
        };
        for tri in g.indices.as_chunks::<3>().0 {
            let [a, b, c] = tri.map(project);
            let lo = a.min(b).min(c).as_uvec2();
            let hi = a.max(b).max(c).ceil().as_uvec2();
            for (y, row) in cells
                .iter_mut()
                .enumerate()
                .take(hi.y as usize)
                .skip(lo.y as usize)
            {
                for (x, cell) in row
                    .iter_mut()
                    .enumerate()
                    .take(hi.x as usize)
                    .skip(lo.x as usize)
                {
                    let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                    let sides = [(a, b), (b, c), (c, a)].map(|(v, w)| (p - v).perp_dot(w - v));
                    *cell |= sides.iter().all(|&d| d > 0.) || sides.iter().all(|&d| d < 0.);
                }
            }
        }
    }
    let green = |rows: &[[bool; W]]| rows.iter().flatten().filter(|&&v| v).count();
    ([green(&cells), green(&cells[64..])], count)
}

#[test]
fn courtyard_conifers_carry_visible_sprays_to_the_apex_and_keep_gaps() {
    let mut old = [0; 2];
    let mut new = [0; 2];
    let mut peak = 0;
    let mut all = std::collections::BTreeSet::new();
    for seed in 0..24 {
        let mut r = stream(seed, 32101);
        let height = r.random_range(1.95..7.4);
        let tree = Canopy {
            habit: Habit::Conifer,
            root: Vec3::new(0., 0.32, 0.),
            height,
            radius: height * Habit::Conifer.radius_ratio(&mut r),
            narrow: r.random_range(0.73..1.),
            clear_stem: Habit::Conifer.first_branch_fraction(&mut r),
            yaw: r.random_range(-PI..PI),
            seed,
            planting: Some(Collection::Woodland),
        };
        let mut mesh = Assembly::default();
        tree.build(&mut mesh);
        let bark = mesh.part(Surface::Bark, "plant");
        assert!(bark.positions[..9]
            .iter()
            .all(|v| (v[1] - tree.root.y + 0.037).abs() < 1e-6));
        let trunk = (0.16 * tree.radius).min(0.03 * height + 0.04 * tree.radius);
        for v in &bark.positions {
            let p = Vec3::from_array(*v) - tree.root;
            let limit = if p.y < (tree.clear_stem - 0.045) * height {
                trunk
            } else {
                tree.radius
            };
            assert!(
                p.y >= -0.038 && p.y <= height + 1e-5 && p.xz().length() <= limit + 1e-5,
                "{tree:?}: {p:?}"
            );
        }
        for dir in [Vec2::X, Vec2::Y] {
            let (before, _) = silhouette(
                &Canopy {
                    planting: None,
                    ..tree
                },
                dir,
            );
            let (after, triangles) = silhouette(&tree, dir);
            assert!(
                after[0] < 4500 && after[1] > 145,
                "seed {seed} {dir:?} {before:?} {after:?}"
            );
            peak = peak.max(triangles);
            all.insert(after[0] / 120);
            for i in 0..2 {
                old[i] += before[i];
                new[i] += after[i];
            }
        }
    }
    eprintln!("48 evergreen silhouettes [full crown, upper third] {old:?} → {new:?} pixels, {} profile bands, peak {peak} triangles", all.len());
    assert!(new[0] > old[0] * 3 / 2 && new[1] > 2 * old[1]);
    assert!(peak < 24_000 && all.len() >= 5);
}

#[test]
fn courtyard_broadleaf_forks_overhang_the_bole_but_stay_inside_the_planting() {
    let mut lean = [0; 3];
    let mut canopy = [usize::MAX, 0];
    let mut peak = 0;
    for habit in [Habit::Spreading, Habit::Vase, Habit::FlatTopped] {
        for seed in 0..24 {
            let mut r = stream(seed, 32101);
            let height = r.random_range(1.95..7.4);
            let tree = Canopy {
                habit,
                root: Vec3::new(0., 0.32, 0.),
                height,
                radius: height * habit.radius_ratio(&mut r),
                narrow: r.random_range(0.73..1.),
                clear_stem: habit.first_branch_fraction(&mut r),
                yaw: r.random_range(-PI..PI),
                seed,
                planting: Some(Collection::Woodland),
            };
            let mut a = Assembly::default();
            tree.build(&mut a);
            let trunk = (0.16 * tree.radius).min(0.03 * height + 0.04 * tree.radius);
            for g in a.parts.values() {
                for p in &g.positions {
                    let v = Vec3::from_array(*p) - tree.root;
                    let r = if v.y < (tree.clear_stem - 0.045) * height {
                        trunk
                    } else {
                        tree.radius
                    };
                    assert!(
                        v.y >= -0.038 && v.y <= height + 1e-5 && v.xz().length() <= r + 1e-5,
                        "{tree:?}: {v:?}"
                    );
                }
            }
            // The fourth nine-sided section of the trunk is the first fork.
            // The longitude seam repeats vertex 0, so exclude it from the mean.
            let g = a.part(Surface::Bark, "plant");
            let fork = g.positions[30..39]
                .iter()
                .map(|p| Vec3::from_array(*p))
                .sum::<Vec3>()
                / 9.;
            assert!((fork.y - tree.root.y - tree.clear_stem * height).abs() < 1e-5);
            let offset = (fork - tree.root).xz().length() / tree.radius;
            lean[usize::from(offset > 0.018) + usize::from(offset > 0.05)] += 1;
            for dir in [Vec2::X, Vec2::Y] {
                let ([green, upper], triangles) = silhouette(&tree, dir);
                assert!(
                    (580..3300).contains(&green) && upper > 72,
                    "{tree:?}: {green}/{upper}"
                );
                peak = peak.max(triangles);
                canopy[0] = canopy[0].min(green);
                canopy[1] = canopy[1].max(green);
            }
        }
    }
    eprintln!(
        "72 broadleaf trees, fork offsets {lean:?}, green cells {canopy:?}, peak {peak} triangles"
    );
    assert!(lean.iter().all(|&n| n >= 5));
    assert!(canopy[1] > canopy[0] * 3 / 2 && peak < 24_000);
}

#[test]
fn courtyard_terminals_vary_by_collection_stay_attached_and_replay() {
    use crate::scene::procedural_indoor::{materials, objects};
    use std::collections::BTreeSet;
    let mut droop = 0;
    let mut flowers = 0;
    let mut bracts = 0;
    let mut colored = 0;
    let mut tags = BTreeSet::new();
    let mut lobes = BTreeSet::new();
    let mut peak = 0;
    let mut coverage = [0_u64; 2];
    let mut total = [0_u64; 2];
    for seed in 0..192 {
        let planting = [
            Collection::Woodland,
            Collection::Tropical,
            Collection::DryGarden,
        ][(seed % 3) as usize];
        let mut r = stream(seed, 32714);
        let habit = Habit::sample(planting, &mut r);
        let height = r.random_range(1.95..7.4);
        let tree = Canopy {
            habit,
            root: Vec3::new(-1.64, 0.36, 0.25),
            height,
            radius: height * habit.radius_ratio(&mut r),
            narrow: r.random_range(0.73..1.),
            clear_stem: habit.first_branch_fraction(&mut r),
            yaw: r.random_range(-PI..PI),
            seed,
            planting: Some(planting),
        };
        let first = flush::Flush::sample(&tree);
        let trailing = first.fall > 0.;
        if tree.habit == Habit::Conifer {
            assert!(!trailing && first.bloom.is_none() && first.label == "plant");
            continue;
        }
        droop += usize::from(trailing);
        if first.label != "plant" {
            assert_eq!(planting, Collection::Woodland);
            assert!(first.bloom.is_none());
            colored += 1;
        }
        let mut a = Assembly::default();
        tree.build(&mut a);
        let mut other = Assembly::default();
        tree.build(&mut other);
        assert!(a.parts.keys().eq(other.parts.keys()));
        let points: BTreeSet<_> = a.parts[&(Surface::Bark, String::from("plant"))]
            .positions
            .iter()
            .map(|p| p.map(f32::to_bits))
            .collect();
        let mut triangles = 0;
        let mut whorls = 0;
        for (key, g) in &a.parts {
            let (surface, label) = key;
            assert_eq!(objects::part_label(label), "plant");
            if let Some(slot) = materials::finish_slot(*surface, label) {
                assert!(materials::registered_finish(*surface, slot));
                tags.insert(slot);
            }
            let replay = &other.parts[key];
            assert_eq!(g.positions, replay.positions);
            assert_eq!(g.indices, replay.indices);
            assert!(g
                .normals
                .iter()
                .all(|v| Vec3::from_array(*v).is_normalized()));
            triangles += g.indices.len() / 3;
            if *surface == Surface::Bark {
                continue;
            }
            for v in &g.positions {
                let p = Vec3::from_array(*v) - tree.root;
                assert!(
                    p.y >= (tree.clear_stem - 0.045) * height - 1e-5
                        && p.y <= height + 1e-5
                        && p.xz().length() <= tree.radius + 1e-5,
                    "{tree:?}: {p:?}"
                );
                let i = usize::from(trailing);
                coverage[i] +=
                    u64::from(p.y < height * (tree.clear_stem + (1. - tree.clear_stem) / 3.));
                total[i] += 1;
            }
            if label == first.label {
                continue;
            }
            assert_eq!(*surface, Surface::LeafLight);
            assert_eq!(g.positions.len() % 4, 0);
            let mut clusters = std::collections::BTreeMap::new();
            for blade in g.positions.as_chunks::<4>().0 {
                let at = blade[0].map(f32::to_bits);
                assert!(points.contains(&at), "floating blossom in {tree:?}");
                *clusters.entry(at).or_insert(0) += 1;
            }
            whorls += clusters.len();
            lobes.extend(clusters.into_values());
        }
        peak = peak.max(triangles);
        assert_eq!(first.bloom.is_some(), whorls > 0);
        flowers += usize::from(whorls > 0);
        bracts += whorls;
    }
    let [upright, hanging] = std::array::from_fn(|i| coverage[i] as f32 / total[i] as f32);
    eprintln!("192 courtyard trees, {colored} coloured, {flowers} with {bracts} blooms, {droop} trailing, lower-third share {upright:.3}/{hanging:.3}, peak {peak} triangles");
    assert!(colored >= 8 && flowers >= 36 && droop >= 36 && tags.len() == 7);
    assert_eq!(lobes, BTreeSet::from([4, 5, 6]));
    assert!(hanging > upright && peak < 24_000);
}
