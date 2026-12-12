use super::*;
use crate::scene::procedural_indoor::{
    layout::ObjectKind,
    objects::{audit, build_object_at_version},
};
use std::collections::BTreeSet;

#[test]
fn stems_emerge_from_soil_and_foliage_fits_both_table_and_floor_planters() {
    for variant in [0, 6, 12, 13] {
        let mut tips = BTreeSet::new();
        for seed in 0..96 {
            let mut o = audit::fixture(ObjectKind::Plant, seed);
            o.variant = variant;
            o.size = sample_size(variant, seed % 2 == 0, &mut stream(seed, 6470));
            let growth = Growth::sample(seed);
            let pot = PotProfile::sample(seed);
            let (radius, h) = pot.dimensions(&o, &growth);
            let fill = pots::Fill::new(radius, h, &pot);
            let a = build_object_at_version(&o, None, FITTED);
            let mut roots = Vec::new();
            let mut highest = 0_f32;
            let mut shades = 0;
            for ((s, _), mesh) in &a.parts {
                if matches!(s, Surface::Leaf | Surface::LeafLight) {
                    shades += 1;
                    for p in mesh.positions.iter().copied().map(Vec3::from) {
                        assert!(
                            (h..o.size.y).contains(&p.y),
                            "{variant}/{seed}: {p:?} rim {h}"
                        );
                        assert!(p.xz().length() <= 0.48 * o.size.x.min(o.size.z) + 1e-6);
                    }
                    for tri in mesh.indices.as_chunks::<3>().0 {
                        let [a, b, c] = tri.map(|i| Vec2::from(mesh.uvs[i as usize]));
                        assert!((b - a).perp_dot(c - a).abs() > 1e-6);
                    }
                }
                if *s != Surface::Bark {
                    continue;
                }
                // Group the actual end fans, ignoring the thin 5-sided
                // petioles. Each 8-sided stem has a base and a tip.
                let caps: Vec<_> = mesh
                    .indices
                    .as_chunks::<3>()
                    .0
                    .chunk_by(|a, b| a[0] == b[0])
                    .filter(|fan| fan.len() == 8)
                    .map(|fan| {
                        let [center, edge, _] =
                            fan[0].map(|i| Vec3::from(mesh.positions[i as usize]));
                        (center, center.distance(edge))
                    })
                    .collect();
                assert!(caps.len().is_multiple_of(2));
                for &[(base, radius), (tip, _)] in caps.as_chunks::<2>().0 {
                    if base.y <= fill.level + 1e-6 {
                        assert!(base.xz().length() + radius < fill.roots);
                        roots.push((base, radius));
                    }
                    highest = highest.max(tip.y);
                }
            }
            assert_eq!(shades, 2);
            let leaders = match variant {
                6 => 1,
                13 => growth.count(9),
                _ => growth.leader_count,
            };
            assert_eq!(roots.len(), leaders);
            for (i, (r, rad)) in roots.iter().enumerate() {
                assert!(r.y < fill.level);
                assert!(roots[..i]
                    .iter()
                    .all(|(q, other)| r.distance(*q) > rad + other));
            }
            let peak = (highest - fill.level) / (o.size.y - fill.level);
            assert!((peak - Habit::sample(&o, &growth).tallest).abs() < 1e-5);
            tips.insert((peak * 1000.).round() as u32);
        }
        assert!(tips.len() > 40, "{variant}: {tips:?}");
    }
}

#[test]
fn tilted_fans_keep_each_complete_leaflet_inside_its_own_sector() {
    let mut counts = BTreeSet::new();
    for seed in 0..96 {
        let mut rng = stream(seed, 123);
        let g = Growth::sample(seed);
        let (sin, cos) = rng.random_range(-0.60_f32..0.68).sin_cos();
        let axis = Vec3::new(cos, sin, 0.);
        let normal = Vec3::new(-sin, cos, 0.);
        let hub = Vec3::new(0.26, 0.61, 0.);
        let space = Canopy {
            base: Vec3::Y * 0.15,
            height: 0.85,
            rim: 0.20,
            roots: 0.14,
            spread: 0.40,
            radius: 0.48,
        };
        let leaf = lamina::Blade {
            hub,
            axis,
            normal,
            length: 0.31,
            width: 0.09,
            outline: lamina::Outline::Rubber,
            age: rng.random(),
        };
        let mut a = Assembly::default();
        clusters::fan(leaf, &mut a, space, &g, &mut rng);
        let blades = a
            .parts
            .values()
            .next()
            .unwrap()
            .positions
            .as_chunks::<23>()
            .0;
        counts.insert(blades.len());
        let project = |p: [f32; 3]| {
            let d = Vec3::from(p) - hub;
            (d - normal * d.dot(normal)).normalize()
        };
        let tips: Vec<_> = blades.iter().map(|b| project(b[22])).collect();
        let mut pitches = Vec::new();
        for (i, b) in blades.iter().enumerate() {
            assert_eq!(Vec3::from(b[0]), hub);
            // Each sector is convex, so checking emitted vertices proves the
            // same for triangle interiors, even after curling and fitting.
            for &p in &b[1..] {
                let dir = project(p);
                assert!(tips
                    .iter()
                    .enumerate()
                    .all(|(j, t)| i == j || dir.dot(tips[i]) > dir.dot(*t)));
            }
            pitches.push(tips[i].dot(tips[(i + 1) % blades.len()]));
        }
        assert!(pitches.windows(2).any(|w| (w[1] - w[0]).abs() > 0.001));
    }
    assert_eq!(counts, BTreeSet::from([5, 6, 7, 8, 9]));
}

#[test]
fn replacement_crowns_retain_the_installed_vessel_and_its_dressing() {
    for variant in [0, 6, 12, 13] {
        for seed in 0..16 {
            let mut o = audit::fixture(ObjectKind::Plant, seed);
            o.variant = variant;
            let old = build_object_at_version(&o, None, FITTED - 1);
            let new = build_object_at_version(&o, None, FITTED);
            for (key, part) in old.parts {
                if matches!(key.0, Surface::Leaf | Surface::LeafLight | Surface::Bark) {
                    continue;
                }
                let replacement = &new.parts[&key];
                assert_eq!(part.positions, replacement.positions);
                assert_eq!(part.normals, replacement.normals);
                assert_eq!(part.uvs, replacement.uvs);
                assert_eq!(part.indices, replacement.indices);
            }
        }
    }
}
