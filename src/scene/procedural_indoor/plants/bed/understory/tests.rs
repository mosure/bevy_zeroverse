use super::*;
use crate::scene::procedural_indoor::{
    materials,
    objects::{self, audit},
};

// Rasterize the side silhouette, counting overlapping blades just once.
// The bottom 23 mm are behind the lip of the box.
fn visible_foliage(a: &Assembly, size: Vec2) -> f32 {
    let mut cells = [0_u128; 40];
    let scale = Vec2::new(128. / size.x, 40. / 0.83);
    for g in a.parts.values() {
        for &v in &g.positions {
            let p = Vec3::from_array(v);
            assert!(
                p.xz().abs().cmplt(size * 0.5).all() && (-0.006..0.84).contains(&p.y),
                "{p} outside {size}"
            );
        }
        for t in g.indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|j| {
                let p = Vec3::from_array(g.positions[j as usize]);
                (p.xy() + Vec2::new(size.x * 0.5, -0.023)) * scale
            });
            let lo = a.min(b).min(c).max(Vec2::ZERO).as_uvec2();
            let hi = a.max(b).max(c).ceil().as_uvec2();
            for y in lo.y..hi.y {
                for x in lo.x..hi.x {
                    let p = Vec2::new(x as f32, y as f32) + 0.5;
                    let area = [
                        (b - a).perp_dot(p - a),
                        (c - b).perp_dot(p - b),
                        (a - c).perp_dot(p - c),
                    ];
                    if area.iter().all(|&s| s > 0.) || area.iter().all(|&s| s < 0.) {
                        cells[y as usize] |= 1_u128 << x;
                    }
                }
            }
        }
    }
    cells.iter().map(|v| v.count_ones()).sum::<u32>() as f32 / (128. * 40.)
}

#[test]
fn courtyard_dining_planters_include_dense_and_young_plantings_inside_the_rim() {
    let mut fills = Vec::new();
    let mut triangles = 0;
    for seed in 0..256 {
        let mut r = stream(seed, 0x237a);
        let stock = Collection::sample(&mut r);
        let size = Vec2::new(r.random_range(0.88..3.4), r.random_range(0.23..0.72));
        let mut a = Assembly::default();
        plant_trough(&mut a, stock, seed, Transform::IDENTITY, size);
        triangles += a.parts.values().map(|g| g.indices.len() / 3).sum::<usize>();
        fills.push(visible_foliage(&a, size));
    }
    fills.sort_unstable_by(f32::total_cmp);
    let quantiles = [fills[25], fills[128], fills[230]];
    eprintln!("256 troughs, side coverage p10/50/90 {quantiles:?}, {triangles} triangles");
    assert!(fills[25] < 0.055 && fills[128] > 0.085 && fills[230] > 0.13);
    assert!(triangles < 256 * 700);
}

#[test]
fn courtyard_underplanting_is_rooted_clear_of_coping_and_bounded() {
    let mut habits = [0; 4];
    let mut roots = 0;
    let mut blooming = 0;
    let mut high = 0;
    let mut dyes = std::collections::BTreeSet::new();
    for seed in 0..192 {
        let mut o = super::super::tests::fixture(seed);
        if seed % 3 == 1 {
            o.variant = Collection::from_bed(o.variant).border_variant(o.variant);
            o.size.z *= 0.6;
        }
        assert!(Garden::sample_at(&o, OPEN_EDGE_VERSION - 1)
            .understory
            .is_none());
        let garden = Garden::sample(&o);
        let Some(drift) = &garden.understory else {
            continue;
        };
        let again = Garden::sample(&o).understory.unwrap();
        assert_eq!(
            serde_json::to_vec(drift).unwrap(),
            serde_json::to_vec(&again).unwrap()
        );
        let mut ground = Assembly::default();
        garden.ground.mesh(&mut ground);
        let skin = ground.parts.values().next().unwrap();
        habits[drift.habit as usize] += 1;
        let mut bloom = false;
        for (i, c) in drift.clusters.iter().enumerate() {
            assert!(super::super::tests::heights(skin, c.root.xz())
                .any(|y| (y - c.root.y).abs() < 2e-6));
            assert!(drift.clusters[..i]
                .iter()
                .all(|other| c.root.distance(other.root) > 0.56 * (c.reach + other.reach)));
            let mut leaves = Assembly::default();
            c.fan(&mut leaves, drift.habit, "other_prop");
            let g = leaves.parts.values().next().unwrap();
            let (blades, rest) = g.positions.as_chunks::<8>();
            assert!(rest.is_empty());
            for blade in blades {
                assert!(blade[0][1] < c.root.y && blade[2][1] > c.root.y);
                assert!(blade
                    .iter()
                    .all(|&p| Vec3::from_array(p).xz().distance(c.root.xz()) <= c.reach + 1e-5));
            }
            bloom |= c.inflorescence;
            roots += 1;
        }
        let mut layer = Assembly::default();
        drift.build(&mut layer);
        audit::check(&o, &layer).unwrap();
        let count = layer
            .parts
            .values()
            .map(|g| g.indices.len() / 3)
            .sum::<usize>();
        high = high.max(count);
        for ((surface, key), g) in &layer.parts {
            for p in &g.positions {
                let v = Vec3::from_array(*p);
                assert!(v.y > 0. && v.y <= drift.top() + 1e-5 && v.y <= o.size.y);
                assert!(garden.ground.at(v.xz()).clearance_m > 0.005);
            }
            if key.contains("#finish") {
                let slot = materials::finish_slot(*surface, key).unwrap();
                assert!(materials::registered_finish(*surface, slot));
                dyes.insert(slot);
            }
        }
        if bloom {
            blooming += 1;
            let a = objects::build_object(&o);
            assert!(a.parts.keys().any(|(s, l)| *s == Surface::LeafLight
                && l.starts_with("plant#finish")
                && materials::finish_slot(*s, l) == drift.pigment));
        }
    }
    let patches = habits.iter().sum::<usize>();
    eprintln!("underplanted islands: {patches}/192, habits {habits:?}, {roots} rooted plants, {blooming} in flower, max {high} triangles");
    assert!(patches > 100 && patches < 182 && blooming > 28 && blooming < patches);
    assert!(dyes.len() == 5 && high <= 3800 && habits.iter().all(|&n| n >= 10));
}
