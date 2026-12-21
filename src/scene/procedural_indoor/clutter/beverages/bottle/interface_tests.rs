use super::{mould::Top, *};
use crate::scene::procedural_indoor::geometry::Geometry;
use crate::scene::procedural_indoor::{
    clutter::beverages::test_geometry::triangles,
    materials::{flask, glass::tableware},
    objects::{audit, build_object, build_object_at_version},
};
use std::collections::{BTreeMap, BTreeSet};

/// Join chart seams, including the duplicate centre points on each fan.
fn closed_part(g: &Geometry, skirt: f32, ring: bool) {
    let mut edges = BTreeMap::new();
    let mut faces = 0;
    let mut vertices = BTreeSet::new();
    for indices in g.indices.as_chunks::<3>().0 {
        let t = indices.map(|i| Vec3::from_array(g.positions[i as usize]));
        let below = t[0].y < skirt;
        assert!(t.iter().all(|v| (v.y < skirt) == below));
        if below != ring {
            continue;
        }
        let face = (t[1] - t[0]).cross(t[2] - t[0]);
        let points = t.map(|v| (v + Vec3::ZERO).to_array().map(f32::to_bits));
        faces += 1;
        for i in 0..3 {
            assert!(
                Vec3::from_array(g.normals[indices[i] as usize]).dot(face) > 0.,
                "{t:?}"
            );
            let (a, b) = (points[i], points[(i + 1) % 3]);
            vertices.insert(a);
            edges.entry((a.min(b), a.max(b))).or_insert([0; 2])[usize::from(a < b)] += 1;
        }
    }
    assert!(edges.values().all(|count| *count == [1, 1]));
    assert!(faces > 0);
    assert_eq!(
        vertices.len() + faces,
        edges.len() + if ring { 0 } else { 2 }
    );
}

#[test]
fn tamper_ring_has_an_inside_and_replaces_the_covered_glass() {
    let mut seen = BTreeSet::new();
    for seed in 0..192 {
        let o = audit::fixture(ObjectKind::WaterBottle, seed);
        let p = parameters(&o);
        let m = Mould::sample(&o, &p, &Closure::sample(&o, &p));
        let Some([lo, hi]) = m.seal() else { continue };
        seen.insert(m.top as u8);
        assert!(lo > m.throat_m && hi < m.skirt_m);
        let a = build_object(&o);
        let cap = &a.parts[&(Surface::Plastic, package_print::cap(&o).into())];
        closed_part(cap, m.skirt_m, true);
        let (surface, label) = flask::Stock::sample(&o, &p).finish();
        let neck = &a.parts[&(surface, label.into())];
        // Welded rings on either side of the seal. An uncut outer wall
        // would still have a face crossing this interval.
        let seam = |g: &Geometry, y: f32| {
            g.positions
                .iter()
                .map(|&v| Vec3::from(v))
                .filter(|v| v.y == y && (v.xz().length() - m.neck_m).abs() < 1e-6)
                .map(|v| v.xz().to_array().map(f32::to_bits))
                .collect::<BTreeSet<_>>()
        };
        for y in [lo, hi] {
            assert_eq!(seam(cap, y).len(), 32);
            assert_eq!(seam(cap, y), seam(neck, y));
        }
        assert!(triangles(neck).all(|tri| tri.iter().all(|v| v.y <= lo)
            || tri.iter().all(|v| v.y >= hi)
            || tri.iter().all(|v| v.xz().length() < m.neck_m - 1e-6)));
        let inside = triangles(cap).filter(|tri| {
            tri.iter()
                .all(|v| (v.y == hi || v.y == lo) && (v.xz().length() - m.neck_m).abs() < 1e-6)
        });
        let mut faces = 0;
        for [a, b, c] in inside {
            assert!((b - a).cross(c - a).xz().dot(a.xz()) < 0.);
            faces += 1;
        }
        assert_eq!(faces, 64);
    }
    assert_eq!(seen.len(), 2);
}

#[test]
fn turned_valves_join_the_full_grip_without_gaps_or_overlapping_decks() {
    let mut designs = BTreeSet::new();
    let mut tris = [0; 2];
    for seed in 0..512 {
        let o = audit::fixture(ObjectKind::WaterBottle, seed);
        let p = parameters(&o);
        let closure = Closure::sample(&o, &p);
        let m = Mould::sample(&o, &p, &closure);
        if !matches!(m.top, Top::Sport | Top::Button) {
            continue;
        }
        designs.insert((m.top as u8, closure.flutes));
        let id = (Surface::Plastic, package_print::cap(&o).into());
        let a = build_object(&o);
        let cap = &a.parts[&id];
        closed_part(cap, m.skirt_m, false);
        let old = build_object_at_version(&o, None, WALL_CONTACT - 1);
        tris[0] += old.parts[&id].indices.len() / 3;
        tris[1] += cap.indices.len() / 3;
        let ring: BTreeSet<_> = cap
            .positions
            .iter()
            .map(|&v| Vec3::from_array(v))
            .filter(|v| v.y == m.lid_m && v.xz().length() < 0.80 * m.cap_m)
            .map(|v| v.xz().to_array().map(f32::to_bits))
            .collect();
        assert_eq!(ring.len(), valve::SIDES);
    }
    assert!(designs.len() > 20);
    assert!(tris[1] < tris[0]);
}

#[test]
fn water_and_both_glass_interfaces_share_one_exact_mould_section() {
    let mut wet_count = 0;
    let mut old_faces = 0;
    let mut faces = 0;
    for seed in 0..512 {
        let o = audit::fixture(ObjectKind::WaterBottle, seed);
        let p = parameters(&o);
        let stock = flask::Stock::sample(&o, &p);
        let (surface, label) = stock.finish();
        let a = build_object(&o);
        let key = (Surface::ContainerGlass, tableware::IMMERSED.into());
        let water = (Surface::Liquid, o.kind.class_name().into());
        let filled = p.style <= 2 && !p.empty;
        assert_eq!(a.parts.contains_key(&key), filled);
        assert_eq!(a.parts.contains_key(&water), filled);
        if !filled {
            continue;
        }
        wet_count += 1;
        let wall = &a.parts[&(surface, label.into())];
        let wet = &a.parts[&key];
        let free = &a.parts[&water];
        let y = p.fill_fraction * o.size.y;
        assert_eq!(free.indices.len(), (32 * 3) * 3);
        assert!(triangles(free).all(|[a, b, c]| (b - a).cross(c - a).y > 0.));
        assert!(free
            .positions
            .iter()
            .all(|v| (y - 0.00066..=y).contains(&v[1])));
        let ring = |g: &Geometry| {
            g.positions
                .iter()
                .zip(&g.normals)
                .filter(|(v, _)| v[1] == y)
                .map(|(&v, &n)| (v.map(f32::to_bits), n.map(f32::to_bits)))
                .collect::<BTreeMap<_, _>>()
        };
        let joined = ring(wet);
        assert_eq!(joined.len(), 32);
        assert!(joined.keys().eq(ring(free).keys()));
        assert_eq!(joined, ring(wall));
        let old = build_object_at_version(&o, None, WALL_CONTACT - 1);
        assert!(!old.parts.contains_key(&key));
        assert!(old.parts[&water]
            .positions
            .iter()
            .any(|v| v[1] < 0.03 * o.size.y));
        old_faces += old.parts[&water].indices.len() / 3;
        faces += free.indices.len() / 3;
    }
    assert!(wet_count > 128 && faces * 3 < old_faces);
}

#[test]
fn rolled_bottle_bases_keep_the_original_fill_and_print() {
    let mut changed = 0;
    for seed in 0..128 {
        let o = audit::fixture(ObjectKind::WaterBottle, seed);
        let p = parameters(&o);
        let stock = flask::Stock::sample(&o, &p);
        let (_, label) = stock.finish();
        let old = build_object_at_version(&o, None, PRESSED_GLASS - 1);
        let new = build_object(&o);
        assert!(old.parts.keys().eq(new.parts.keys()));
        assert_eq!(new.bounds(), old.bounds());
        for ((mat, name), g) in &new.parts {
            let before = &old.parts[&(*mat, name.clone())];
            if *mat == Surface::ContainerGlass && name == label {
                changed += 1;
                assert_eq!(g.indices.len(), before.indices.len() + 32 * 6);
                assert!(triangles(g).all(|t| t.iter().any(|v| v.y > 0.)));
            } else {
                assert_eq!(g.positions, before.positions);
                assert_eq!(g.normals, before.normals);
                assert_eq!(g.uvs, before.uvs);
                assert_eq!(g.indices, before.indices);
            }
        }
    }
    assert!(changed > 28);
}
