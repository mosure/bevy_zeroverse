//! An optional flush edge between a lawn or gravel bed and the walking
//! surface. Cut it from the bed, preserving the exact outside seams, rather
//! than laying a second surface over the finished deck.
use super::*;
use crate::scene::procedural_indoor::{layout::stream, materials::exterior};
use rand::Rng;
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn fit(a: &mut Assembly, field: (Surface, String), seed: u64) {
    let mut r = stream(seed, u64::from_le_bytes(*b"EdgeBand"));
    let (finish, width) = match r.random_range(0..100) {
        0..26 => return,
        26..48 => (Surface::Metal, r.random_range(0.027..0.067)),
        48..70 => (Surface::Terracotta, r.random_range(0.082..0.16)),
        _ => (Surface::Concrete, r.random_range(0.076..0.19)),
    };
    if let Some(rim) = a.parts.get_mut(&field).and_then(|g| inset(g, width)) {
        a.append_part(finish, exterior::label(finish, "floor", r.random()), rim);
    }
}

fn inset(g: &mut Geometry, width: f32) -> Option<Geometry> {
    // Interior edges pair off exactly once after seams::join. Use position
    // keys so neighboring tiles agree even when they have separate indices.
    let p = |v: [f32; 3]| Vec2::new(v[0], v[2]);
    let key = |v: Vec2| v.to_array().map(seams::key);
    let point = |k: [u32; 2]| Vec2::from_array(k.map(f32::from_bits));
    let mut edges = BTreeSet::new();
    let triangles = g.indices.as_chunks::<3>().0;
    for tri in triangles {
        let [a, b, c] = tri.map(|i| key(p(g.positions[i as usize])));
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if !edges.remove(&(v, u)) {
                edges.insert((u, v));
            }
        }
    }
    // The reverse of the upward-facing XZ winding has the soil to the
    // left. Fit one mitre at each junction, including re-entrant corners.
    let prev: BTreeMap<_, _> = edges.iter().map(|&(a, b)| (b, a)).collect();
    if prev.len() != edges.len() || edges.is_empty() {
        return None; // Two islands touching at one point cannot share a mitre.
    }
    let mut shifts = BTreeMap::new();
    for &(a, b) in &edges {
        let at = point(a);
        let direction = polygon::inset_direction(&[point(b), at, point(*prev.get(&a)?)], 1);
        if direction.length_squared() > 6.25 || !direction.is_finite() {
            return None;
        }
        shifts.insert(a, at + direction * width);
    }
    let shifted = |old: Vec2| shifts.get(&key(old)).copied().unwrap_or(old);
    // Every old internal edge stays paired. With the outside fixed, keeping
    // each triangle upward also prevents overlaps at narrow necks. Decline
    // the whole trim before writing anything if the stock won't fit.
    let mut planted = 0.;
    let mut available = 0.;
    for tri in triangles {
        let old = tri.map(|i| p(g.positions[i as usize]));
        let area = -polygon::area(&old);
        let inset_area = -polygon::area(&old.map(shifted));
        if inset_area <= area * 0.30 {
            return None;
        }
        planted += inset_area;
        available += area;
    }
    if planted < available * 0.65 {
        return None;
    }
    let mut rim = Geometry::default();
    rim.reserve_first_quads(edges.len());
    for (a, b) in edges {
        let poly = [point(a), point(b), shifts[&b], shifts[&a]];
        if polygon::area(&poly[..3]) >= -1e-8
            || polygon::area(&[poly[0], poly[2], poly[3]]) >= -1e-8
        {
            return None;
        }
        rim.vertex_quad(
            poly.map(|v| [v.x, 0., v.y].into()),
            [Vec3::Y; 4],
            poly.map(|v| [v.x, -v.y]),
        );
    }
    for (v, uv) in g.positions.iter_mut().zip(&mut g.uvs) {
        let new = shifted(p(*v));
        *v = [new.x, 0., new.y];
        *uv = [new.x, -new.y];
    }
    Some(rim)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn courtyard_edging_is_carved_out_of_the_field_or_omitted_completely() {
        let mut g = Geometry::default();
        let points = [[0., 0.], [0., 1.], [2., 1.], [2., 0.]];
        g.vertex_quad(
            points.map(|[x, z]| Vec3::new(x, 0., z)),
            [Vec3::Y; 4],
            points,
        );
        let before = g.clone();
        assert!(inset(&mut g, 0.60).is_none());
        assert_eq!(g.positions, before.positions);
        assert_eq!(g.uvs, before.uvs);
        let rim = inset(&mut g, 0.10).unwrap();
        assert_eq!(rim.indices.len(), 24);
        assert_eq!(
            g.positions,
            [
                [0.1, 0., 0.1],
                [0.1, 0., 0.9],
                [1.9, 0., 0.9],
                [1.9, 0., 0.1]
            ]
        );
        let mut a = Assembly::default();
        a.append_part(Surface::Metal, "floor".into(), rim);
        a.append_part(Surface::Soil, "floor".into(), g);
        for part in a.parts.values_mut() {
            for p in &mut part.positions {
                p[0] -= 1.;
                p[2] -= 0.5;
            }
        }
        seams::assert_closed_top(&a, Vec3::new(2., 4., 1.));
    }
}
