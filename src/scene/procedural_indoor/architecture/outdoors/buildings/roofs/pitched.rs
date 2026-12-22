//! Closed gables and shed roofs. Split the end faces at the underside of
//! the roof sheet so the wall, fascia and roof meet edge for edge.
use super::*;
use crate::scene::procedural_indoor::materials::exterior::roofing;

pub(super) fn shell(
    a: &mut Assembly,
    b: &Building,
    parcel: u64,
    facing: &str,
    profile: &[Vec2],
    z: f32,
    point: impl Fn(Vec2, f32) -> Vec3,
) {
    let [left, right, eave, ridge] = [profile[0], profile[1], profile[2], profile[3]];
    let under = ridge - Vec2::Y * (eave.y - right.y);
    let fascia = finish(Surface::Metal, "other_structure", parcel);
    let visible = b.overlooked(point(Vec2::ZERO, 0.).y);
    let roof = if visible {
        roofing::label(parcel)
    } else {
        finish(b.roof_material, "other_structure", parcel)
    };
    let along = (point(right, z) - point(left, z)).normalize();
    let outward = (point(left, z) - point(left, -z)).normalize();
    // Extrude the polygon contour. Follow its counter-clockwise profile
    // so each normal looks out, including on the underside of the eaves.
    let edge = |g: &mut Geometry, a: Vec2, b: Vec2| {
        let quad = [point(a, -z), point(b, -z), point(b, z), point(a, z)];
        let span = quad[2] - quad[3];
        let outside = span.cross(outward);
        if visible && outside.y > 0. && a.y != b.y {
            // U always climbs the slope, even on the opposite face of a
            // gable. V follows the ridge continuously across both faces.
            let up = span.normalize() * (b.y - a.y).signum();
            g.planar_quad(quad, outside, |p, _| p.map(|v| [v.dot(up), v.dot(outward)]));
        } else {
            g.metric_quad(quad, outside);
        }
    };
    if visible {
        edge(a.part(Surface::Metal, &fascia), left, right);
    }
    let g = a.part(b.roof_material, &roof);
    if !visible {
        edge(g, left, right);
    }
    edge(g, eave, ridge);
    if let Some(&other) = profile.get(4) {
        edge(g, ridge, other);
    }
    let g = a.part(b.wall, facing);
    if profile.len() == 4 {
        edge(g, under, left);
    }
    for sign in [-1., 1.] {
        let mut vertices = [left, right, under].map(|uv| point(uv, sign * z));
        if sign < 0. {
            vertices.reverse();
        }
        let start = g.positions.len() as u32;
        for p in vertices {
            g.positions.push(p.to_array());
            g.normals.push((sign * outward).to_array());
            g.uvs.push([p.dot(along), sign * p.y]);
        }
        g.indices.extend([start, start + 1, start + 2]);
    }
    let g = a.part(Surface::Metal, &fascia);
    edge(g, right, eave);
    if let Some(&other) = profile.get(4) {
        edge(g, other, left);
    } else {
        edge(g, ridge, under);
    }
    for sign in [-1., 1.] {
        let end = |uv| point(uv, sign * z);
        g.metric_quad([right, eave, ridge, under].map(end), sign * outward);
        if let Some(&other) = profile.get(4) {
            g.metric_quad([under, ridge, other, left].map(end), sign * outward);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::architecture::outdoors::qualification;
    use std::collections::BTreeMap;

    #[test]
    fn seam_coordinates_follow_real_metres_on_both_slopes() {
        let p = Parcel {
            center: Vec2::new(-11., 13.),
            size: Vec2::new(6., 4.),
            yaw: 2.61,
            kind: 0,
            seed: 591,
        };
        let mut b = Building::sample(&p, 38., elevation::VERSION);
        b.site.storeys = 2;
        b.site.rise = 6.8;
        let tf = Transform::from_translation(Vec3::new(-11., 6., 13.))
            .with_rotation(Quat::from_rotation_y(p.yaw));
        let mut a = Assembly::default();
        let profile = [
            Vec2::new(-3., -0.035),
            Vec2::new(2.4, -0.035),
            Vec2::new(2.4, 0.04),
            Vec2::new(0., 1.28),
            Vec2::new(-3., 0.04),
        ];
        shell(
            &mut a,
            &b,
            p.seed,
            "other_structure",
            &profile,
            2.,
            |p, z| tf.transform_point(p.extend(z)),
        );
        let g = &a.parts[&(b.roof_material, roofing::label(p.seed))];
        assert_eq!(g.positions.len(), 8);
        let forward = tf.rotation * Vec3::Z;
        for (plane, uv) in g
            .positions
            .as_chunks::<4>()
            .0
            .iter()
            .zip(g.uvs.as_chunks::<4>().0)
        {
            for i in 0..4 {
                let j = (i + 1) % 4;
                let span = Vec3::from(plane[j]) - Vec3::from(plane[i]);
                let d = Vec2::from(uv[j]) - Vec2::from(uv[i]);
                assert!((span.length() - d.length()).abs() < 1e-5);
                assert!((d.y - span.dot(forward)).abs() < 1e-5);
                if span.y != 0. {
                    assert!(d.x * span.y > 0.);
                }
            }
        }
    }

    #[test]
    fn folded_ends_meet_the_facing_and_the_roof_on_every_edge() {
        for seed in 0..64 {
            let mut r = stream(seed, 1096);
            let p = Parcel {
                center: Vec2::new(-11.2, 4.1),
                size: Vec2::new(r.random_range(3.12..8.1), r.random_range(2.8..6.7)),
                yaw: r.random_range(-3.1..3.1),
                kind: 0,
                seed,
            };
            let mut b = Building::sample(&p, 38., elevation::VERSION);
            b.roof = 1 + seed as u8 % 2;
            let mut a = Assembly::default();
            let wall = cladding::facade(b.wall, seed);
            super::super::build(&mut a, &p, &b, Vec2::ZERO, p.size, 5.67, Some(&wall));
            qualification::check(&a);
            // Count positions across material boundaries. A skipped closure,
            // a T-junction, or a duplicate face breaks this invariant.
            let mut edges = BTreeMap::new();
            for g in a.parts.values() {
                for tri in g.indices.as_chunks::<3>().0 {
                    for i in 0..3 {
                        let vertex = |j: usize| g.positions[tri[j] as usize].map(f32::to_bits);
                        let (u, v) = (vertex(i), vertex((i + 1) % 3));
                        assert_ne!(u, v);
                        let key = (u.min(v), u.max(v));
                        let count = edges.entry(key).or_insert([0, 0]);
                        count[usize::from(u > v)] += 1;
                    }
                }
            }
            assert!(
                edges.values().all(|n| *n == [1, 1]),
                "seed={seed} roof={}",
                b.roof
            );
        }
    }
}
