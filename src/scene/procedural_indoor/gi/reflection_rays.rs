//! Traverse neighboring cubemap rays together. Each lane keeps the median
//! tree's original visit order, strict distance test and barycentric values.
use super::{trace_triangles, Node, Triangle, Vec2, Vec3, Vec4};

type Hit = (usize, f32, Vec2);

pub(super) fn closest(
    triangles: &[Triangle],
    nodes: &[Node],
    origin: Vec3,
    directions: &[Vec3; 4],
    limit: f32,
) -> [Option<Hit>; 4] {
    let mut hits = [None; 4];
    if nodes.is_empty() {
        return hits;
    }
    let dir = [0, 1, 2].map(|axis| Vec4::from_array(directions.map(|d| d[axis])));
    let inverse = dir.map(Vec4::recip);
    // Axis-parallel rays on slab faces require the scalar NaN convention.
    // Opposite octants can visit coincident geometry in a different order.
    if inverse
        .iter()
        .any(|v| !v.is_finite() || !matches!(v.cmpge(Vec4::ZERO).bitmask(), 0 | 15))
    {
        return directions
            .map(|d| trace_triangles::<false>(triangles, nodes, origin, d, limit, false));
    }
    let positive = inverse.map(|v| v.x > 0.);
    let mut distance = Vec4::splat(limit);
    let mut stack = [(0usize, 0u32); 64];
    stack[0] = (0, 15);
    let mut len = 1;
    while len > 0 {
        len -= 1;
        let (index, parent_lanes) = stack[len];
        let node = &nodes[index];
        let lo = node.lo - origin;
        let hi = node.hi - origin;
        let mut near = Vec4::ZERO;
        let mut far = distance;
        for axis in 0..3 {
            let (a, b) = if positive[axis] {
                (lo[axis], hi[axis])
            } else {
                (hi[axis], lo[axis])
            };
            near = near.max(inverse[axis] * a);
            far = far.min(inverse[axis] * b);
        }
        let lanes = near.cmple(far).bitmask() & parent_lanes;
        if lanes == 0 {
            continue;
        }
        if node.count == 0 {
            let (near, far) = if positive[node.axis] {
                (index + 1, node.right)
            } else {
                (node.right, index + 1)
            };
            stack[len] = (far, lanes);
            stack[len + 1] = (near, lanes);
            len += 2;
            continue;
        }
        for (i, triangle) in triangles[node.start..node.start + node.count]
            .iter()
            .enumerate()
        {
            let ac = triangle.ac;
            let p = [
                dir[1] * ac.z - dir[2] * ac.y,
                dir[2] * ac.x - dir[0] * ac.z,
                dir[0] * ac.y - dir[1] * ac.x,
            ];
            let det = dot(triangle.ab, p);
            let mut valid = det.abs().cmpge(Vec4::splat(1e-9));
            if valid.bitmask() & lanes == 0 {
                continue;
            }
            let inv_det = det.recip();
            let t = origin - triangle.a;
            let u = dot(t, p) * inv_det;
            valid &= u.cmpge(Vec4::ZERO) & u.cmple(Vec4::ONE);
            if valid.bitmask() & lanes == 0 {
                continue;
            }
            let q = t.cross(triangle.ab);
            let v = dot(q, dir) * inv_det;
            valid &= !v.cmplt(Vec4::ZERO) & !(u + v).cmpgt(Vec4::ONE);
            let d = Vec4::splat(ac.dot(q)) * inv_det;
            let mut closer =
                (valid & d.cmpgt(Vec4::splat(0.0002)) & d.cmplt(distance)).bitmask() & lanes;
            while closer != 0 {
                let lane = closer.trailing_zeros() as usize;
                closer &= closer - 1;
                distance[lane] = d[lane];
                hits[lane] = Some((node.start + i, d[lane], Vec2::new(u[lane], v[lane])));
            }
        }
    }
    hits
}

#[inline]
fn dot(v: Vec3, lanes: [Vec4; 3]) -> Vec4 {
    lanes[0] * v.x + lanes[1] * v.y + lanes[2] * v.z
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::gi::bvh;

    #[test]
    fn packet_matches_scalar_hit_identity_distance_and_uv() {
        let mut triangles: Vec<_> = (0..161)
            .map(|i| {
                // Include coincident faces on either side of a median split,
                // degeneracies, and regions visible to just one lane.
                let k = i / 2;
                let a = Vec3::new(
                    (k % 5) as f32 - 2.,
                    (k / 5 % 4) as f32 - 2.,
                    0.5 + (k / 20) as f32,
                );
                let [ab, ac] = if k % 3 == 0 {
                    [Vec3::new(0.73, 0.27, 0.18), Vec3::new(-0.22, 0.91, 0.13)]
                } else {
                    [Vec3::X, Vec3::Y]
                };
                Triangle {
                    a,
                    ab: if i % 17 == 0 { Vec3::ZERO } else { ab },
                    ac,
                    uv: [Vec2::ZERO, Vec2::X, Vec2::Y],
                    normal: Vec3::Z,
                    material: i,
                }
            })
            .collect();
        let nodes = bvh::build_probe_tree(&mut triangles);
        let bits = |hit: Option<Hit>| {
            hit.map(|(id, d, uv)| (id, d.to_bits(), uv.to_array().map(f32::to_bits)))
        };
        let mut hits = 0;
        let mut misses = 0;
        for origin in [
            Vec3::ZERO,
            Vec3::new(-2., -1., 0.5),
            Vec3::new(0.2, 0.1, 4.5),
        ] {
            let directions = [
                Vec3::new(-0.1, 0.3, 1.),
                Vec3::new(0.1, 0.3, 1.),
                Vec3::new(0.1, -0.3, 1.),
                Vec3::new(0.1, -0.3, -1.),
            ];
            let expected = directions
                .map(|d| trace_triangles::<false>(&triangles, &nodes, origin, d, 1000., false));
            assert_eq!(
                closest(&triangles, &nodes, origin, &directions, 1000.).map(bits),
                expected.map(bits)
            );
            for sign in [-1., 1.] {
                for row in -7..9 {
                    for column in -9..10 {
                        let directions = std::array::from_fn(|i| {
                            Vec3::new(
                                (4 * column + i as i32) as f32 * 0.037,
                                row as f32 * 0.09,
                                sign,
                            )
                            .normalize()
                        });
                        for max in [0.5, 1.5, 1000.] {
                            let expected = directions.map(|d| {
                                trace_triangles::<false>(&triangles, &nodes, origin, d, max, false)
                            });
                            assert_eq!(
                                closest(&triangles, &nodes, origin, &directions, max).map(bits),
                                expected.map(bits)
                            );
                            hits += expected.iter().flatten().count();
                            misses += expected.iter().filter(|h| h.is_none()).count();
                        }
                    }
                }
            }
        }
        assert!(hits > 100 && misses > 100);
    }
}
