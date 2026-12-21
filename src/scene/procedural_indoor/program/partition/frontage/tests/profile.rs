use super::*;
use crate::scene::procedural_indoor::{cameras::coverage::box_interval, geometry::Geometry};

#[test]
fn sloping_bars_match_rays_at_crest_shoulder_edge_and_ends() {
    let mut shoulder = 0;
    let mut clipped = 0;
    for seed in 0..24 {
        let wall = sample(seed);
        let mut rng = stream(seed, 41);
        for vertical in [true, false] {
            let normal = Vec3::AXES[wall.axis * 2];
            let across = if vertical {
                Vec3::AXES[2 - wall.axis * 2]
            } else {
                Vec3::Y
            };
            let along = across.cross(normal);
            let stock = across * rng.random_range(0.012..0.073)
                + normal * rng.random_range(0.05..0.2)
                + along.abs() * rng.random_range(0.22..2.7);
            let fraction = if seed < 2 {
                1e-9
            } else {
                rng.random_range(0.15..0.55)
            };
            let section = Bead::fit(
                &wall,
                vertical,
                stock,
                fraction,
                rng.random_range(0.002..0.008),
            );
            let size = section.size(stock);
            let half = size * 0.5;
            let mut g = Geometry::default();
            section.build(&mut g, Vec3::ZERO, size, Vec2::new(0.2, 0.8));
            assert_eq!((g.positions.len(), g.indices.len() / 3), (48, 28));
            let tris = g.indices.as_chunks::<3>().0;
            for tri in tris {
                let [a, b, c] = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
                let face = (b - a).cross(c - a).normalize();
                assert!(face.dot(a) > 0.);
                for &index in tri {
                    let n = Vec3::from_array(g.normals[index as usize]);
                    assert!(n.is_normalized() && face.dot(n) > 0.88);
                }
            }
            for (xyz, uv) in g.positions[..32]
                .as_chunks::<2>()
                .0
                .iter()
                .zip(g.uvs[..32].as_chunks::<2>().0)
            {
                let edge = Vec3::from_array(xyz[1]) - Vec3::from_array(xyz[0]);
                let ds = Vec2::from_array(uv[0]) - Vec2::from_array(uv[1]);
                assert!((ds - Vec2::Y * edge.dot(along)).length() < 1e-6);
            }
            for sign in [-1., 1.] {
                for k in 0..100 {
                    let ray = (normal * sign
                        + across * rng.random_range(-0.55..0.55)
                        + along * rng.random_range(-0.6..0.6))
                    .normalize();
                    let at = across * half.dot(across) * rng.random_range(-1.16..1.16)
                        - normal * half.dot(normal) * sign
                        + along
                            * half.dot(along.abs())
                            * if k < 50 {
                                0.1
                            } else {
                                rng.random_range(0.99..1.04)
                            };
                    let eye = at - ray * 0.65;
                    let box_hit = box_interval(eye, ray, half);
                    let actual =
                        box_hit.and_then(|slab| section.first_surface(eye, ray, half, slab));
                    let mesh = tris
                        .iter()
                        .filter_map(|tri| {
                            ray_triangle(eye, ray, tri.map(|i| g.positions[i as usize].into()))
                        })
                        .min_by(f32::total_cmp);
                    match (actual, mesh) {
                        (Some(a), Some(b)) => {
                            assert!((a - b).abs() < 3e-5, "{seed} {a} {b}");
                            shoulder += usize::from(a > box_hit.unwrap().0 + 0.0001);
                        }
                        (None, None) => clipped += usize::from(box_hit.is_some()),
                        _ => panic!("{seed} {eye:?} {ray:?} {actual:?} {mesh:?}"),
                    }
                }
            }
        }
    }
    assert!(shoulder > 1500 && clipped > 30, "{shoulder} {clipped}");
}
