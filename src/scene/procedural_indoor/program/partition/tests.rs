use super::*;
use crate::scene::procedural_indoor::{envelope::ray_triangle, layout::stream};

fn build(wall: &Partition, version: u32) -> Assembly {
    let mut a = Assembly::default();
    wall.build_with_finishes(3.2, &mut a, None, version);
    a
}

#[test]
fn opaque_piers_have_an_unbroken_face_at_the_unused_sill_on_both_sides() {
    for axis in 0..2 {
        let n = if axis == 0 { Vec3::X } else { Vec3::Z };
        for sill in [0.55, 0.9, 1.37] {
            let mut wall = Partition::sample_frontage(
                &mut stream(90114, 5),
                axis,
                -1.7,
                (-3.7, 4.1),
                0.132,
                sill,
                0.,
            );
            let old = build(&wall, 495);
            let key = (Surface::Paint, "wall".to_owned());
            for fraction in [0., 0.001] {
                wall.glazing_fraction = fraction;
                let current = build(&wall, 496);
                let g = &current.parts[&key];
                assert!(g.indices.len() < old.parts[&key].indices.len());
                for (lo, hi) in wall.panel_spans() {
                    for side in [-1., 1.] {
                        let ray = -side * n;
                        for dy in [-0.01, -0.002, -0.0005, 0., 0.0005, 0.002, 0.01] {
                            let origin = wall.position(lo + 0.31 * (hi - lo), sill + dy) - ray;
                            let hit = g
                                .indices
                                .as_chunks::<3>()
                                .0
                                .iter()
                                .filter_map(|tri| {
                                    let p = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
                                    ray_triangle(origin, ray, p).map(|d| (d, tri))
                                })
                                .min_by(|a, b| a.0.total_cmp(&b.0))
                                .unwrap();
                            assert!((hit.0 - (1. - wall.thickness * 0.5)).abs() < 2e-5);
                            for &i in hit.1 {
                                assert!(Vec3::from_array(g.normals[i as usize]).dot(-ray) > 0.9999);
                            }
                        }
                    }
                }
            }
            wall.glazing_fraction = 0.57;
            let before = build(&wall, 495);
            let after = build(&wall, 496);
            assert!(before
                .parts
                .keys()
                .any(|(s, _)| *s == Surface::GlassInterior));
            assert_eq!(before.parts.len(), after.parts.len());
            for (key, g) in &before.parts {
                let h = &after.parts[key];
                assert_eq!(g.positions, h.positions);
                assert_eq!(g.normals, h.normals);
                assert_eq!(g.uvs, h.uvs);
                assert_eq!(g.indices, h.indices);
            }
        }
    }
}
