use super::*;
use crate::scene::procedural_indoor::{materials, objects::audit};
use std::collections::BTreeMap;

#[test]
fn entrance_mat_facing_and_ramp_close_one_shell_with_metric_uv_and_correct_semantics() {
    for seed in 0..12 {
        for stock in Stock::ALL {
            let mut mat = audit::fixture(ObjectKind::Rug, seed);
            mat.variant = stock as u32;
            for size in [Vec3::new(0.68, 0.004, 0.53), Vec3::new(2.65, 0.012, 2.15)] {
                mat.size = size;
                let mat_program = parameters(&mat).unwrap();
                let mut a = Assembly::default();
                super::super::build(&mut a, &mat, VERSION);
                let stats = audit::check(&mat, &a).unwrap();
                assert_eq!((stats.batches, stats.triangles), (2, 44));
                assert!(stats.max_envelope_overrun_m < 0.000001);
                assert_eq!(audit::program(&mat), serde_json::json!(mat_program));
                let mut edges = BTreeMap::new();
                let mut top_area = 0.;
                for ((surface, label), g) in &a.parts {
                    let facing = label == stock.label();
                    if facing {
                        assert_eq!(
                            materials::finish_slot(*surface, label),
                            Some(stock.finish().1)
                        );
                    }
                    for tri in g.indices.as_chunks::<3>().0 {
                        let points = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
                        let uv = tri.map(|i| Vec2::from_array(g.uvs[i as usize]));
                        let normal = (points[1] - points[0]).cross(points[2] - points[0]);
                        let signed_area = (uv[1] - uv[0]).perp_dot(uv[2] - uv[0]);
                        assert!(signed_area.abs() > 1e-10);
                        assert!(normal.dot(Vec3::from_array(g.normals[tri[0] as usize])) > 0.);
                        if normal.y > 0. {
                            top_area += normal.y * 0.5;
                        }
                        if facing {
                            for (p, uv) in points.iter().zip(uv) {
                                assert_eq!(p.xz(), uv);
                                assert_eq!(p.y, size.y);
                            }
                        }
                        for i in 0..3 {
                            let a = points[i].to_array().map(f32::to_bits);
                            let b = points[(i + 1) % 3].to_array().map(f32::to_bits);
                            let edge = edges.entry((a.min(b), a.max(b))).or_insert((0u32, 0i32));
                            edge.0 += 1;
                            edge.1 += if a < b { 1 } else { -1 };
                        }
                    }
                }
                assert!(edges.values().all(|&e| e == (2, 0)));
                let expected = size.x * size.z - 2. * mat_program.corner_clip_m.powi(2);
                assert!((top_area - expected).abs() < 0.00001);
            }
        }
    }
}
