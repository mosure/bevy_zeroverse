use super::*;
use crate::scene::procedural_indoor::objects::audit;
use std::collections::BTreeMap;

#[test]
fn only_installed_rolling_chairs_report_seeded_caster_stock() {
    let mut counts = [0; 3];
    for seed in 0..1024 {
        let mut o = audit::fixture(ObjectKind::Chair, seed);
        o.variant = (seed % 13) as u32;
        let p = parameters(&o);
        let stock = p.caster_stock(&o, 446);
        assert_eq!(stock, p.caster_stock(&o, 446));
        assert!(p.caster_stock(&o, 445).is_none());
        let rolling = matches!(o.variant, 0 | 1 | 5 | 9) && p.base_style < 3 && p.casters;
        assert_eq!(stock.is_some(), rolling);
        if let Some(stock) = stock {
            counts[match stock {
                CasterStock::OpenTwin { .. } => 0,
                CasterStock::HoodedTwin { .. } => 1,
                CasterStock::ForkRoller { .. } => 2,
            }] += 1;
        }
    }
    assert!(counts.iter().all(|n| *n > 20), "{counts:?}");
}

#[test]
fn contact_patches_and_tyre_clearance_hold_through_a_full_swivel() {
    for seed in 0..32 {
        let set = CasterSet::sample(&mut stream(seed, 31));
        for stock in [
            CasterStock::OpenTwin {
                shoulder_fraction: 0.75,
            },
            CasterStock::HoodedTwin {
                half_angle_rad: 54_f32.to_radians(),
            },
            CasterStock::ForkRoller {
                width_fraction: 0.99,
                hub_fraction: 0.76,
                fork_finish: Surface::Metal,
            },
        ] {
            let mesh = set.mesh(stock, Surface::Metal);
            let floor_x: Vec<_> = mesh
                .tread
                .positions
                .iter()
                .filter(|p| p[1].abs() < 1e-6)
                .map(|p| {
                    assert!((p[2] + set.trail).abs() < 1e-6);
                    p[0]
                })
                .collect();
            let (inner, outer) = match stock {
                CasterStock::ForkRoller { width_fraction, .. } => {
                    let edge = set.tyre_width * width_fraction * 0.63;
                    (edge, edge)
                }
                _ => (
                    (set.track - set.tyre_width) * 0.5,
                    (set.track + 0.58 * set.tyre_width) * 0.5,
                ),
            };
            // Each continuous contact strip has vertices at both ends. Twin
            // tyres leave a real gap under the chair's central yoke.
            for x in [-outer, -inner, inner, outer] {
                assert!(
                    floor_x.iter().any(|p| (*p - x).abs() < 1e-6),
                    "{stock:?} {floor_x:?}"
                );
            }
            assert!(floor_x
                .iter()
                .all(|x| x.abs() >= inner - 1e-6 && x.abs() <= outer + 1e-6));
            assert!(mesh.carrier.positions.iter().all(|p| p[1] > 0.));
            let pin_tip: Vec<_> = mesh
                .carrier
                .positions
                .iter()
                .map(|p| Vec3::from(*p))
                .filter(|p| p.y >= set.mount_height() - 1e-6)
                .collect();
            assert!(!pin_tip.is_empty());
            let apothem = 0.43 * set.radius * (PI / 8.).cos();
            assert!(pin_tip
                .iter()
                .all(|p| p.xz().length() < apothem && p.y < set.mount_height() + 0.006));

            for step in 0..8 {
                let yaw = TAU * step as f32 / 8.;
                let origin = Vec3::new(0.19, 0., -0.13);
                let mut a = Assembly::default();
                mesh.install(&mut a, yaw, origin);
                audit::check(&audit::fixture(ObjectKind::Chair, seed), &a).unwrap();
                assert!(a.parts.contains_key(&(Surface::Metal, "chair".into())));
                assert!(a.parts.len() <= 3);
                assert!(a.parts.iter().all(|((_, label), g)| label == "chair"
                    && g.positions.iter().all(|p| {
                        let d = Vec3::from(*p) - origin;
                        d.y >= -1e-6 && d.xz().length() <= set.sweep_radius() + 1e-6
                    })));
            }
        }
    }
}

#[test]
fn moulded_hood_is_closed_outward_and_has_clearance_over_both_tyres() {
    for radius in [0.024, 0.036] {
        for angle in [35_f32.to_radians(), 54_f32.to_radians()] {
            let axle = Vec3::new(0., radius, -0.55 * radius);
            let tyre_edge = 0.8 * radius;
            let mut g = Geometry::default();
            hood(&mut g, axle, radius, tyre_edge + 0.0025, angle);
            let mut edges = BTreeMap::new();
            for ids in g.indices.as_chunks::<3>().0 {
                let p = ids.map(|i| Vec3::from(g.positions[i as usize]) - axle);
                let face = (p[1] - p[0]).cross(p[2] - p[0]).normalize();
                assert!(ids
                    .iter()
                    .all(|i| face.dot(Vec3::from(g.normals[*i as usize])) > 0.98));
                let mid = (p[0] + p[1] + p[2]) / 3.;
                // Downturned side skirts pass outside the wheel face.
                for q in p.into_iter().chain([mid]) {
                    assert!(q.x.abs() > tyre_edge + 0.0008 || q.yz().length() > radius + 0.0010);
                }
                let keys = p.map(|v| v.to_array().map(|x| (x * 1_000_000.).round() as i32));
                for k in 0..3 {
                    let (a, b) = (keys[k], keys[(k + 1) % 3]);
                    let (n, orient) = edges.entry((a.min(b), a.max(b))).or_insert((0i32, 0i32));
                    *n += 1;
                    *orient += if a < b { 1 } else { -1 };
                }
            }
            assert!(edges.values().all(|edge| *edge == (2, 0)));
        }
    }
}
