use super::*;
use crate::scene::procedural_indoor::{envelope::ray_triangle, layout::stream};

fn build(wall: &Partition, version: u32) -> Assembly {
    let mut a = Assembly::default();
    wall.build_with_finishes(3.2, &mut a, None, &Junctions::standalone(version), None);
    a
}

#[test]
fn spandrel_laminates_only_reassign_the_opaque_lower_panel() {
    use crate::scene::procedural_indoor::materials::{finish_slot, registered_finish};
    for axis in 0..2 {
        let mut wall = Partition::sample_frontage(
            &mut stream(4187, 5),
            axis,
            -1.7,
            (-3.7, 4.1),
            0.143,
            0.97,
            0.56,
        );
        let finish = |w: &Partition, seed, version| {
            Partition::spandrel_finish(version, seed, std::slice::from_ref(w), 3.2)
        };
        let mut lots = std::collections::BTreeSet::new();
        let mut applied = 0;
        for seed in 0..64 {
            assert!(finish(&wall, seed, 497).is_none());
            if let Some(label) = finish(&wall, seed, 498) {
                assert!(label.starts_with("wall#finish"));
                let slot = finish_slot(Surface::Plastic, &label).unwrap();
                assert!(registered_finish(Surface::Plastic, slot));
                lots.insert(slot);
                applied += 1;
            }
        }
        assert!((17..50).contains(&applied) && lots.len() >= 5);
        let label = (0..64).find_map(|seed| finish(&wall, seed, 498)).unwrap();
        let before = build(&wall, 498);
        let mut after = Assembly::default();
        wall.build_with_finishes(
            3.2,
            &mut after,
            None,
            &Junctions::standalone(498),
            Some(&label),
        );
        let low = &after.parts[&(Surface::Plastic, label)];
        let high = &after.parts[&(Surface::Paint, "wall".into())];
        let at_door = |p: &[f32; 3]| {
            let along = if axis == 0 { p[2] } else { p[0] };
            (along - wall.door_center).abs() <= wall.door_width * 0.5 + 1e-5
        };
        assert!(low
            .positions
            .iter()
            .all(|p| !at_door(p) && p[1] < wall.sill));
        // A doorway and the neighbouring glass have independent headers.
        assert!(high.positions.iter().all(|p| if at_door(p) {
            p[1] >= wall.door_height - 1e-5
        } else {
            p[1] > wall.sill + wall.glazing_height(3.2)
        }));
        let triangles = |a: &Assembly| {
            let mut ts = Vec::new();
            for part in a.parts.values() {
                for tri in part.indices.as_chunks::<3>().0 {
                    ts.push(tri.map(|i| part.positions[i as usize].map(f32::to_bits)));
                }
            }
            ts.sort_unstable();
            ts
        };
        assert_eq!(triangles(&before), triangles(&after));
        for (key, g) in &before.parts {
            if key.0 != Surface::Paint {
                assert_eq!(g.positions, after.parts[key].positions);
                assert_eq!(g.indices, after.parts[key].indices);
            }
        }
        for (sill, fraction) in [(0.94, 0.), (0.94, 0.001), (0.12, 0.74)] {
            wall.sill = sill;
            wall.glazing_fraction = fraction;
            assert!((0..64).all(|seed| finish(&wall, seed, 498).is_none()));
        }
    }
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
