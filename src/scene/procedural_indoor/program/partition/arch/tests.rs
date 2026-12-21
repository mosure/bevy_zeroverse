use super::*;
use crate::scene::procedural_indoor::{
    envelope::ray_triangle, objects::Assembly, program::PartitionAccess,
};
use std::collections::BTreeSet;

fn opening(seed: u64) -> Partition {
    let mut rng = stream(seed, 9);
    let mut w =
        Partition::sample_frontage(&mut rng, seed as usize % 2, 1.4, (-5., 5.), 0.138, 0.92, 0.);
    w.access = PartitionAccess::OpenPassage;
    w.door_center = -0.3;
    w.door_width = rng.random_range(1.1..3.6);
    w.arch_rise = rng.random_range(0.30..0.65);
    w.door_height = 2.05 + w.arch_rise;
    w
}

fn surface(a: &Assembly, start: Vec3, ray: Vec3) -> Option<(f32, &str)> {
    a.parts
        .iter()
        .filter_map(|((_, tag), m)| {
            let distance = m
                .indices
                .as_chunks::<3>()
                .0
                .iter()
                .filter_map(|tri| {
                    ray_triangle(start, ray, tri.map(|i| m.positions[i as usize].into()))
                })
                .min_by(f32::total_cmp)?;
            Some((distance, tag.split('#').next().unwrap()))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
}

#[test]
fn curvature_meets_the_jamb_without_a_slot_or_hidden_end_caps() {
    let mut styles = BTreeSet::new();
    let mut lining_depths = BTreeSet::new();
    let mut stock_widths = BTreeSet::new();
    let mut missing = 0;
    for seed in 0..48 {
        let w = opening(seed);
        let glass = InteriorGlazing::sample(seed);
        let arch = Arch::fitted(&w, Some(&glass));
        let normal = if w.axis == 0 { Vec3::X } else { Vec3::Z };
        let mut previous = Assembly::default();
        let mut next = Assembly::default();
        crate::scene::procedural_indoor::envelope::construction::arched_portal(
            &w,
            3.1,
            &mut previous,
        );
        arch.build(&w, 3.1, &mut next);
        if let Some(l) = arch.lining {
            styles.insert(format!("{:?}", l.finish));
            lining_depths.insert((l.projection * 1000.).round() as i32);
            stock_widths.insert(((arch.outer.x - arch.inner.x) * 1000.).round() as i32);
        } else {
            styles.insert("unlined".into());
        }
        for sign in [-1., 1.] {
            let slot = w.position(
                w.door_center + sign * (w.door_width * 0.5 + 0.004),
                arch.spring - 0.013,
            );
            for side in [normal, -normal] {
                missing += usize::from(surface(&previous, slot - side, side).is_none());
                let (distance, tag) = surface(&next, slot - side, side).unwrap();
                let expected_depth = w.thickness * 0.5 + arch.lining.map_or(0., |l| l.projection);
                assert!((distance - (1. - expected_depth)).abs() < 0.00002);
                assert_eq!(
                    tag,
                    if arch.lining.is_some() {
                        "door_frame"
                    } else {
                        "wall"
                    }
                );
            }
        }
        let count = |a: &Assembly| a.parts.values().map(|m| m.indices.len() / 3).sum::<usize>();
        assert!(count(&next) * 5 < count(&previous));
        for mesh in next.parts.values() {
            for tri in mesh.indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|i| Vec3::from(mesh.positions[i as usize]));
                let [u, v, w] = tri.map(|i| Vec2::from(mesh.uvs[i as usize]));
                let n = (b - a).cross(c - a);
                assert!((v - u).perp_dot(w - u).abs() > 1e-9);
                for &i in tri {
                    let normal = Vec3::from(mesh.normals[i as usize]);
                    assert!(normal.is_normalized() && normal.dot(n) > 0.);
                }
            }
        }
    }
    eprintln!("reproduced {missing} open joints on 48 earlier arches; installed {styles:?}");
    assert!(missing > 150);
    assert!(styles.len() >= 3 && lining_depths.len() >= 7 && stock_widths.len() >= 7);
}

#[test]
fn sightlines_use_the_visible_curve_and_inside_return_from_either_side() {
    let mut rays = [0; 3];
    for seed in 0..10 {
        let w = opening(seed);
        let glass = InteriorGlazing::sample(seed);
        let arch = Arch::fitted(&w, Some(&glass));
        let normal = if w.axis == 0 { Vec3::X } else { Vec3::Z };
        let mut a = Assembly::default();
        arch.build(&w, 3.1, &mut a);
        let mut pieces = vec![];
        arch.optical_parts(&w, 3.1, |center, size, cut, tag| {
            pieces.push((center, size * 0.5, cut, tag))
        });
        assert!(pieces.len() <= 2);
        let mut rng = stream(seed, 11);
        for side in [-1., 1.] {
            let along = Vec3::Y.cross(normal);
            for _ in 0..120 {
                let dir = (side * normal
                    + rng.random_range(-0.75..0.75) * along
                    + rng.random_range(-0.7..0.7) * Vec3::Y)
                    .normalize();
                let angle: f32 = rng.random_range(0.0..std::f32::consts::PI);
                let (s, c) = angle.sin_cos();
                let target = w.position(
                    w.door_center + c * arch.inner.x,
                    arch.spring + s * arch.inner.y + rng.random_range(-0.12..0.10),
                );
                let from = target - dir;
                let visible = surface(&a, from, dir);
                let proxy = pieces
                    .iter()
                    .filter_map(|&(center, half, cut, label)| {
                        let eye = from - center;
                        let bounds =
                            crate::scene::procedural_indoor::cameras::coverage::box_interval(
                                eye, dir, half,
                            )?;
                        Some((cut.first_surface(eye, dir, bounds)?, label))
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0));
                let msg =
                    || format!("seed {seed}, {from:?} along {dir:?}: {visible:?} vs {proxy:?}");
                assert_eq!(visible.map(|p| p.1), proxy.map(|p| p.1), "{}", msg());
                if let Some((distance, label)) = visible {
                    assert!((distance - proxy.unwrap().0).abs() < 0.00015, "{}", msg());
                    rays[usize::from(label == "wall")] += 1;
                } else {
                    rays[2] += 1;
                }
            }
        }
    }
    assert!(rays.into_iter().all(|n| n > 50), "{rays:?}");
}
