use super::*;
use crate::scene::procedural_indoor::objects::{audit, metalwork::vertical_intersections};
use std::collections::BTreeSet;

#[test]
fn sled_glides_carry_the_straight_run_and_both_uprights_reach_the_seat() {
    let mut sizes = BTreeSet::new();
    let mut old_gaps = 0;
    for version in [FITTED, bevy_zeroverse_capture::GENERATOR_VERSION] {
        let mut measured = 0;
        for seed in 0..320 {
            let mut o = audit::fixture(ObjectKind::Chair, seed);
            o.variant = 6;
            for (width, height) in [(0.48, 0.37), (0.67, 0.845)] {
                o.size = Vec3::new(width, height, width);
                let p = parameters_at(&o, version);
                if p.base != 2 {
                    continue;
                }
                let fit = Sled::fit(&p, width * p.radius_fraction, o.seed, None);
                sizes.insert((fit.tube.to_bits(), fit.length.to_bits(), fit.sole.to_bits()));
                let mut a = Assembly::default();
                super::super::build(&mut a, &o, version);
                let frame = &a.parts[&(p.frame, "chair".into())];
                let pads = &a.parts[&(Surface::Rubber, "chair".into())];
                let seat = &a.parts[&(p.cover, "chair".into())];
                for side in [-1., 1.] {
                    let x = fit.half_span * side;
                    for end in [-1., 1.] {
                        for dz in [-0.37, 0., 0.37] {
                            let at = Vec2::new(x + 0.00015, fit.glide_z * end + dz * fit.length);
                            let base = vertical_intersections([pads], at);
                            let rail = vertical_intersections([frame], at);
                            assert_eq!(base.len(), 2);
                            assert!(
                                base[0].abs() < 1e-6 && base[1] > rail[0] && base[1] < rail[1],
                                "{seed} at {at:?}: {base:?} {rail:?}"
                            );
                        }
                        let at = Vec2::new(x, fit.path[0].z * end);
                        let cap = *vertical_intersections([frame], at).last().unwrap();
                        let seat = vertical_intersections([seat], at);
                        assert!(
                            seat[0] < cap && cap < seat[1],
                            "{seed} {at:?}: {cap} {seat:?}"
                        );
                    }
                }
                for tri in frame.indices.as_chunks::<3>().0 {
                    let [a, b, c] = tri.map(|i| Vec3::from(frame.positions[i as usize]));
                    let n: Vec3 = tri
                        .iter()
                        .map(|&i| Vec3::from(frame.normals[i as usize]))
                        .sum();
                    assert!((b - a).cross(c - a).dot(n) > 0., "{seed}: {a} {b} {c}");
                }
                let bar = p.support_at(&o, version);
                let z = -bar.rail_depth_m;
                let mid = vertical_intersections([frame], Vec2::new(0., z));
                assert!((mid.last().unwrap() - bar.rail_top_m).abs() < 0.0002);
                measured += 1;
                if version != FITTED {
                    continue;
                }
                let mut prior = Assembly::default();
                super::super::build(&mut prior, &o, FITTED - 1);
                let bottom = prior.parts[&(p.frame, "chair".into())]
                    .positions
                    .iter()
                    .map(|v| v[1])
                    .reduce(f32::min)
                    .unwrap();
                old_gaps += usize::from(bottom > 0.01201);
            }
        }
        assert!(measured > 90);
    }
    assert!(sizes.len() > 80 && old_gaps > 90);
}
