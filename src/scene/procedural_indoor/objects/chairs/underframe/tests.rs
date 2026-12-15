use super::super::tests::vertical_intersections;
use super::*;
use crate::scene::procedural_indoor::objects::metalwork::silhouette;
use crate::scene::procedural_indoor::objects::{audit, build_object};
use std::collections::BTreeSet;

/// Find actual floor contacts on the rubber mesh, then ray-test the *other*
/// solids at each one. Floor bounds alone miss floating or offset legs.
fn check_feet(a: &Assembly, count: usize) {
    let mut feet = Vec::<Vec2>::new();
    let mut top = 0f32;
    for v in &a.parts[&(Surface::Rubber, "chair".into())].positions {
        let p = Vec3::from_array(*v);
        if p.y.abs() < 1e-6 && feet.iter().all(|q| q.distance(p.xz()) > 0.05) {
            feet.push(p.xz());
        }
        if p.y < 0.03 {
            top = top.max(p.y);
        }
    }
    assert_eq!(feet.len(), count);
    for foot in feet {
        // Use the centre of the sole's floor ring, irrespective of its taper.
        let points = a.parts[&(Surface::Rubber, "chair".into())]
            .positions
            .iter()
            .map(|v| Vec3::from_array(*v))
            .filter(|p| p.y.abs() < 1e-6 && p.xz().distance(foot) < 0.065)
            .fold((Vec2::splat(5.), Vec2::splat(-5.)), |(lo, hi), p| {
                (lo.min(p.xz()), hi.max(p.xz()))
            });
        let axis = (points.0 + points.1) * 0.5;
        let hits = vertical_intersections(
            a.parts
                .iter()
                .filter(|((s, _), _)| *s != Surface::Rubber)
                .map(|(_, g)| g),
            axis,
        );
        assert!(
            hits.len() >= 2 && hits[0] > 0. && hits[0] < top && hits[1] > top,
            "foot {axis} sole height {top}, frame {hits:?}"
        );
    }
}

#[test]
fn upper_cut_fits_actual_bearing_for_all_pan_depths_and_back_stays() {
    let mut coverage = BTreeSet::new();
    for seed in 0..192 {
        let mut o = audit::fixture(ObjectKind::Chair, seed);
        o.variant = 2 + seed as u32 % 3;
        let p = parameters_at(&o, INTRODUCED);
        let Some(stock) = p.underframe(&o, INTRODUCED) else {
            continue;
        };
        assert_eq!(stock, p.underframe(&o, INTRODUCED).unwrap());
        assert!(p.underframe(&o, INTRODUCED - 1).is_none());
        let formed = p.formed_seat.is_some();
        coverage.insert((p.base_style, formed));
        let lift = p.seat_height_m - UPRIGHT_SEAT_HEIGHT;
        for (pan, pad) in [
            (Vec2::new(0.35, 0.29), 0.075),
            (Vec2::new(0.56, 0.55), 0.024),
        ] {
            let mut a = Assembly::default();
            let underside = p.seat_height_m - pad - 0.023;
            base::build(&mut a, &o, &p, pan, underside, INTRODUCED, None);
            let expected = if formed {
                formed::carrier_underside(p.base_style) + lift
            } else {
                underside
            };
            let (lo, hi) = a.bounds();
            assert!(lo.y.abs() < 1e-6 && (hi.y - expected - 0.003).abs() < 1e-5);
            check_feet(&a, 4);
            if formed && p.base_style == 7 {
                for sign in [-1., 1.] {
                    let x = sign * pan.x * 0.43;
                    // Catch a rail terminating prematurely behind the crossbar.
                    let at = Vec2::new(x, pan.y * 0.35 + 0.004);
                    let hits = vertical_intersections(a.parts.values(), at);
                    assert!(hits
                        .last()
                        .is_some_and(|h| *h > 0.412 + lift && *h < 0.418 + lift));
                }
            }
        }
    }
    assert_eq!(coverage.len(), 4);
}

#[test]
fn actual_soles_meet_free_standing_frames_and_use_one_design_per_set() {
    let mut profiles = BTreeSet::new();
    let mut counts = [0usize; 3];
    for seed in 0..128 {
        for variant in [1, 10, 12] {
            let mut o = audit::fixture(ObjectKind::Chair, seed);
            o.variant = variant;
            o.finish_seed = Some(seed / 8);
            o.size = match variant {
                10 => Vec3::new(0.67, 0.98, 0.65),
                12 => Vec3::new(0.51, 0.94, 0.53),
                _ => Vec3::new(0.67, 1.20, 0.67),
            };
            let (support, n) = if variant == 1 {
                let p = parameters_at(&o, INTRODUCED);
                let Some(stock) = p.underframe(&o, INTRODUCED) else {
                    continue;
                };
                (stock.support, p.spoke_count as usize)
            } else {
                assert!(TeachingSeat::sample_at(&o, INTRODUCED - 1)
                    .underframe
                    .is_none());
                let fit = TeachingSeat::sample_at(&o, INTRODUCED);
                (fit.underframe.unwrap().support, 4)
            };
            let glide = match support {
                Support::Leveler { glide, .. } => {
                    counts[0] += 1;
                    glide
                }
                Support::Classroom { glide, tube } => {
                    counts[1 + usize::from(tube.cantilever)] += 1;
                    glide
                }
                _ => unreachable!(),
            };
            profiles.insert(format!("{:?}", glide.profile));
            let a = build_object(&o);
            audit::check(&o, &a).unwrap_or_else(|e| panic!("{seed}/{variant}: {e}"));
            check_feet(&a, n);
        }
    }
    assert_eq!(profiles.len(), 3);
    assert!(counts.iter().all(|&n| n > 6), "{counts:?}");
}

#[test]
fn ordered_standards_share_profiles_but_distinct_orders_diversify() {
    let mut lengths = BTreeSet::new();
    for lot in 0..48 {
        let mut a = audit::fixture(ObjectKind::Chair, lot);
        a.variant = 11;
        a.finish_seed = Some(lot);
        let mut b = a.clone();
        b.seed += 134;
        let p = TeachingSeat::sample_at(&a, INTRODUCED);
        let q = TeachingSeat::sample_at(&b, INTRODUCED);
        assert_eq!(p.underframe, q.underframe);
        let Support::Standard(fit) = p.underframe.unwrap().support else {
            panic!()
        };
        lengths.insert((fit.plate_m.z * 1000.).round() as i32);
        let installed = build_object(&a);
        audit::check(&a, &installed).unwrap();
        assert!(installed.bounds().0.y.abs() < 1e-6);
    }
    assert!(lengths.len() > 22);
}

#[test]
fn fixed_dimensions_still_allow_distinct_side_profiles_on_a_smaller_mesh_budget() {
    for style in [4, 7] {
        let mut baseline = BTreeSet::new();
        let mut current = BTreeSet::new();
        let mut total = [0; 2];
        let mut o = audit::fixture(ObjectKind::Chair, 0);
        o.variant = 3;
        let mut p = parameters_at(&o, INTRODUCED);
        p.base_style = style;
        p.formed_seat = None;
        let pan = Vec2::new(0.43, 0.42);
        for seed in 0..64 {
            o.seed = seed;
            o.finish_seed = None;
            for (i, population) in [&mut baseline, &mut current].into_iter().enumerate() {
                let mut a = Assembly::default();
                base::build(&mut a, &o, &p, pan, 0.39, INTRODUCED - 1 + i as u32, None);
                population.insert(silhouette(&a));
                total[i] += a.parts.values().map(|g| g.indices.len() / 3).sum::<usize>();
            }
        }
        eprintln!(
            "style {style}, distinct side silhouettes {}/{}, triangles {total:?}",
            baseline.len(),
            current.len()
        );
        assert_eq!(baseline.len(), 1);
        assert!(current.len() >= 40 && total[1] < total[0]);
    }
}
