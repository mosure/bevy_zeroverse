use super::*;
use crate::scene::procedural_indoor::{envelope::ray_triangle, materials};

#[test]
fn courtyard_gaps_do_not_bias_the_next_feasible_edge() {
    let mut count = [0; 4];
    for seed in 0..4096 {
        let mut r = stream(seed, u64::from_le_bytes(*b"SunStrip"));
        let order = installation_order(&mut r);
        let side = order.into_iter().find(|&s| s != 1).unwrap();
        count[side] += 1;
    }
    assert_eq!(count[1], 0);
    assert!(
        [0, 2, 3]
            .into_iter()
            .all(|i| (1190..1540).contains(&count[i])),
        "{count:?}"
    );
}

#[test]
fn courtyard_sunshades_require_real_support_a_clear_sweep_and_light_between_blades() {
    let mut finishes = [0; 2];
    let mut tilt = [0; 3];
    let mut peak = 0;
    let mut max_error = 0_f32;
    let mut views = Vec::new();
    for seed in 0..256 {
        let mut s =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
                .unwrap();
        let Some(cover @ Overhead::Louvers(l)) = Overhead::for_scene(&s) else {
            continue;
        };
        let r = s.envelope.as_ref().unwrap().courtyard.unwrap();
        let size = s.room_size;
        let axis = l.along;
        let front = axis.perp();
        let origin = l.origin.xz();
        finishes[usize::from(l.timber)] += 1;
        tilt[if l.tilt > 0. {
            0
        } else if l.tilt < 0. {
            1
        } else {
            2
        }] += 1;
        assert!(l.arms.count >= 2 && l.arms.step < 2.06);
        assert!((3..=8).contains(&l.blade_count()));
        let slat = l.tilt.cos() * l.chord + l.tilt.sin().abs() * l.gauge;
        assert!(l.blades.step - slat > 0.06);
        for x in l.arms.centers() {
            let anchor = origin + axis * x - front * l.back;
            assert!(anchor.abs().cmplt(size.xz() * 0.5 - 0.09).all());
            assert!(!r.overlaps(anchor - 0.09, anchor + 0.09));
            assert!(r.contains(origin + axis * x + front * l.reach));
        }
        for o in &s.objects {
            let (lo, hi) = o.bounds();
            if o.neighbor || hi.y < l.origin.y - 0.10 {
                continue;
            }
            let p = origin - 0.5 * l.width * axis - l.back * front;
            let q = origin + 0.5 * l.width * axis + l.reach * front;
            assert!(
                lo.xz().cmpgt(p.max(q) + 0.10).any() || hi.xz().cmplt(p.min(q) - 0.10).any(),
                "{seed} {o:?}"
            );
        }
        let mut a = Assembly::default();
        cover.build(&mut a);
        let mut tris = Vec::new();
        for ((m, label), g) in &a.parts {
            assert!(materials::registered_finish(
                *m,
                materials::finish_slot(*m, label).unwrap()
            ));
            for &p in &g.positions {
                let v = Vec3::from(p);
                assert!(
                    v.is_finite()
                        && v.y >= l.origin.y - SEAT - 0.0001
                        && v.xz().abs().cmplt(size.xz() * 0.5).all()
                );
            }
            for &tri in g.indices.as_chunks::<3>().0 {
                let points = tri.map(|i| Vec3::from(g.positions[i as usize]));
                let [a, b, c] = points;
                assert!(
                    (b - a)
                        .cross(c - a)
                        .dot(Vec3::from(g.normals[tri[0] as usize]))
                        > 1e-6
                );
                tris.push(points);
            }
        }
        assert_eq!(tris.len(), 12 * (l.arms.count + l.blades.count));
        peak = peak.max(tris.len());
        let blades = l.blades.count as f32 * slat;
        let projected = l.width * blades + (l.reach - blades) * l.arm_width * l.arms.count as f32;
        let measured = l.shadow_area(Vec2::ZERO, r.min, r.max);
        assert!((projected - measured).abs() < 0.0001);
        assert!(measured < 0.36 * r.open_area_m2());
        let sun = Vec3::Y;
        let covered = r.daylight_factors(size, sun, Some(&cover));
        let clear = r.daylight_factors(size, sun, None);
        assert!(covered.cmplt(clear).all() && covered.cmpgt(Vec2::ZERO).all());
        if views.len() < 9 {
            views.push(seed);
            for slope in [
                Vec2::new(0.45, -0.33),
                Vec2::new(-0.47, 1.3),
                Vec2::new(1.32, 0.66),
            ] {
                max_error = max_error.max(against_mesh(l, r, size, slope, &tris));
            }
        }
        s.generator_version = OPEN_EDGE_VERSION - 1;
        assert!(Overhead::for_scene(&s).is_none());
    }
    eprintln!("courtyard louver finishes {finishes:?} tilt {tilt:?} peak {peak} seed panel {views:?}, max metering error {max_error:.5}");
    assert!(finishes.into_iter().all(|n| n > 8) && tilt.into_iter().all(|n| n > 4));
    assert!(peak <= 204 && max_error < 0.012);
}

/// Compare the analytical strip meter to a deterministic set of rays through
/// the finished mesh. Sample uniformly over just the lit part of the opening.
fn against_mesh(l: Louvers, r: CourtyardRoof, size: Vec3, slope: Vec2, tris: &[[Vec3; 3]]) -> f32 {
    let lower = slope * (size.y - 0.75);
    let upper = slope * (l.origin.y - 0.75);
    let lo = (r.min - lower.min(upper)).max(-size.xz() * 0.5);
    let hi = (r.max - lower.max(upper)).min(size.xz() * 0.5);
    let ray = slope.extend(1.).xzy();
    let expected = l.shadow_area(slope, lo, hi);
    if hi.cmple(lo).any() {
        assert_eq!(expected, 0.);
        return 0.;
    }
    const N: usize = 2584;
    let mut hit = 0;
    for i in 0..N {
        let uv = (Vec2::new(i as f32, ((i * 1597) % N) as f32) + 0.5) / N as f32;
        let p = (lo + (hi - lo) * uv).extend(0.75).xzy();
        hit += usize::from(tris.iter().any(|&t| ray_triangle(p, ray, t).is_some()));
    }
    let actual = (hi - lo).element_product() * hit as f32 / N as f32;
    (expected - actual).abs() / size.xz().element_product()
}
