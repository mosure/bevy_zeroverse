use super::{mould::Top, *};
use crate::scene::procedural_indoor::{
    clutter::beverages::test_geometry::{top_surface_at, triangles},
    objects::{audit, build_object, build_object_at_version, part_label},
};
use std::collections::BTreeSet;

#[test]
fn fitted_necks_seals_and_grips_clear_the_shoulder_at_size_extremes() {
    let mut designs = BTreeSet::new();
    let mut heights = BTreeSet::new();
    let sizes = [
        (52., 135.),
        (71., 135.),
        (60., 258.),
        (85., 181.),
        (75., 325.),
        (100., 230.),
    ];
    for seed in 0..960 {
        let mut o = audit::fixture(ObjectKind::WaterBottle, seed);
        let (d, h) = sizes[seed as usize % sizes.len()];
        o.size = Vec3::new(d, h, d) * 0.001;
        let h = o.size.y;
        let p = parameters(&o);
        let c = Closure::sample(&o, &p);
        let m = Mould::sample(&o, &p, &c);
        let path = m.profile(&p, h * p.heel_fraction);
        assert!(path.windows(2).all(|pair| pair[0].1 < pair[1].1));
        assert!(m.skirt_m - 1.25 * m.band_m > m.throat_m + 0.001);
        if c.tamper_band {
            assert!(matches!(m.top, Top::Sport | Top::Twist));
            assert!(p.empty || p.fill_fraction * h < m.skirt_m - 0.001);
        }
        if let Some(band) = m.label_band_m {
            assert!(band.x > h * p.heel_fraction && band.y > band.x + 0.01);
            assert!(band.y < m.shoulder_m - 0.001);
        }
        let a = build_object(&o);
        audit::check(&o, &a).unwrap_or_else(|e| panic!("seed {seed} {e}"));
        let (lo, hi) = a.bounds();
        assert!(
            lo.y.abs() < 1e-6 && (hi.y - h).abs() < 1e-5,
            "seed {seed} {hi:?}"
        );
        assert!(a
            .parts
            .keys()
            .all(|(_, l)| part_label(l) == o.kind.class_name()));
        let cap = &a.parts[&(Surface::Plastic, package_print::cap(&o).into())];
        // Account for the chord between two grip meridians. The skirt
        // must enclose the circular neck even at the deepest flute.
        let edge = cap
            .positions
            .iter()
            .map(|&p| Vec3::from(p))
            .filter(|v| v.y == m.skirt_m && v.xz().length_squared() > 0.)
            .map(|v| v.xz().length())
            .reduce(f32::min)
            .unwrap();
        assert!(
            edge * (PI / (4 * c.flutes) as f32).cos() > m.neck_m,
            "seed {seed}"
        );
        let (y, surface) = top_surface_at(&a, Vec2::new(0.0004, 0.00035)).unwrap();
        match m.top {
            Top::Loop => {
                assert_eq!(surface, Surface::Rubber);
                assert!((y - h).abs() < 0.001);
                let handle = m.carry.as_ref().unwrap();
                let radius = 0.009;
                let tube = &a.parts[&(Surface::Rubber, o.kind.class_name().into())];
                let axis = Quat::from_rotation_y(handle.yaw) * Vec3::X;
                // A separating line per projected triangle certifies that
                // the whole face clears an 18 mm cylindrical opening.
                for triangle in triangles(tube) {
                    let q = triangle.map(|v| Vec2::new(v.dot(axis), v.y - m.lid_m - 0.010));
                    let outward = (q[0] + q[1] + q[2]).normalize_or_zero();
                    assert!(
                        q.iter().all(|pt| pt.dot(outward) > radius),
                        "seed {seed}, {q:?}"
                    );
                }
                let mut feet = [0; 2];
                for &pos in &tube.positions {
                    let point = Vec3::from(pos);
                    let x = point.dot(axis);
                    if point.y < m.lid_m {
                        feet[usize::from(x > 0.)] += 1;
                        let rim = m.cap_m * 0.94 * (1. - c.grip_depth);
                        assert!(point.xz().length() < rim * (PI / (4 * c.flutes) as f32).cos());
                    }
                }
                assert!(feet.iter().all(|&count| count >= 8));
            }
            _ => {
                let expected = if m.top == Top::Button {
                    m.lid_m - 0.06 * (m.lid_m - m.skirt_m)
                } else {
                    h
                };
                assert_eq!(surface, Surface::Plastic);
                assert!((y - expected).abs() < 1e-6);
            }
        }
        designs.insert((m.shoulder as u8, m.top as u8));
        heights.insert((m.throat_m / h * 1000.).round() as u32);
    }
    assert_eq!(designs.len(), 4 * 5);
    assert!(heights.len() > 100);
}

#[test]
fn archived_bottles_retain_the_original_cap_and_loop_positions() {
    for seed in 0..64 {
        let o = audit::fixture(ObjectKind::WaterBottle, seed);
        let p = parameters(&o);
        let old = build_object_at_version(&o, None, FITTED - 1);
        let y = o.size.y * if p.style == 5 { 0.938 } else { 0.993 };
        let g = &old.parts[&(Surface::Plastic, package_print::cap(&o).into())];
        assert_eq!(g.positions.iter().map(|v| v[1]).reduce(f32::max), Some(y));
        assert_eq!(
            old.parts.keys().any(|(s, _)| *s == Surface::Rubber),
            p.style == 5
        );
    }
}

#[test]
fn bottle_outlines_vary_even_with_scale_and_finish_removed() {
    let mut groups: [Vec<_>; 3] = std::array::from_fn(|_| Vec::new());
    for seed in 0..96 {
        let mut o = audit::fixture(ObjectKind::WaterBottle, seed);
        let stock = match parameters(&o).style {
            0 | 1 => 0,
            2 => 1,
            _ => 2,
        };
        let mut mesh = build_object(&o);
        let (lo, hi) = mesh.bounds();
        o.size = Vec3::ONE;
        for g in mesh.parts.values_mut() {
            for pt in &mut g.positions {
                *pt = ((Vec3::from(*pt) - lo) / (hi - lo) - Vec3::new(0.5, 0., 0.5)).to_array();
            }
        }
        groups[stock].push(audit::descriptor(&o, &mesh));
    }
    for shapes in groups {
        assert!(shapes.len() >= 8);
        assert!(audit::representatives(&shapes, 0.03).len() * 10 >= 9 * shapes.len());
    }
}
