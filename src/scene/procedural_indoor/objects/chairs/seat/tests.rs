use super::super::tests::vertical_intersections;
use super::*;
use crate::scene::procedural_indoor::objects::audit;
use std::collections::BTreeSet;

#[test]
fn each_pad_engages_the_pan_without_moving_the_occupant_or_the_frame() {
    let mut cuts = BTreeSet::new();
    let mut swivel_spans = BTreeSet::new();
    for seed in 0..96 {
        let mut o = audit::fixture(ObjectKind::Chair, seed);
        o.variant = [0, 1, 2, 3, 4, 5, 9][seed as usize % 7];
        let mut p = parameters(&o);
        p.seat_surface = Surface::Fabric;
        let size = if seed % 2 == 0 {
            Vec2::new(0.34, 0.292)
        } else {
            Vec2::new(0.56, 0.55)
        };
        let padding = [0.024, 0.044, 0.075][(seed as usize / 2) % 3];
        let underside = p.seat_height_m - padding;
        p.front_bolster_fraction = if seed % 5 == 0 { 0.19 } else { 0.32 };
        p.waterfall_drop_m = 0.022;
        let mut bearing = None;
        for style in 0..3 {
            p.seat_style = style;
            let build_at = |version| {
                let mut a = Assembly::default();
                build(&mut a, &p, size, padding, o.seed, version);
                a
            };
            let old = build_at(FITTED - 1);
            let a = build_at(FITTED);
            let pan = &a.parts[&(Surface::Plastic, "chair".into())];
            let pad = &a.parts[&(Surface::Fabric, "chair".into())];
            let prev = &old.parts[&(Surface::Fabric, "chair".into())];
            assert_eq!(pad.positions, prev.positions);
            assert_eq!(pad.normals, prev.normals);
            assert_eq!(pad.indices, prev.indices);
            assert_ne!(pad.uvs, prev.uvs);
            cuts.insert(pad.uvs[0].map(f32::to_bits));
            // Upholstery style can change the nose, never the width that
            // carries the frame. Only swivel seats sample that width.
            let half_span = pan.positions.iter().map(|v| v[0]).reduce(f32::max).unwrap();
            assert_eq!(*bearing.get_or_insert(half_span), half_span);
            if p.base_style >= 4 {
                assert!((half_span - 0.465 * size.x).abs() < 1e-6);
            } else if style == 0 {
                assert!(swivel_spans.insert((half_span / size.x).to_bits()));
            }
            let f = size.y * p.front_bolster_fraction;
            let centers = if style == 2 {
                [0.5 * (f + 0.003), -0.5 * (size.y - f + 0.003)]
            } else {
                [0.; 2]
            };
            for center in centers {
                for dx in [-0.15, 0.15] {
                    let at = Vec2::new(size.x * dx, center - 0.015);
                    let anchors = vertical_intersections([pan], at);
                    let pad_y = vertical_intersections([pad], at);
                    assert_eq!((anchors.len(), pad_y.len()), (2, 2));
                    assert!((anchors[0] - (underside - 0.023)).abs() < 1e-6);
                    assert!(
                        pad_y[0] < anchors[1] && anchors[1] < pad_y[1],
                        "seed={seed}, {style}, {at:?}, {anchors:?} {pad_y:?}"
                    );
                }
            }
            // The front edge rolls down towards the pan on a waterfall pad.
            // Even at maximum drop the top of the cushion must be exposed.
            if style == 1 {
                for x in [0., 0.15, 0.31, 0.38, 0.41, 0.44] {
                    for z in [
                        -0.465, -0.455, -0.44, -0.425, -0.40, -0.36, 0.30, 0.36, 0.41, 0.445,
                    ] {
                        let at = size * Vec2::new(x, z);
                        let bottom = vertical_intersections([pan], at);
                        let top = vertical_intersections([pad], at);
                        if let (Some(a), Some(b)) = (bottom.last(), top.last()) {
                            assert!(a < b, "exposed plate {seed}, {at:?}, {a} >= {b}");
                        }
                    }
                }
            }
        }
    }
    assert!(cuts.len() >= 96);
    assert!(swivel_spans.len() >= 48);
}

#[test]
fn arm_carriers_land_in_the_rigid_pan_outside_the_cushion() {
    let mut o = audit::fixture(ObjectKind::Chair, 19);
    o.variant = 0;
    for seed in 0..24 {
        o.seed = seed;
        let mut p = parameters(&o);
        p.armrests = true;
        let pad = p.arm_pad(&o, FITTED).unwrap();
        for (width, length, thickness) in [(0.34, 0.33, 0.024), (0.56, 0.16, 0.075)] {
            p.arm_pad_length = length;
            let mut a = Assembly::default();
            let pan = build(
                &mut a,
                &p,
                Vec2::new(width, 0.292),
                thickness,
                o.seed,
                FITTED,
            )
            .unwrap();
            let plate = &a.parts[&(Surface::Plastic, "chair".into())];
            for support in 0..6 {
                p.arm_support = support;
                for side in [-1., 1.] {
                    let x = side * (0.5 * width + 0.037);
                    let mut frame = Assembly::default();
                    upper::arm_support(&mut frame, &p, x, Some(pad), Some(pan));
                    let post = 0.18 * length + pad.offset_z_m;
                    let anchors: &[f32] = match support {
                        0 | 2 => &[post],
                        1 | 4 => &[-length * 0.31, length * 0.31],
                        _ => &[0.],
                    };
                    for &z in anchors {
                        let at = Vec2::new(side * (pan.half_span - 0.007), z);
                        let joint = vertical_intersections(frame.parts.values(), at);
                        let shell = vertical_intersections([plate], at);
                        assert_eq!((joint.len(), shell.len()), (2, 2));
                        assert!(joint[0] < shell[1] && shell[0] < joint[1]);
                        // The two closed parts overlap at the bottom of the post.
                        let at = Vec2::new(x + 0.0001, z);
                        let y = vertical_intersections(frame.parts.values(), at);
                        assert!(
                            y.len() >= 4
                                && y[0] < y[1]
                                && y[1] < y[2]
                                && y[2] < y[3]
                                && (y[2] - y[1] - 0.002).abs() < 0.0001,
                            "{seed}/{support} {at:?} {y:?}"
                        );
                    }
                    for g in frame.parts.values() {
                        for &[x, y, _] in &g.positions {
                            if y > pan.bottom + 0.0161 {
                                assert!(
                                    x.abs() > 0.5 * width,
                                    "{seed}/{support} carrier crosses cushion at {x}, {y}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn narrow_executive_arm_hardware_stays_inside_its_reservation() {
    // Room 467037, chair 8. A nominal 14 mm flange extended 1.07 mm
    // outside this product even though the actual pad fitted.
    let mut o = audit::fixture(ObjectKind::Chair, 14_935_545_831_605_235_839);
    o.id = 8;
    o.variant = 9;
    o.finish_seed = Some(15_288_612_462_421_987_095);
    o.size = Vec3::new(0.49278936, 0.9951853, 0.52698463);
    let narrow = o.size.x;
    for (version, width, arms) in [
        (FITTED, narrow, true),
        (OCCUPIED_LOUNGE - 1, narrow, true),
        (OCCUPIED_LOUNGE, narrow, false),
        (OCCUPIED_LOUNGE, 0.55, true),
    ] {
        o.size.x = width;
        let p = parameters_at(&o, version);
        assert_eq!(p.armrests, arms);
        assert_eq!(view_supports(&o, version).1.is_some(), arms);
        let mut a = Assembly::default();
        super::super::build(&mut a, &o, version);
        let (low, high) = a.bounds();
        assert!(
            low.x >= -0.5 * width && high.x <= 0.5 * width,
            "{version} {width} {low} {high}"
        );
    }
}
