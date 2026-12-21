use super::*;
use crate::scene::procedural_indoor::{
    architecture::details::FinishParameters, envelope::ray_triangle,
};

#[cfg(not(target_arch = "wasm32"))]
mod optical;
mod profile;

fn sample(seed: u64) -> Partition {
    let mut wall = Partition::sample_frontage(
        &mut stream(seed, 5),
        seed as usize % 2,
        -1.7,
        (-4.25, 5.09),
        0.141,
        0.94,
        0.66,
    );
    wall.door_center = 0.21;
    wall.door_width = 1.28;
    wall.door_height = 2.18;
    wall
}

#[test]
fn lights_and_joinery_tile_the_opening_exactly_and_keep_varied_clear_widths() {
    let mut counts = [0; 3];
    let mut panes = 0;
    for seed in 0..256 {
        let mut wall = sample(seed);
        let glazing = InteriorGlazing::sample(seed);
        wall.transom_fraction = (seed % 3 != 0).then_some(0.68);
        for span in wall.panel_spans() {
            let band = Band::fit(
                &wall,
                span,
                3.2,
                Some(&glazing),
                &Junctions::standalone(INTRODUCED),
            );
            let expected = Rect::new(
                span.0,
                wall.sill - band.frame * 0.5,
                span.1,
                wall.sill + wall.glazing_height(3.2) + band.frame * 0.5,
            );
            let mut rects = Vec::new();
            let mut widths = Vec::new();
            let mut area = 0.;
            band.parts(|kind, rect| {
                assert!(rect.size().min_element() > 0.004);
                assert!(
                    expected.inflate(1e-5).contains(rect.min)
                        && expected.inflate(1e-5).contains(rect.max)
                );
                for &prev in &rects {
                    let overlap = rect.intersect(prev);
                    assert!(
                        overlap.size().min_element() < 2e-6,
                        "{seed} {rect:?} {prev:?}"
                    );
                }
                let glass = matches!(kind, Member::Pane);
                if glass {
                    widths.push(rect.width());
                    assert!(rect.width() > 0.16);
                    panes += 1;
                }
                // A plate cannot cross a mullion or fall on a rail.
                assert_eq!(
                    band.supports(Rect::from_center_size(rect.center(), rect.size() * 0.5)),
                    glass
                );
                assert!(!band.supports(Rect::from_center_size(
                    Vec2::new(rect.min.x, rect.center().y),
                    Vec2::splat(0.01)
                )));
                area += rect.width() * rect.height();
                rects.push(rect);
            });
            assert!((area - expected.width() * expected.height()).abs() < 1e-5);
            assert_eq!(
                widths.len(),
                band.columns * (1 + usize::from(band.cross.is_some()))
            );
            let min = widths.iter().copied().fold(f32::INFINITY, f32::min);
            let max = widths.iter().copied().fold(0., f32::max);
            if band.offset == 0. {
                assert!(max - min < 1e-5);
                counts[0] += 1;
            } else if max - min > 0.05 {
                counts[1 + usize::from(band.staggered)] += 1;
            }
            let replay = Band::fit(
                &wall,
                span,
                3.2,
                Some(&glazing),
                &Junctions::standalone(INTRODUCED),
            );
            let mut repeated = Vec::new();
            replay.parts(|_, r| repeated.push(r));
            assert_eq!(rects, repeated);
        }
    }
    eprintln!("fitted panes={panes}, regular and >50 mm graded/staggered runs={counts:?}");
    assert!(counts.iter().all(|&n| n > 72));
}

fn mesh(w: &Partition, f: &FinishParameters, version: u32) -> Assembly {
    let mut a = Assembly::default();
    w.build_with_finishes(3.2, &mut a, Some(f), &Junctions::standalone(version), None);
    a
}

fn first(a: &Assembly, center: Vec3, side: Vec3) -> Option<(Surface, f32)> {
    a.parts
        .iter()
        .filter_map(|((surface, _), g)| {
            g.indices
                .as_chunks::<3>()
                .0
                .iter()
                .filter_map(|tri| {
                    let p = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
                    ray_triangle(center + side, -side, p)
                })
                .min_by(f32::total_cmp)
                .map(|t| (*surface, t))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

#[test]
fn both_jambs_and_heads_close_at_the_side_walls_but_leave_the_passage_open() {
    for seed in 0..2 {
        let mut wall = sample(seed);
        let f = FinishParameters::sample(seed);
        let n = if wall.axis == 0 { Vec3::X } else { Vec3::Z };
        for (rise, fraction) in [(0., 0.), (0., 0.74), (0.33, 0.61)] {
            wall.arch_rise = rise;
            wall.glazing_fraction = fraction;
            let old = mesh(&wall, &f, INTRODUCED - 1);
            let new = mesh(&wall, &f, INTRODUCED);
            assert_eq!(old.parts.len(), new.parts.len());
            for side in [n, -n] {
                assert!(first(&new, wall.position(wall.door_center, 1.3), side).is_none());
                for sign in [-1., 1.] {
                    let x = wall.door_center + sign * wall.door_width * 0.5;
                    for (offset, y, material) in [
                        (0.0195, 1.3, Surface::Rubber),
                        (0.011, 2.74, Surface::Paint),
                    ] {
                        let p = wall.position(x + sign * offset, y);
                        assert!(first(&old, p, side).is_none());
                        let (hit, depth) = first(&new, p, side).unwrap();
                        assert_eq!(hit, material);
                        assert!((0.92..0.97).contains(&depth));
                    }
                }
            }
        }
    }
}

#[test]
fn glass_and_transoms_reach_the_frame_and_leave_no_sheet_behind_the_posts() {
    for seed in 0..8 {
        let mut wall = sample(seed);
        wall.mullion_pitch = 1.16;
        wall.transom_fraction = Some(0.56);
        let f = FinishParameters::sample(seed);
        let g = f.interior_glazing.as_ref().unwrap();
        let mut a = Assembly::default();
        let span = wall.panel_spans()[0];
        let band = Band::fit(
            &wall,
            span,
            3.2,
            Some(g),
            &Junctions::standalone(INTRODUCED),
        );
        band.build(&wall, &mut a, Some(g), "window");
        let old = mesh(&wall, &f, INTRODUCED - 1);
        let n = if wall.axis == 0 { Vec3::X } else { Vec3::Z };
        let cross = band.cross.unwrap().element_sum() * 0.5;
        let pitch = (span.1 - span.0) / band.columns as f32;
        let glass = &a.parts[&(Surface::GlassInterior, "window".into())];
        let mut panes = 0;
        band.parts(|member, _| {
            if matches!(member, Member::Pane) {
                panes += 1;
            }
        });
        assert_eq!(glass.indices.len(), panes * 36);
        for side in [n, -n] {
            let foot = wall.position(span.0 + 0.4 * pitch, band.clear.min.y + 0.001);
            assert!(first(&old, foot, side).is_none());
            let (surface, distance) = first(&a, foot, side).unwrap();
            assert_eq!(surface, Surface::GlassInterior);
            assert!((distance - 0.995).abs() < 1e-5);
            for j in 1..band.columns {
                let x = span.0 + pitch * j as f32;
                for shift in [-0.75, 0.75] {
                    let p = wall.position(x + shift * band.frame, cross);
                    assert_eq!(first(&old, p, side).unwrap().0, Surface::GlassInterior);
                    assert_eq!(first(&a, p, side).unwrap().0, g.frame);
                }
                let mid = wall.position(band.post(j).element_sum() * 0.5, cross + 0.14);
                assert_eq!(first(&a, mid, side).unwrap().0, g.frame);
                assert!(!glass.indices.as_chunks::<3>().0.iter().any(|tri| {
                    let points = tri.map(|i| Vec3::from_array(glass.positions[i as usize]));
                    ray_triangle(mid + side, -side, points).is_some()
                }));
            }
        }
    }
}

#[test]
fn opposed_returns_share_a_structural_post_and_interrupt_the_glass_and_cross_rails() {
    use super::super::junctions::{INTRODUCED as BEARINGS, MIN_PANE};
    let mut cases = [0_u32; 3];
    for seed in 0..96 {
        let mut wall = sample(seed);
        wall.transom_fraction = Some(0.54);
        let f = FinishParameters::sample(seed);
        let glazing = f.interior_glazing.as_ref().unwrap();
        let span = wall.panel_spans()[0];
        let single = Junctions::standalone(BEARINGS);
        let solo = Band::fit(&wall, span, 3.2, Some(glazing), &single);
        let case = seed as usize % 3;
        let at = match case {
            0 => (solo.post(0).y + solo.post(1).x) * 0.5,
            1 => solo.post(1).element_sum() * 0.5 + 0.05,
            _ => span.0 + 0.12,
        };
        let positive = Partition::solid(1 - wall.axis, at, (wall.coordinate, 4.8), 0.178);
        let negative = Partition::solid(1 - wall.axis, at - 0.02, (-3.9, wall.coordinate), 0.126);
        let returns = [positive, negative];
        let (fit, joints) = wall.fitted_to_junctions(&returns, BEARINGS);
        let band = Band::fit(&fit, span, 3.2, Some(glazing), &joints);
        let mut count = 0;
        let mut panes = 0;
        let mut area = 0.;
        band.parts(|m, r| {
            area += r.width() * r.height();
            if matches!(m, Member::Bearing) {
                assert!(r.min.x <= at - 0.089 && r.max.x >= at + 0.089);
                assert_eq!((r.min.y, r.max.y), (band.clear.min.y, band.clear.max.y));
                count += 1;
            } else if matches!(m, Member::Pane | Member::Rail) {
                assert!(r.max.x < at - 0.089 || r.min.x > at + 0.089);
                assert!(r.width() >= MIN_PANE - 1e-5);
                panes += usize::from(matches!(m, Member::Pane));
            }
        });
        assert_eq!(count, 1);
        assert!(panes >= 2);
        let expected = (span.1 - span.0) * (band.clear.height() + 2. * band.frame);
        assert!((expected - area).abs() < 0.0001);
        let plate = Rect::from_center_size(Vec2::new(at, wall.sill + 0.26), Vec2::splat(0.032));
        assert!(!band.supports(plate));
        let mut assembled = Assembly::default();
        fit.build_with_finishes(3.2, &mut assembled, Some(&f), &joints, None);
        let n = if wall.axis == 0 { Vec3::X } else { Vec3::Z };
        for side in [-n, n] {
            for x in [at - 0.088, at, at + 0.088] {
                let (surface, d) =
                    first(&assembled, wall.position(x, plate.center().y), side).unwrap();
                assert_eq!(surface, glazing.frame);
                assert!((d - (1. - wall.thickness * 0.5)).abs() < 1e-5);
            }
        }
        cases[case] += 1;
    }
    assert_eq!(cases, [32; 3]);
}
