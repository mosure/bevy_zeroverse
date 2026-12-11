use super::*;
use crate::scene::procedural_indoor::{envelope::ray_triangle, objects::audit};

#[test]
fn pieces_bear_on_the_frame_and_the_apertures_are_open() {
    let mut styles = std::collections::BTreeSet::new();
    let mut slat_counts = std::collections::BTreeSet::new();
    let mut gap_range = (f32::MAX, 0_f32);
    for seed in 0..256 {
        for size in [
            Vec3::new(0.85, 0.71, 0.33),
            Vec3::new(1.45, 0.87, 0.46),
            Vec3::new(2.70, 1.06, 0.62),
        ] {
            let mut o = audit::fixture(ObjectKind::Bench, seed);
            o.size = size;
            let p = parameters(&o);
            assert!(Backrest::for_version(&o, &p, VERSION - 1).is_none());
            let Some(b) = Backrest::for_version(&o, &p, VERSION) else {
                assert!(!p.backed);
                continue;
            };
            styles.insert(format!("{:?}", b.style));
            let mut a = Assembly::default();
            let bearing = p.seat_height - p.seat_thickness - p.rail * 0.8;
            b.build(
                &mut a,
                &o,
                &p,
                (Surface::Wood, Surface::Metal),
                bearing,
                Vec2::ZERO,
            );
            audit::check(&o, &a).unwrap();
            let frame = b.frame(p.seat_height);
            let back = &a.parts[&(Surface::Wood, "bench".into())];
            let hardware = &a.parts[&(Surface::Metal, "bench".into())];
            let local = frame.compute_affine().inverse();
            for v in &hardware.positions {
                assert!(local.transform_point3(Vec3::from(*v)).z <= CONTACT + 1e-5);
            }
            let ray = |g: &Geometry, x, y, z, direction| {
                let origin = frame.transform_point(Vec3::new(x, y, z));
                let dir = frame.rotation * Vec3::Z * direction;
                g.indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .filter_map(|ids| {
                        ray_triangle(
                            origin,
                            dir,
                            ids.map(|i| Vec3::from(g.positions[i as usize])),
                        )
                    })
                    .min_by(f32::total_cmp)
                    .map(|t| z + direction * t)
            };
            let front = b.depth_m + 0.15;
            let panel = |x, y| ray(back, x, y, front, -1.);
            let mount = |x, y| ray(hardware, x, y, front, -1.);
            let post = p.span.x * size.x;
            let verify_contact = |x, y| {
                let face = panel(x, y).expect("present seating face");
                let rear = ray(back, x, y, -0.15, 1.).expect("back of stock");
                let support = mount(x, y).expect("load-bearing bracket");
                assert!(
                    (face - b.depth_m).abs() < 2e-5 && (rear - support).abs() < 0.002,
                    "{seed} {:?}: face {face} rear {rear} bracket {support}",
                    b.style
                );
                assert!(face > support + 0.010);
            };
            if b.style == BackrestStyle::DividedPads {
                let width = (b.width_m - (b.pieces - 1) as f32 * b.gap_m) / b.pieces as f32;
                if p.divisions > 1 {
                    assert_eq!(b.pieces, p.divisions);
                }
                for i in 0..b.pieces {
                    let mid = -b.width_m * 0.5 + width * 0.5 + i as f32 * (width + b.gap_m);
                    if p.divisions > 1 {
                        let pitch = size.x / p.divisions as f32;
                        let seat_center = -size.x * 0.5 + (i as f32 + 0.5) * pitch;
                        assert!((seat_center - mid).abs() < 0.18 * pitch);
                    }
                    verify_contact(mid, b.lower_edge_m + 0.48 * b.face_height_m);
                    if i + 1 < b.pieces {
                        assert!(panel(
                            mid + 0.5 * (width + b.gap_m),
                            b.lower_edge_m + b.face_height_m * 0.72
                        )
                        .is_none());
                    }
                }
            } else {
                let h = b.slat_height();
                for i in 0..b.pieces {
                    let lower = b.lower_edge_m + i as f32 * (h + b.gap_m);
                    let mid = lower
                        + h * 0.5
                            * if i + 1 == b.pieces {
                                b.top_slat_ratio
                            } else {
                                1.
                            };
                    verify_contact(-post, mid);
                    verify_contact(post, mid);
                    if i + 1 < b.pieces {
                        let y = lower + h + b.gap_m * 0.5;
                        assert!(panel(0., y).is_none() && mount(0., y).is_none());
                        assert!(mount(post, y).is_some());
                    }
                }
                if b.style == BackrestStyle::OpenSlats {
                    slat_counts.insert(b.pieces);
                    gap_range = (gap_range.0.min(b.gap_m), gap_range.1.max(b.gap_m));
                }
            }
            // At the bearing height both frame members penetrate the seat's
            // transverse rails within their actual depth, for every back rake.
            for side in [-1., 1.] {
                let z_min = hardware
                    .positions
                    .iter()
                    .filter(|q| {
                        (q[1] - bearing).abs() < 0.004 && (q[0] - side * post).abs() < 0.025
                    })
                    .map(|q| q[2])
                    .min_by(f32::total_cmp)
                    .unwrap();
                assert!(z_min >= -0.49 * size.z && z_min < 0.);
            }
        }
    }
    assert_eq!(styles.len(), 5);
    assert_eq!(slat_counts.into_iter().collect::<Vec<_>>(), [2, 3, 4, 5]);
    assert!(gap_range.0 <= 0.010 && gap_range.1 >= 0.028);
}
