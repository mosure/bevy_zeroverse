use super::*;
use crate::scene::procedural_indoor::objects::{audit, build_object};
#[test]
fn sconces_share_mounting_bounds_emitter_and_finish_independent_construction() {
    let mut families = std::collections::BTreeSet::new();
    let mut heights = std::collections::BTreeSet::new();
    let mut up = 0;
    let mut canted = 0;
    for seed in 0..256 {
        let mut o = audit::fixture(ObjectKind::WallSconce, seed);
        o.size = dimensions(&mut stream(seed, 9892));
        let p = parameters(&o);
        let a = build_object(&o);
        audit::check(&o, &a).unwrap_or_else(|e| panic!("{seed}: {e}"));
        let (lo, hi) = a.bounds();
        assert!(
            (lo.z + o.size.z * 0.5).abs() < 1e-6,
            "{seed}: {lo:?} / {:?}",
            o.size
        );
        assert!(
            lo.cmpge(Vec3::new(-o.size.x * 0.5, 0., -o.size.z * 0.5) - Vec3::splat(1e-5))
                .all(),
            "{seed}: {lo:?}"
        );
        assert!(
            hi.cmple(Vec3::new(o.size.x * 0.5, o.size.y, o.size.z * 0.5) + Vec3::splat(1e-5))
                .all(),
            "{seed}: {hi:?}"
        );
        let beam = fixture_beam(&o);
        let q = beam.position;
        up += usize::from(beam.direction.y > 0.);
        canted += usize::from(beam.direction.y.abs() < 0.997);
        assert_eq!(q, o.transform().transform_point(p.emitter));
        let front = a
            .parts
            .iter()
            .filter(|((s, _), _)| *s == Surface::Light)
            .flat_map(|(_, g)| &g.positions)
            .map(|v| {
                o.transform()
                    .transform_point(Vec3::from(*v))
                    .dot(beam.direction)
            })
            .fold(f32::NEG_INFINITY, f32::max);
        assert!((q.dot(beam.direction) - front - 0.002).abs() < 2e-5);
        let disk_area: f32 = a
            .parts
            .iter()
            .filter(|((s, _), _)| *s == Surface::Light)
            .flat_map(|(_, g)| {
                g.indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(move |t| t.map(|i| Vec3::from(g.positions[i as usize])))
            })
            .filter_map(|t| {
                let n = (t[1] - t[0]).cross(t[2] - t[0]);
                let dir = p.mount_rotation * Vec3::NEG_Y;
                t.iter()
                    .all(|v| ((p.emitter - *v).dot(dir) - 0.002).abs() < 1e-5)
                    .then_some(n.dot(dir).max(0.) * 0.5)
            })
            .sum();
        let area = super::super::super::super::materials::emitters::area(&o);
        assert!(
            (disk_area / area - 1.).abs() < 0.025,
            "{seed}: {disk_area} {area}"
        );
        let replay = build_object(&o);
        for (key, g) in &a.parts {
            assert_eq!(g.positions, replay.parts[key].positions);
            assert_eq!(g.indices, replay.parts[key].indices);
        }
        families.insert((p.shade.shape, p.arm_style, p.plate_round));
        heights.insert((p.head_height * 1000.) as u32);
        o.finish_seed = Some(333);
        let alt = parameters(&o);
        assert_eq!(p.head_span, alt.head_span);
        assert_eq!(p.head_bottom, alt.head_bottom);
        assert_eq!(p.emitter, alt.emitter);
        assert_eq!(p.shade.shape, alt.shade.shape);
    }
    assert!((70..145).contains(&up));
    assert!((55..135).contains(&canted));
    assert_eq!(families.len(), 30);
    assert!(heights.len() > 100);
}

#[test]
fn installed_sconce_sizes_vary_inside_both_proportion_and_metric_limits() {
    let mut heights = std::collections::BTreeSet::new();
    let mut depths = std::collections::BTreeSet::new();
    for seed in 0..2048 {
        let s = dimensions(&mut stream(seed, 9892));
        assert!((0.18..=0.60).contains(&s.y) && (0.08..=0.25).contains(&s.z));
        assert!((0.79999..=2.50001).contains(&(s.y / s.x)));
        assert!((0.41999..=1.00001).contains(&(s.z / s.x)));
        heights.insert(s.y.to_bits());
        depths.insert(s.z.to_bits());
    }
    assert!(heights.len() > 2000 && depths.len() > 2000);
}

// An analytic lower bound. The first cylinder of the previous bracket began
// 0.8 radii above the plate. Its tilted cap could only reach back by the
// projection of its radius. Test entry through a solid shade separately.
fn old_bracket(o: &IndoorObject, p: &SconceProgram) -> (f32, bool) {
    let top = p.head_bottom + Vec3::Y * p.head_height;
    let start = Vec3::new(
        0.,
        p.product_height * 0.5,
        -o.size.z * 0.5 + p.plate_thickness + p.arm_radius * 0.8,
    );
    let elbow = Vec3::new(
        if p.arm_style == 2 { top.x } else { 0. },
        top.y.max(start.y) + p.arm_radius * 2.,
        if p.arm_style == 0 {
            top.z
        } else {
            start.z + o.size.z * 0.13
        },
    );
    let d = elbow - start;
    let gap = (0.8 - d.xy().length() / d.length()) * p.arm_radius;
    let y = top.y - 0.08 * p.head_height;
    let q = start.lerp(elbow, (y - start.y) / d.y);
    let inner =
        (luminaires::upper_radius(&p.shade, 1., p.taper).min(0.8) * 0.84) * p.head_span * 0.5;
    let enters = p.shade.shape < 3 && y > start.y && ((q - top).xz() / inner).length_squared() < 1.;
    (gap, enters)
}

#[test]
fn arms_enter_the_plate_and_driver_and_clear_the_case_at_all_bends() {
    let mut gaps = 0;
    let mut crossed = 0;
    let mut section = [0; 2];
    let mut largest = 0.0_f32;
    let mut bars = std::collections::BTreeSet::new();
    for seed in 0..4096 {
        let mut o = audit::fixture(ObjectKind::WallSconce, seed);
        o.size = dimensions(&mut stream(seed, 9892));
        let p = parameters(&o);
        let (gap, enters) = old_bracket(&o, &p);
        gaps += usize::from(gap > 0.00001);
        largest = largest.max(gap);
        crossed += usize::from(enters);
        let f = fixture::Fitting::new(&o, &p);
        section[usize::from(f.corner_power > 2.)] += 1;
        if f.guard_bars > 0 {
            bars.insert(f.guard_bars);
            let rim = f.crown_fraction.min(f.skirt_fraction) * p.head_height;
            assert!(f.guard_radius_m > 0. && 2. * f.guard_radius_m < rim);
        }
        let path = f.arm_path_m;
        let radius = p.arm_radius;
        let top = p.head_bottom + Vec3::Y * p.head_height;
        assert!(path[0].z < f.plate_center_m.z + p.plate_thickness * 0.5);
        let edge = (path[0] - f.plate_center_m).xy().abs() + radius;
        assert!(
            (edge / (p.plate_span * 0.5)).length() < 1.,
            "bad plate seat {seed}"
        );
        assert!(f.bend_radius_m > radius);
        for v in &path[..7] {
            assert!(v.y + radius <= p.product_height + 1e-6);
            assert!(v.y >= top.y + radius, "arm through shade {seed}");
        }
        assert!(path[6].xz().distance(top.xz()) < 1e-6);
        assert!(path[7].xz().distance(top.xz()) < 1e-6 && path[7].y < top.y);
        assert!(path.windows(2).all(|w| w[1].distance(w[0]) > 1e-5));
    }
    eprintln!("4096 mounts, old gaps={gaps}, max gap={largest} m, solid shade crossings={crossed}, new oval/box={section:?}, guard counts={bars:?}");
    assert!(gaps > 0 && crossed > 0 && section.into_iter().all(|x| x > 500) && bars.len() == 9);
}

#[test]
fn fitted_shades_keep_the_lens_sealed_and_vary_the_silhouette_at_fixed_size() {
    use crate::scene::procedural_indoor::objects::build_object_at_version;
    let mut shapes = [Vec::new(), Vec::new()];
    let mut triangles = [0; 2];
    for seed in 0..96 {
        let mut o = audit::fixture(ObjectKind::WallSconce, seed);
        o.finish_seed = Some(17);
        for (i, version) in [FITTED - 1, FITTED].into_iter().enumerate() {
            let a = build_object_at_version(&o, None, version);
            let report = audit::check(&o, &a).unwrap();
            triangles[i] += report.triangles;
            shapes[i].push(audit::descriptor(&o, &a));
            if version < FITTED {
                continue;
            }
            let p = parameters(&o);
            assert!(report.batches <= 3 && report.triangles < 2000);
            let lens = a
                .parts
                .iter()
                .find(|((s, _), _)| *s == Surface::Light)
                .unwrap()
                .1;
            assert_eq!(lens.indices.len(), p.sides() as usize * 3);
            let trim = a
                .parts
                .iter()
                .find(|((s, _), _)| *s == p.shade.trim)
                .unwrap()
                .1;
            for point in &lens.positions[1..] {
                assert!(trim.positions.contains(point), "lens-to-trim crack {seed}");
            }
            let mut area = 0.;
            for g in a.parts.values() {
                for tri in g.indices.as_chunks::<3>().0 {
                    let [a, b, c] = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
                    let normal = (b - a).cross(c - a);
                    assert!(normal.length_squared() > 1e-20, "fold {seed}");
                    if std::ptr::eq(g, lens) {
                        assert!(normal.dot(p.mount_rotation * Vec3::NEG_Y) > 0.);
                        area += normal.length() * 0.5;
                    }
                }
            }
            assert!((area / p.emitting_area_m2() - 1.).abs() < 2e-5);
        }
    }
    let distinct = shapes.map(|s| audit::representatives(&s, 0.015).len());
    eprintln!("96 wall lights: silhouettes {distinct:?} triangles {triangles:?}");
    assert!(distinct[1] >= 80 && triangles[1] * 3 < triangles[0] * 2);
}
