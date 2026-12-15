use super::*;
use crate::scene::procedural_indoor::{
    envelope::ray_triangle, geometry::CushionProfile, objects::audit,
};
use std::collections::BTreeSet;

#[cfg(not(target_arch = "wasm32"))]
mod optical;

#[test]
fn fitted_bays_cover_the_run_and_end_treatments_stay_on_the_return() {
    let mut backs = BTreeSet::new();
    let mut ends = BTreeSet::new();
    let mut doubles = 0;
    for seed in 0..320 {
        let mut o = audit::fixture(ObjectKind::Sofa, seed);
        o.size = if seed % 3 == 0 {
            Vec3::new(1.55, 0.86, 0.9)
        } else {
            Vec3::new(2.95, 1.02, 1.85)
        };
        let p = parameters(&o);
        let t = p.tailoring.as_ref().unwrap();
        let widths = module_widths_for(&o, &p);
        let half = o.size.x * 0.5 - p.arm_width;
        let [left, right] = p.end_allowances();
        let mut edge = -0.5 * o.size.x + left;
        let mut bays = Vec::new();
        back_bays(&o, &p, &widths, |x, w| {
            assert!((x - w * 0.5 - edge).abs() < 1e-5 && w > 0.25);
            edge = x + w * 0.5;
            bays.push(w);
        });
        assert!((edge - (0.5 * o.size.x - right)).abs() < 1e-5);
        assert_eq!(bays.len(), p.back_modules);
        match t.back_layout {
            BackLayout::SeatMatched => assert_eq!(widths, bays),
            BackLayout::Tapered => assert!((bays[0] - bays[bays.len() - 1]).abs() > 0.10),
            BackLayout::Even => assert!(bays.iter().all(|&b| b == bays[0])),
        }
        backs.insert(t.back_layout as u8);
        let Some(end) = t.return_end else {
            assert!(!p.chaise);
            continue;
        };
        let side = if p.left_return { -1. } else { 1. };
        doubles += usize::from(p.double_return);
        // Check each handed end on its actual arm geometry.
        if !ends.insert((end as u8, p.left_return)) {
            continue;
        }
        let mut arms = Assembly::default();
        structure::arms(&mut arms, &o, &p, p.return_depth_m);
        let pts = arms
            .parts
            .values()
            .flat_map(|g| g.positions.iter().map(|v| Vec3::from_array(*v)))
            .filter(|v| side * v.x > half)
            .collect::<Vec<_>>();
        let front = pts.iter().map(|v| v.z).fold(f32::INFINITY, f32::min);
        let rear = o.size.z * 0.5;
        match end {
            ReturnEnd::Open => assert!(pts.is_empty()),
            ReturnEnd::FullArm => assert!((front + rear).abs() < 0.02),
            ReturnEnd::ShortArm => {
                assert!((front - (rear - t.end_fraction * o.size.z)).abs() < 0.02)
            }
            ReturnEnd::CornerBack => {
                // A horizontal ray crosses the side-facing back above arm height.
                let origin = Vec3::new(
                    side * (half - 0.02),
                    p.seat_height + (o.size.y - p.seat_height) * 0.65,
                    rear - o.size.z * t.end_fraction * 0.30,
                );
                assert!(arms
                    .parts
                    .iter()
                    .filter(|((s, _), _)| *s == p.upholstery)
                    .any(
                        |(_, g)| g.indices.as_chunks::<3>().0.iter().any(|tri| ray_triangle(
                            origin,
                            Vec3::X * side,
                            tri.map(|i| Vec3::from_array(g.positions[i as usize]))
                        )
                        .is_some_and(|d| d < p.arm_width))
                    ));
            }
        }
        assert!(pts
            .iter()
            .all(|v| v.x.abs() <= o.size.x * 0.5 + 1e-5 && v.z.abs() <= rear + 1e-5));
        // The missing front section of an L or U remains an actual hole, including the base.
        let mut x = -0.5 * o.size.x + left;
        for (i, &width) in widths.iter().enumerate() {
            let depth = module_depth(&o, &p, i);
            if depth < o.size.z {
                let origin = Vec3::new(x + width * 0.5, o.size.y + 0.1, -0.5 * depth);
                let mesh = build_object(&o);
                assert!(!mesh
                    .parts
                    .values()
                    .any(
                        |g| g.indices.as_chunks::<3>().0.iter().any(|tri| ray_triangle(
                            origin,
                            Vec3::NEG_Y,
                            tri.map(|j| Vec3::from_array(g.positions[j as usize]))
                        )
                        .is_some())
                    ));
                break;
            }
            x += width;
        }
    }
    assert_eq!((backs.len(), ends.len()), (3, 8));
    assert!(doubles > 10);
}

#[test]
fn cover_changes_preserve_pad_shape_metric_scale_and_collection_stock() {
    let profile = CushionProfile {
        roundness: 4.,
        crown: 3.2,
        dish: 0.005,
    };
    let size = Vec3::new(0.61, 0.12, 0.67);
    let mut o = audit::fixture(ObjectKind::Sofa, 877);
    let mut covers = BTreeSet::new();
    for finish in 0..32 {
        o.finish_seed = Some(finish);
        let p = parameters(&o);
        let t = p.tailoring.as_ref().unwrap();
        covers.insert((p.upholstery, t.case_cover));
        let mut mate = o.clone();
        mate.seed += 11;
        let set = parameters(&mate);
        assert_eq!(
            (p.upholstery, t.case_cover),
            (set.upholstery, set.case_cover())
        );
        let mut bases = Vec::new();
        for tf in [Transform::IDENTITY, Transform::from_xyz(0.66, 0., 0.)] {
            let mut original = Geometry::default();
            let mut actual = Geometry::default();
            let old = parameters_at(&o, INTRODUCED - 1);
            assert!(old.tailoring.is_none());
            old.pad(&mut original, &o, size, profile, tf);
            p.pad(&mut actual, &o, size, profile, tf);
            assert_eq!(actual.positions, original.positions);
            assert_eq!(actual.normals, original.normals);
            assert_eq!(actual.indices, original.indices);
            for tri in actual.indices.as_chunks::<3>().0 {
                let [a, b, _] = tri.map(|i| i as usize);
                let span =
                    |g: &Geometry| Vec2::from_array(g.uvs[a]).distance(Vec2::from_array(g.uvs[b]));
                assert!((span(&actual) - span(&original)).abs() < 1e-5);
            }
            bases.push(actual.uvs[0]);
        }
        assert_ne!(bases[0], bases[1]);
    }
    assert!(covers.len() >= 6);
}

#[test]
fn recliner_back_footrest_and_control_choices_change_the_built_product() {
    let mut o = audit::fixture(
        ObjectKind::Chair,
        (0..).find(|&s| recliner::selected(s)).unwrap(),
    );
    o.size = Vec3::new(0.92, 1.24, 1.50);
    o.variant = 8;
    let mut silhouettes: Vec<Vec<f32>> = Vec::new();
    for back in [
        ReclinerBack::Waterfall,
        ReclinerBack::LumbarSplit,
        ReclinerBack::Headrest,
    ] {
        for split in [false, true] {
            let mut p = parameters(&o);
            let t = p
                .tailoring
                .as_mut()
                .unwrap()
                .recliner_trim
                .as_mut()
                .unwrap();
            t.back = back;
            t.split_footrest = split;
            let mut a = Assembly::default();
            recliner::build(&mut a, &o, &p);
            audit::check(&o, &a).unwrap();
            let depths = audit::descriptor_at_resolution(&o, &a, 96);
            for other in &silhouettes {
                assert!(audit::distance(other, &depths) > 1e-5);
            }
            silhouettes.push(depths);
            let buttons = |left: bool, powered: bool| {
                let mut p = parameters(&o);
                let trim = p
                    .tailoring
                    .as_mut()
                    .unwrap()
                    .recliner_trim
                    .as_mut()
                    .unwrap();
                trim.control_left = left;
                trim.powered_control = powered;
                let height = p.seat_height - 0.05;
                let side = if left { -1. } else { 1. };
                let mut arm = Assembly::default();
                recliner::build(&mut arm, &o, &p);
                let g = &arm.parts[&(Surface::Metal, "chair".to_string())];
                let inset = o.size.x * 0.5 - p.arm_width * 0.11;
                let mut control = Vec::new();
                for v in g.positions.iter().map(|v| Vec3::from_array(*v)) {
                    if (v.y - height).abs() < 0.025 && v.x.abs() >= inset {
                        assert!(v.x * side > 0. && v.x.abs() <= o.size.x * 0.5);
                        control.push(v);
                    }
                }
                assert!(!control.is_empty());
                control.len()
            };
            if back == ReclinerBack::Waterfall && !split {
                assert_ne!(buttons(true, false), buttons(true, true));
                assert_eq!(buttons(true, true), buttons(false, true));
            }
        }
    }
}

#[test]
fn archived_seating_replays_pre_tailoring_meshes_and_silhouettes() {
    use crate::scene::procedural_indoor::{geometry::preview, objects::build_object_at_version};
    // Triangle counts and occupied pixels from the generator-413 reference renders.
    for (kind, variant, seed, size, triangles, occupied) in [
        (
            ObjectKind::Sofa,
            0,
            1,
            Vec3::new(1.55, 0.92, 0.96),
            5892,
            17921usize,
        ),
        (
            ObjectKind::Sofa,
            0,
            1,
            Vec3::new(2.50, 1.04, 1.00),
            6044,
            15845usize,
        ),
        (
            ObjectKind::Sofa,
            0,
            1,
            Vec3::new(2.85, 0.94, 1.85),
            9560,
            12299usize,
        ),
        (
            ObjectKind::Chair,
            8,
            4,
            Vec3::new(0.92, 1.24, 1.50),
            6988,
            11369usize,
        ),
    ] {
        let mut object = audit::fixture(kind, seed);
        object.variant = variant;
        object.size = size;
        let mesh = build_object_at_version(&object, None, INTRODUCED - 1);
        assert_eq!(audit::check(&object, &mesh).unwrap().triangles, triangles);
        let image = preview::orthographic(
            &mesh,
            Vec3::Y * size.y * 0.48,
            size.length() * 1.04,
            240,
            Vec3::new(1.2, 0.8, -2.),
        );
        let background = image.get_pixel(0, 0);
        let pixels = image.pixels().filter(|p| *p != background).count();
        assert!(
            pixels.abs_diff(occupied) <= 8,
            "{kind:?}: {pixels} covered pixels, expected {occupied}"
        );
    }
}

#[test]
fn exposed_rail_mounts_join_the_pad_core_to_both_uprights() {
    let o = audit::fixture(ObjectKind::Sofa, 17);
    let mut p = parameters(&o);
    p.back_style = 4;
    p.back_tilt = 0.14;
    p.back_padding_m = 0.095;
    let width = 0.72;
    let top = upholstery::back_top(&o, &p, 0., p.seat_height - p.cushion);
    let mut a = Assembly::default();
    upholstery::back(&mut a, &o, &p, 0., width, p.seat_height - p.cushion);
    let mounts = &a.parts[&(Surface::Metal, o.kind.class_name().into())];
    upholstery::back_pads(&o, &p, 0., width, top, |_, _, tf| {
        for side in [-1., 1.] {
            let core = tf.transform_point(Vec3::X * (side * width * 0.38));
            let zs = mounts
                .positions
                .iter()
                .filter(|v| (v[0] - core.x).abs() < 0.012 && (v[1] - core.y).abs() < 0.012)
                .map(|v| v[2]);
            assert!(zs.clone().any(|z| (z - core.z).abs() < 0.001));
            assert!(zs
                .clone()
                .any(|z| (z - (o.size.z * 0.5 - 0.055)).abs() < 0.001));
        }
    });
}
