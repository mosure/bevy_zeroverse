use super::*;
use crate::scene::procedural_indoor::validation;
use std::collections::BTreeSet;
mod qualification;

#[test]
fn installed_sink_mats_support_occupants_at_the_rendered_height() {
    use crate::scene::procedural_indoor::layout::floor::{area::RugSupport, detail_clear};
    let mut installed = 0;
    for seed in 0..24 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Kitchenette, 0.75, 0, 0.35)
                .unwrap();
        validation::validate_layout(&scene).unwrap();
        for kitchen in &scene.assembly_diagnostics.kitchens {
            for mat in kitchen
                .props
                .iter()
                .map(|&i| &scene.objects[i])
                .filter(|o| o.kind == ObjectKind::Rug)
            {
                let support = RugSupport::from_object(mat);
                assert!(scene.rug_supports.contains(&support));
                assert!(detail_clear(&scene, mat));
                assert!((scene.floor_height(mat.position.xz()) - support.top).abs() < 1e-5);
                installed += 1;
            }
        }
    }
    assert!(installed > 0);
}

#[test]
fn kitchen_placement_breaks_fixed_order_and_centering_without_losing_clearances() {
    let mut first = BTreeSet::new();
    let mut gaps = BTreeSet::new();
    let mut shifts = BTreeSet::new();
    let mut rooms = 0;
    for layout in [
        IndoorLayout::Kitchen,
        IndoorLayout::Kitchenette,
        IndoorLayout::Cafe,
        IndoorLayout::Mixed,
    ] {
        for seed in 0..12 {
            let scene = IndoorManifest::generate_with_humans(seed, layout, 0.65, 3, 0.15)
                .unwrap_or_else(|e| panic!("{layout:?}/{seed}: {e}"));
            validation::validate_layout(&scene).unwrap();
            if seed < 4 {
                validation::validate_geometry(&scene).unwrap();
            }
            for group in &scene.assembly_diagnostics.kitchens {
                let p = group.sampling.as_ref().unwrap();
                assert!(p.valid());
                first.insert(format!("{:?}", scene.objects[group.units[0]].kind));
                gaps.insert((p.unit_gap_m * 10000.).round() as i32);
                shifts.insert((p.run_offset_m * 100.).round() as i32);
                rooms += 1;
            }
        }
    }
    assert!(rooms >= 24);
    assert!(first.len() >= 3, "required order: {first:?}");
    // The four profiles intentionally reuse twelve seeds: this independent
    // installation stream should produce twelve, not forty-eight, products.
    assert!(gaps.len() >= 10, "gap bins: {}", gaps.len());
    assert!(shifts.len() > 16);
}

#[test]
fn continuous_kitchen_proposals_are_bounded_replayable_and_have_no_center_atom() {
    let mut positions = BTreeSet::new();
    for seed in 0..256 {
        let mut r = stream(seed, 0x4b49544348504c41);
        let a = sampling::run_shifts(8., 3., &mut r);
        let b = sampling::island_shifts(&mut r);
        assert!(a.iter().all(|&x| x.abs() <= 2.075 && x != 0.));
        assert!(b.iter().all(|x| x.length() < 1.051 && x.length() > 0.059));
        positions.insert((a[0] * 1000.).round() as i32);
        let mut replay = stream(seed, 0x4b49544348504c41);
        assert_eq!(a, sampling::run_shifts(8., 3., &mut replay));
        assert_eq!(b, sampling::island_shifts(&mut replay));
    }
    assert!(positions.len() > 220);
}

#[test]
fn kitchen_end_proposals_use_both_returns_and_allow_for_the_trailing_gap() {
    let mut insets = BTreeSet::new();
    for seed in 0..64 {
        let mut r = stream(seed, 5);
        let span = 4.;
        let gap = 0.042;
        for total in [3., 3.9] {
            let shifts = sampling::end_shifts(span, total, gap, &mut r).unwrap();
            let mut sides = [false; 2];
            for shift in shifts {
                let left = (span - total) * 0.5 + shift;
                let right = (span - total) * 0.5 - shift + gap;
                let inset = left.min(right);
                assert!((0.055..0.171).contains(&inset));
                sides[usize::from(left < right)] = true;
                insets.insert((inset * 1000.).round() as i32);
            }
            assert_eq!(sides, [true, true]);
        }
        assert!(sampling::end_shifts(span, 3.96, gap, &mut r).is_none());
    }
    assert!(insets.len() > 40);
}

#[test]
fn compact_counter_recovery_preserves_appliances_and_stepped_floor_clearance() {
    let scene =
        IndoorManifest::generate_with_humans(127, IndoorLayout::Kitchen, 0.85, 3, 0.15).unwrap();
    validation::validate_layout(&scene).unwrap();
    validation::validate_geometry(&scene).unwrap();
    let envelope = scene.envelope.as_ref().unwrap();
    assert!(envelope.floor_patches.iter().any(|p| p.height > 0.));
    let group = scene.assembly_diagnostics.kitchens.first().unwrap();
    let mut compact = false;
    for &id in &group.units {
        let o = &scene.objects[id];
        let (lo, hi) = o.bounds();
        assert!(envelope.support_clear(lo, hi));
        let original = geometry::dimensions(o.kind, o.seed).x;
        if o.kind == ObjectKind::KitchenCounter && o.size.x < original - 0.001 {
            compact = true;
            assert!(o.size.x >= 0.48);
        }
        if matches!(o.kind, ObjectKind::KitchenSink | ObjectKind::Range) {
            assert_eq!(o.size.x, original);
        }
    }
    assert!(
        compact,
        "fixture must exercise the compact counter recovery"
    );
}

#[test]
fn sink_mats_vary_in_pose_but_retain_a_clear_standing_position() {
    let scene =
        IndoorManifest::generate_with_humans(127, IndoorLayout::Kitchen, 0.65, 0, 0.).unwrap();
    let mut sink = scene
        .objects
        .iter()
        .find(|o| o.kind == ObjectKind::KitchenSink)
        .unwrap()
        .clone();
    let mut extremes = [f32::INFINITY, f32::NEG_INFINITY];
    let mut runner_count = 0;
    for seed in 0..256 {
        sink.seed = seed;
        sink.yaw = seed as f32 * 0.05;
        let sample = || scene.sink_mat(&sink, &mut stream(seed, 41));
        let mat = sample();
        assert_eq!(mat.position, sample().position);
        let center = sink
            .transform()
            .compute_affine()
            .inverse()
            .transform_point3(mat.position);
        let angle = mat.yaw - sink.yaw;
        let (sin, cos) = angle.sin_cos();
        let gap = center.z - 0.5 * (sink.size.z + mat.size.x * sin.abs() + mat.size.z * cos);
        assert!((0.0349..0.1601).contains(&gap));
        assert!(center.x.abs() <= 0.28 * mat.size.x + 1e-5);
        assert!((0.004..0.011).contains(&mat.size.y));
        extremes[0] = extremes[0].min(angle);
        extremes[1] = extremes[1].max(angle);
        runner_count += usize::from(mat.size.x > 1.4);
    }
    assert!(extremes[0] < -0.14 && extremes[1] > 0.14);
    assert!((25..110).contains(&runner_count));
}
