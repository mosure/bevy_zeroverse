use super::*;
use crate::scene::procedural_indoor::objects::audit::check_shell;
use std::collections::BTreeSet;

#[test]
fn boards_pages_and_inlaid_letters_share_one_closed_skin() {
    let mut counts = BTreeSet::new();
    for edition in 0..128 {
        for (size, tf) in [
            (Vec3::new(0.006, 0.14, 0.093), Transform::IDENTITY),
            (
                Vec3::new(0.098, 0.36, 0.25),
                Transform::from_xyz(-0.4, 1.21, 0.12)
                    .with_rotation(Quat::from_rotation_z(FRAC_PI_2)),
            ),
            (
                Vec3::new(0.023, 0.21, 0.15),
                Transform::from_xyz(0.64, 1.82, -0.03)
                    .with_rotation(Quat::from_rotation_y(0.17) * Quat::from_rotation_z(-0.42)),
            ),
        ] {
            for slot in [None, Some(jacket::FIRST)] {
                let mut a = Assembly::default();
                with_jacket(
                    &mut a,
                    0,
                    Some(edition),
                    size,
                    tf,
                    slot,
                    jacket::BINDING_VERSION,
                );
                let faces = check_shell(&a);
                if slot.is_some() {
                    assert!(matches!(faces, 36 | 52 | 60));
                }
                counts.insert(faces);
            }
        }
    }
    // Flush, square and rounded bindings, each with and without an inlaid mark.
    assert_eq!(counts, BTreeSet::from([36, 52, 60, 92, 108, 116]));
}

#[test]
fn spine_chart_follows_the_actual_arc_and_preserves_both_folds() {
    let size = Vec3::new(0.03, 0.22, 0.17);
    for seed in 0..64 {
        let mut a = Assembly::default();
        with_jacket(
            &mut a,
            seed,
            None,
            size,
            Transform::IDENTITY,
            Some(jacket::FIRST),
            jacket::BINDING_VERSION,
        );
        let g = &a.parts[&(
            Surface::PrintedPaper,
            format!("books#finish{}#uv_local", jacket::FIRST),
        )];
        let quads = g.uvs.as_chunks::<4>().0;
        let last = quads.len() - 1;
        assert_eq!([quads[0][1][0], quads[last][0][0]], jacket::SPINE);
        assert_eq!(quads[0][0][0], 0.);
        assert_eq!(quads[last][1][0], 1.);
        let mut density = None::<f32>;
        for (i, q) in quads.iter().enumerate().take(last).skip(1) {
            assert_eq!(q[0], quads[i - 1][1]);
            let p = |k: usize| Vec3::from_array(g.positions[4 * i + k]);
            let ratio = (q[1][0] - q[0][0]) / p(0).distance(p(1));
            assert!(ratio > 0. && (ratio - *density.get_or_insert(ratio)).abs() < 1e-4);
        }
    }
}
