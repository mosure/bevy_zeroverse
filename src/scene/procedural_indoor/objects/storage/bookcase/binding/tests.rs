use super::*;
use crate::scene::procedural_indoor::objects::audit::check_shell;
use std::collections::BTreeSet;

#[test]
fn volume_identifiers_replace_the_spine_surface_without_open_edges() {
    for (index, c) in "123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ".chars().enumerate() {
        let mut a = Assembly::default();
        let tf = Transform::from_xyz(-0.04, 1.28, 0.04).with_rotation(Quat::from_rotation_z(-0.18));
        with_jacket(
            &mut a,
            0,
            Some(index as u64),
            Vec3::new(0.021, 0.288, 0.168),
            tf,
            Spine::Indexed(c),
            shelf_set::VERSION,
        );
        assert!(matches!(check_shell(&a), 92 | 108 | 116));
        assert!(a.parts.contains_key(&(Surface::Ink, "books".to_string())));
    }
}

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
                    slot.into(),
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
            Spine::Printed(jacket::FIRST),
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

#[test]
fn flat_jackets_can_face_up_or_down_with_unchanged_contact_and_readable_type() {
    let size = Vec3::new(0.03, 0.22, 0.17);
    let tf = Transform::from_xyz(-size.y * 0.5, size.x * 0.5, 0.)
        .with_rotation(Quat::from_rotation_z(-FRAC_PI_2));
    let slot = Some(jacket::FIRST);
    let key = (
        Surface::PrintedPaper,
        format!("books#finish{}#uv_local", jacket::FIRST),
    );
    let mut face_up = 0;
    for pile in 0_u64..8 {
        for volume in 0_u64..8 {
            let seed = ((volume << 61) | (8 * pile + volume)).wrapping_add(1);
            let assemble = |version| {
                let mut a = Assembly::default();
                let spine = Spine::stacked(slot, pile << 61, seed, version);
                with_jacket(&mut a, seed, None, size, tf, spine, version);
                a
            };
            let prior = assemble(500);
            let now = assemble(501);
            assert_eq!(check_shell(&prior), check_shell(&now));
            let old = &prior.parts[&key];
            let new = &now.parts[&key];
            assert_eq!(old.positions, new.positions);
            assert_eq!(old.indices, new.indices);
            assert_eq!(old.normals, new.normals);
            assert_eq!(old.uvs[0], [0., 1.]);
            assert!(new.normals[0][1] > 0.999);
            if new.uvs[0] == [1., 0.] {
                face_up += 1;
                // Every quad uses the opposite quad of the unfolded cover
                // rotated 180 degrees. No mirror at the spine or fore edge.
                let shoulders = old.uvs.as_chunks::<4>().0.iter().rev();
                for (a, b) in shoulders.zip(new.uvs.as_chunks::<4>().0) {
                    assert_eq!(*b, [a[2], a[3], a[0], a[1]]);
                }
            } else {
                assert_eq!(old.uvs, new.uvs);
            }
        }
    }
    assert_eq!(face_up, 50);
}
