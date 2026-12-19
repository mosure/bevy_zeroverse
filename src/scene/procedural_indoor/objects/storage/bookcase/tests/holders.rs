use super::*;
use crate::scene::procedural_indoor::motion::IndoorMotionConfig;
use shelf_set::{ShelfSet, VERSION};
use std::collections::BTreeSet;

#[test]
fn holders_rest_on_the_board_with_supported_separate_bindings() {
    let mut styles = BTreeSet::new();
    let mut counts = [BTreeSet::new(), BTreeSet::new()];
    let mut tilts = [0; 2];
    let mut matched = 0;
    let mut tabs = 0;
    let policy = IndoorMotionConfig {
        prop_fraction: 1.,
        prop_pickup_fraction: 1.,
        ..default()
    };
    for seed in 0..320 {
        let mut r = stream(seed, 500);
        let files = seed % 2 == 0;
        let mut o = audit::fixture(ObjectKind::Books, seed);
        o.support = Some(0);
        (o.variant, o.size) = shelf_set::dimensions(files, 0.32, &mut r).unwrap();
        assert!(shelf_set::installed(&o, VERSION));
        assert!(!shelf_set::installed(&o, VERSION - 1));
        let set = ShelfSet::sample(&o);
        assert_eq!(set.files, files);
        counts[usize::from(files)].insert(set.copies.len());
        styles.insert((files, set.frame as u8));
        let base = set.copies[0].position.y;
        assert!(base > 0.);
        assert!(set.copies.iter().all(|c| c.file.is_some() == files));
        if files {
            let mut labels = BTreeSet::new();
            for copy in &set.copies {
                if let Some(code) = copy.series_mark {
                    assert!(copy.file.unwrap().has_insert());
                    assert!(labels.insert(code));
                }
            }
            tabs += usize::from(!labels.is_empty());
        }
        matched += usize::from(set.copies[0].edition.is_some());
        for (i, copy) in set.copies.iter().enumerate() {
            let pts = section(copy);
            let foot = if pts[0].y < pts[1].y { pts[0] } else { pts[1] };
            assert!((foot.y - base).abs() < 2e-6);
            assert!(pts
                .iter()
                .all(|p| p.x.abs() < o.size.x * 0.5 && p.y <= o.size.y + 2e-6));
            assert!(copy.position.z.abs() + copy.size.z * 0.5 < o.size.z * 0.5);
            if copy.lean != 0. {
                assert!(!files && i > 0);
                tilts[usize::from(copy.lean > 0.)] += 1;
                let middle = (pts[0] + pts[2]) * 0.5;
                assert!((middle.x - foot.x) * copy.lean < 0.);
                assert!(signed_gap(pts, section(&set.copies[i - 1])) < 0.0003);
            }
            for peer in &set.copies[..i] {
                assert!(signed_gap(pts, section(peer)) > 0.);
            }
        }
        let a = build_object_at_version(&o, Some(&policy), VERSION);
        assert!(a.joints.is_empty(), "a loaded holder left its support");
        let check = audit::check(&o, &a).unwrap();
        assert!(check.min_y_m.abs() < 1e-6 && check.max_envelope_overrun_m < 2e-6);
        assert!(check.triangles < 5000 && check.batches < 32);
        assert!(a
            .parts
            .keys()
            .all(|(_, label)| part_label(label) == "books"));
        if seed < 16 {
            let program = audit::program(&o);
            assert_eq!(program, serde_json::json!(set));
            let copy = build_object_at_version(&o, None, VERSION);
            for (k, g) in &a.parts {
                assert_eq!(g.positions, copy.parts[k].positions);
                assert_eq!(g.uvs, copy.parts[k].uvs);
            }
        }
    }
    assert_eq!(styles.len(), 6);
    assert_eq!(counts[0], (3..=8).collect());
    assert_eq!(counts[1], (2..=5).collect());
    assert!(tilts.into_iter().all(|n| n > 6), "{tilts:?}");
    assert!((42..100).contains(&matched));
    assert!((30..105).contains(&tabs));
}

#[test]
fn shallow_ledge_can_take_small_books_but_never_truncated_files() {
    let mut r = stream(206, 500);
    assert!(shelf_set::dimensions(true, 0.17, &mut r).is_none());
    assert!(shelf_set::dimensions(false, 0.125, &mut r).is_none());
    for _ in 0..40 {
        let (_, size) = shelf_set::dimensions(false, 0.154, &mut r).unwrap();
        assert!((0.125..0.154).contains(&size.z));
        assert!(size.y >= 0.174);
    }
}
