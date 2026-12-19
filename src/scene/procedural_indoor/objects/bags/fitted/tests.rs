use super::*;
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn each_closed_bag_has_one_sewn_skin_and_a_clear_handle() {
    let mut styles = BTreeMap::new();
    let mut panels = BTreeSet::new();
    for seed in 0..512 {
        let mut o = audit::fixture(ObjectKind::Bag, seed);
        o.size =
            crate::scene::procedural_indoor::items::sizing::loose(o.kind, &mut stream(seed, 918))
                .unwrap();
        let p = parameters(&o);
        if ToteCut::sample(&o, &p).is_some() {
            continue;
        }
        let c = Cut::sample(&o, &p);
        let shell = Shell::new(&c, &p, &EndCut::sample(&o, &p, END_VERSION));
        let mut body = Geometry::default();
        let mut panel = Geometry::default();
        shell.body(&mut body);
        shell.insert(&mut panel);
        let mut edges = BTreeMap::new();
        for g in [&body, &panel] {
            let mut used = vec![false; g.positions.len()];
            for tri in g.indices.as_chunks::<3>().0 {
                let xyz = tri.map(|i| {
                    used[i as usize] = true;
                    g.positions[i as usize].map(f32::to_bits)
                });
                for j in 0..3 {
                    let (a, b) = (xyz[j], xyz[(j + 1) % 3]);
                    let entry = edges.entry((a.min(b), a.max(b))).or_insert([0, 0]);
                    entry[usize::from(a > b)] += 1;
                }
            }
            assert!(used.into_iter().all(|v| v));
        }
        assert!(
            edges.values().all(|&counts| counts == [1, 1]),
            "open or duplicated seam at {seed}"
        );
        let faces: &[i32] = if matches!(p.style, Duffel | Tote) {
            &[-1, 1]
        } else {
            &[0]
        };
        for &face in faces {
            let (path, width) = c.grip(&shell, &p, face);
            assert!(
                path[5].y - width * 0.5 > c.height_m + 0.009,
                "buried handle {seed}"
            );
            assert!(path[5].y + width * 0.5 < o.size.y);
            for end in [path[0], path[10]] {
                if face == 0 && !c.side_grip {
                    assert!(end.x.abs() < c.top_width * c.half_m.x && end.y < c.height_m);
                } else {
                    assert!(shell.points[6].iter().any(|x| x.distance(end) < 0.000001));
                }
            }
        }
        *styles.entry(format!("{:?}", p.style)).or_insert(0) += 1;
        panels.insert(format!("{:?}", c.panel));
        let a = build_object(&o);
        let stats = audit::check(&o, &a).unwrap_or_else(|e| panic!("seed {seed} {e}"));
        assert!(stats.triangles < 1024 && stats.batches <= 3);
        let positions = |a: &Assembly| {
            let mut xyz = a
                .parts
                .values()
                .flat_map(|g| g.positions.iter().map(|v| v.map(f32::to_bits)))
                .collect::<Vec<_>>();
            xyz.sort_unstable();
            xyz
        };
        o.finish_seed = Some(seed + 700);
        assert_eq!(positions(&a), positions(&build_object(&o)));
    }
    assert_eq!(styles.len(), 5);
    assert_eq!(panels.len(), 4);
    println!("Closed luggage at 512 draws {styles:?}");
}

#[test]
fn shaped_ends_leave_the_closure_and_strap_anchors_in_their_original_positions() {
    use ends::End;
    let mut forms = BTreeMap::new();
    let mut mismatched = 0;
    let mut boots = 0;
    for seed in 0..512 {
        let mut o = audit::fixture(ObjectKind::Bag, seed);
        let p = parameters(&o);
        o.size = dimensions(p.style, &mut stream(seed, 910));
        let p = parameters(&o);
        if ToteCut::sample(&o, &p).is_some() {
            continue;
        }
        let c = Cut::sample(&o, &p);
        let legacy = EndCut::sample(&o, &p, END_VERSION - 1);
        assert_eq!(legacy.ends, [End::Plain; 2]);
        let new = EndCut::sample(&o, &p, END_VERSION);
        let prev = Shell::new(&c, &p, &legacy);
        let current = Shell::new(&c, &p, &new);
        for mode in new.ends {
            *forms.entry(format!("{mode:?}")).or_insert(0) += 1;
        }
        mismatched += usize::from(new.ends[0] != new.ends[1]);
        boots += usize::from(new.boot);
        if new.ends != legacy.ends {
            assert_ne!(current.points, prev.points);
        }
        assert_eq!(current.points[0], prev.points[0]);
        assert_eq!(current.points[6..], prev.points[6..]);
        for (row, source) in current.points.iter().zip(&prev.points) {
            assert_eq!(row[3..=13], source[3..=13]);
            assert_eq!(row[19..=29], source[19..=29]);
        }
        for layers in current.points.windows(2) {
            assert!(layers[0].iter().zip(layers[1]).all(|(a, b)| a.y < b.y));
        }
        // Every original strip is still present exactly once, even when
        // two trims meet across the wrap on the right end.
        let mut skin = Geometry::default();
        current.body(&mut skin);
        current.insert(&mut skin);
        assert_eq!(skin.indices.len(), 32 * 8 * 6);
        let stats = audit::check(&o, &build_object(&o)).unwrap();
        assert!(stats.batches <= 3 && stats.triangles < 1024);
    }
    assert_eq!(forms.len(), 5);
    assert!(forms.values().all(|&count| count > 42));
    assert!(mismatched > 16 && boots > 48);
    eprintln!(
        "Side panels {forms:?}, differently fitted ends {mismatched}, reinforced bases {boots}"
    );
}
