use super::*;

#[test]
fn adjustable_decks_fit_the_case_and_can_differ_across_a_shared_spine() {
    let version = shelving::INTRODUCED;
    let mut matched = 0;
    let mut independent = 0;
    let mut different_counts = 0;
    let mut finishes = BTreeSet::new();
    for seed in 0..192 {
        let o = audit::fixture(ObjectKind::LibraryStack, seed);
        let stack = Stack::sample_at(&o, version);
        let old = Stack::sample_at(&o, version - 1);
        let legacy = old.inventory(&o, version - 1);
        assert!(legacy.flat_folios.is_empty());
        assert!(legacy
            .shelf_faces
            .iter()
            .all(|f| f.centers_m == legacy.shelf_faces[0].centers_m));
        let faces = stack.shelf_faces(&o, version);
        assert_eq!(faces.len(), 2 * stack.bays);
        finishes.insert((stack.open_ends, stack.frame == Surface::Wood));
        for (bay, pair) in faces.as_chunks::<2>().0.iter().enumerate() {
            let [a, b] = pair;
            assert_eq!((a.bay, a.side, b.bay, b.side), (bay, -1, bay, 1));
            for face in pair {
                let decks = &face.centers_m;
                let t = stack.board_m;
                assert_eq!(decks[0], stack.base_m + 0.5 * t);
                assert!((decks.last().unwrap() + 0.5 * t - o.size.y).abs() < 1e-5);
                assert!((stack.levels..=stack.levels + 1).contains(&decks.len()));
                for (level, ends) in decks.windows(2).enumerate() {
                    let cell = face.cell(&stack, o.size, level);
                    assert!((cell.floor - ends[0] - 0.5 * t).abs() < 1e-5);
                    assert!((cell.floor + cell.height + 0.5 * t - ends[1]).abs() < 1e-5);
                    assert!(cell.height >= 0.185 - 1e-5);
                }
            }
            matched += usize::from(a.centers_m == b.centers_m);
            independent += usize::from(a.centers_m != b.centers_m);
            different_counts += usize::from(a.centers_m.len() != b.centers_m.len());
        }
    }
    assert!(matched > 65 && independent > 65 && different_counts > 10);
    assert_eq!(finishes.len(), 4);
}

#[test]
fn folio_piles_rest_on_each_other_and_leave_room_for_the_standing_collection() {
    let version = shelving::INTRODUCED;
    let mut exposed_covers = BTreeSet::new();
    let mut with_feature = 0;
    let mut layered = 0;
    for seed in 0..256 {
        let o = audit::fixture(ObjectKind::LibraryStack, seed);
        let stack = Stack::sample_at(&o, version);
        let inv = stack.inventory(&o, version);
        for face in &inv.shelf_faces {
            for level in 0..face.centers_m.len() - 1 {
                let cell = face.cell(&stack, o.size, level);
                // Remove the space claimed by the bookrest first. All cover corners
                // must still lie on the available part of this side of the deck.
                let mut clear = cell;
                let feature = display::Selection::for_stack(&o, version)
                    .and_then(|s| s.fit(o.seed, face.bay, level, &mut clear));
                let mut floor = cell.floor;
                let mut previous: Option<&FlatFolio> = None;
                let mut pile_min = f32::INFINITY;
                let mut pile_max = f32::NEG_INFINITY;
                for book in inv
                    .flat_folios
                    .iter()
                    .filter(|b| (b.bay, b.side, b.level) == (face.bay, face.side, level))
                {
                    let tf = book.transform();
                    let size = book.book_size_m;
                    assert!((book.center_m.y - 0.5 * size.x - floor).abs() < 1e-5);
                    assert!((tf.rotation * Vec3::Z).z * f32::from(face.side) > 0.95);
                    assert!(((tf.rotation * Vec3::X).y > 0.999) == book.front_up);
                    for h in [-0.5, 0.5] {
                        for d in [-0.5, 0.5] {
                            let p = tf.transform_point(Vec3::new(0., h * size.y, d * size.z));
                            assert!(p.x >= clear.left && p.x <= clear.left + clear.width);
                            let z = p.z * f32::from(face.side);
                            assert!(z >= cell.outer - cell.depth && z <= cell.outer);
                            pile_min = p.x.min(pile_min);
                            pile_max = p.x.max(pile_max);
                        }
                    }
                    if let Some(lower) = previous {
                        let point =
                            lower.transform().rotation.inverse() * (book.center_m - lower.center_m);
                        assert!(
                            point.y.abs() < lower.book_size_m.y * 0.5
                                && point.z.abs() < lower.book_size_m.z * 0.5
                        );
                        layered += 1;
                    }
                    exposed_covers.insert((face.side, book.front_up));
                    floor += size.x;
                    previous = Some(book);
                }
                if previous.is_none() {
                    continue;
                }
                with_feature += usize::from(feature.is_some());
                assert!(floor < cell.floor + cell.height);
                let mut standing = cell;
                Stocking::for_stack(&o, version).fit(o.seed, face, level, &mut standing, |_| {});
                assert!(standing.width >= 0.05);
                assert!(pile_max < standing.left || pile_min > standing.left + standing.width);
                standing.books(
                    o.seed,
                    standing.index(face.bay, level),
                    stack.fill,
                    version,
                    |b| {
                        let half_span = ((b.tf.rotation * Vec3::X).x.abs() * b.size.x
                            + (b.tf.rotation * Vec3::Y).x.abs() * b.size.y)
                            * 0.5;
                        assert!(
                            b.tf.translation.x - half_span > pile_max
                                || b.tf.translation.x + half_span < pile_min
                        );
                    },
                );
            }
        }
    }
    assert!(layered > 100 && with_feature > 5);
    assert_eq!(exposed_covers.len(), 4);
}
