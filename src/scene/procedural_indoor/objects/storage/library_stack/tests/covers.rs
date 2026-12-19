use super::*;
use crate::scene::procedural_indoor::envelope::ray_triangle;

#[test]
fn displays_use_both_aisles_and_the_catalogue_matches_the_visible_covers() {
    let mut seen = [BTreeSet::new(), BTreeSet::new()];
    let mut adjacent = 0;
    let mut old_duplicates = 0;
    for seed in 0..128 {
        let o = audit::fixture(ObjectKind::LibraryStack, seed);
        let stack = Stack::sample_at(&o, 500);
        let inv = stack.inventory(&o, 500);
        let old = stack.inventory(&o, 499);
        assert_eq!(inv.featured_books, old.featured_books);
        assert_eq!(inv.flat_folios, old.flat_folios);
        let slots: Vec<_> = inv.featured_jacket_slots(500).collect();
        assert_eq!(
            audit::program(&o)["featured_jacket_slots"],
            serde_json::json!(slots)
        );
        let mut mesh = Assembly::default();
        build(&mut mesh, &o, 500);
        let mut previous = [None, None];
        let mut used = [BTreeSet::new(), BTreeSet::new()];
        for ((title, slot), prior) in inv
            .featured_books
            .iter()
            .zip(slots)
            .zip(old.featured_jacket_slots(499))
        {
            assert_eq!(prior, jacket::slot(499, title.edition, false));
            let slot = slot.expect("select a printed title to face the aisle");
            let side = usize::from(title.side > 0);
            if let Some((last, old_slot)) = previous[side] {
                assert_ne!(last, slot);
                adjacent += 1;
                old_duplicates += usize::from(prior.is_some() && prior == old_slot);
            }
            previous[side] = Some((slot, prior));
            if used[side].len() == jacket::BOOK_EDITIONS {
                used[side].clear();
            }
            assert!(used[side].insert(slot));
            seen[side].insert(slot);

            // Trace through the front face of the assembled book, independent
            // of shelf iteration order and the inventory used by the exporter.
            let tf = title.book_transform();
            let normal = tf.rotation * Vec3::X;
            let eye = tf.translation + normal * (title.thickness_m * 0.5 + 0.01);
            let g = &mesh.parts[&(
                Surface::PrintedPaper,
                format!("books#finish{slot}#uv_local"),
            )];
            assert!(g.indices.as_chunks::<3>().0.iter().any(|t| {
                let tri = t.map(|i| Vec3::from_array(g.positions[i as usize]));
                ray_triangle(eye, -normal, tri).is_some_and(|t| (t - 0.01).abs() < 1e-5)
            }));
        }
    }
    assert!(seen.iter().all(|s| s.len() == jacket::BOOK_EDITIONS));
    assert!(adjacent > 80 && old_duplicates > 0);
}

#[test]
fn related_titles_keep_their_trim_and_occasional_copies_on_shelves_and_returns() {
    for next_edition_probability in [0., 0.48, 0.91] {
        let cell = Cell {
            left: -0.47,
            width: 0.94,
            floor: 0.35,
            height: 0.33,
            depth: 0.26,
            outer: 0.35,
            side: -1,
            next_edition_probability,
        };
        let (mut copies, mut printed, mut count) = (0, 0, 0);
        let mut old_long_runs = 0;
        let mut repeated_prints = [0; 2];
        for seed in 0..128 {
            let books = |version| {
                let mut row = Vec::new();
                cell.books(seed, 3, 0.92, version, |b| row.push(b));
                row
            };
            let row = books(500);
            let old = books(499);
            assert_eq!(row.len(), old.len());
            old_long_runs += old
                .chunk_by(|a, b| a.jacket_slot == b.jacket_slot)
                .filter(|group| group.len() >= 4 && group[0].jacket_slot.is_some())
                .count();
            for (total, group) in repeated_prints.iter_mut().zip([&old, &row]) {
                *total += group
                    .windows(2)
                    .filter(|p| p[0].jacket_slot.is_some() && p[0].jacket_slot == p[1].jacket_slot)
                    .count();
            }
            for ((book, previous), replay) in row.iter().zip(old).zip(books(500)) {
                assert_eq!(
                    (book.edition, book.size, book.tf),
                    (previous.edition, previous.size, previous.tf)
                );
                assert_eq!(
                    previous.jacket_slot,
                    jacket::slot(499, previous.edition, false)
                );
                assert_eq!(book.jacket_slot, replay.jacket_slot);
                printed += usize::from(book.jacket_slot.is_some());
                count += 1;
            }
            for run in row.chunk_by(|a, b| {
                if let Some(slot) = a.jacket_slot {
                    b.jacket_slot == Some(slot)
                } else {
                    b.jacket_slot.is_none() && a.edition == b.edition
                }
            }) {
                assert!(run.len() <= 3);
                if run.len() > 1 {
                    assert!(run.iter().all(|b| b.edition == run[0].edition));
                    copies += run.len() - 1;
                }
            }
        }
        eprintln!("next edition {next_edition_probability}, volumes={count}, printed={printed}, adjacent prints={repeated_prints:?}, old long runs={old_long_runs}, copies={copies}");
        assert!(repeated_prints[1] < repeated_prints[0]);
        if next_edition_probability <= 0.48 {
            assert!(old_long_runs > 0);
        }
        assert!(copies > 0 && printed * 3 > count * 2 && printed * 10 < count * 9);
    }
}
