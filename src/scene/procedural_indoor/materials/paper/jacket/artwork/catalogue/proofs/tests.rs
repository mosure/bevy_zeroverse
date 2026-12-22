use super::*;

#[test]
fn earlier_wording_can_be_kept_without_colliding_with_a_later_book() {
    let mut changed = 0;
    let mut unchanged = 0;
    for seed in 0..4096 {
        let original = std::array::from_fn(|i| proposed(seed, FIRST + i, DISTINCT_TITLES));
        let mut words = original;
        let fixes = resolve(seed, &mut words);
        let mut earlier = Proofs::new(seed, DISTINCT_TITLES - 1);
        let mut requested = Proofs::new(seed, DISTINCT_TITLES);
        for i in (0..BOOK_EDITIONS).rev() {
            let slot = FIRST + i;
            assert_eq!(earlier.correction(slot), None);
            let conflict = original[..i].contains(&original[i]);
            assert_eq!(fixes[i].is_some(), conflict);
            assert_eq!(requested.correction(slot), fixes[i]);
            assert_eq!(
                Proofs::new(seed, DISTINCT_TITLES).correction(slot),
                fixes[i]
            );
            assert_eq!(fixes[i].map_or(original[i], Correction::title), words[i]);
            assert!(!words[..i].contains(&words[i]));
            if conflict {
                changed += 1;
                assert!(!original.contains(&words[i]));
            } else {
                unchanged += 1;
                assert_eq!(words[i], original[i]);
            }
        }
        assert!(earlier.corrections.is_none());
    }
    assert!(changed > 100 && unchanged > 30_000);
}

#[test]
fn a_full_subject_fits_without_repeats_or_retrying() {
    for (a, b) in SUBJECTS {
        for seed in 0..16 {
            let mut titles = [[a[0], b[0]]; BOOK_EDITIONS];
            resolve(seed, &mut titles);
            for (i, pair) in titles.iter().enumerate() {
                assert!(a.contains(&pair[0]) && b.contains(&pair[1]));
                assert!(!titles[..i].contains(pair));
            }
        }
    }
}

#[test]
fn proofs_are_lazy_and_writing_pads_keep_their_own_labels() {
    let mut proofs = Proofs::new(17, DISTINCT_TITLES);
    for i in (0..=FIRST).chain(FIRST + BOOK_EDITIONS..END + 1) {
        assert!(proofs.correction(i).is_none());
    }
    assert!(proofs.corrections.is_none());
}

#[test]
fn two_weather_data_spines_now_differ_in_the_actual_ink() {
    let room = 7_500_557;
    let first = FIRST + 5;
    let later = FIRST + 7;
    let original = ["WEATHER", "DATA"];
    assert_eq!(proposed(room, first, DISTINCT_TITLES), original);
    assert_eq!(proposed(room, later, DISTINCT_TITLES), original);
    let mut proofs = Proofs::new(room, DISTINCT_TITLES);
    let correction = proofs.correction(later).unwrap();
    assert_ne!(correction.title(), original);
    assert!(proofs.correction(first).is_none());
    for slot in FIRST..END {
        let seed = variants::content_seed(room, Surface::PrintedPaper, slot);
        let notebook = slot >= FIRST + BOOK_EDITIONS;
        let (a, accent) = print(seed, notebook, DISTINCT_TITLES - 1, None);
        let (b, after) = print(seed, notebook, DISTINCT_TITLES, proofs.correction(slot));
        assert_eq!(accent, after);
        assert_eq!(a != b, slot == later);
        if slot == later {
            // The copy on both the spine and the front must be updated.
            const ROW: usize = 256 * 4;
            let edits = |lo: usize, hi: usize| {
                a.as_chunks::<ROW>()
                    .0
                    .iter()
                    .zip(b.as_chunks::<ROW>().0)
                    .any(|(a, b)| a[lo * 4..hi * 4] != b[lo * 4..hi * 4])
            };
            assert!(!edits(0, BACK_END as usize));
            assert!(edits(BACK_END as usize, FRONT_START as usize));
            assert!(edits(FRONT_START as usize, 256));
        }
    }
}
