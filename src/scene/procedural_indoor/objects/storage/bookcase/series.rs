//! A matched set can be several titles in a publisher's format, a run
//! of indexed volumes, or a few copies of the same manual. Resolve ink
//! after fitting the books so it cannot change placement or the lean.
use super::{contents::Content, shelf_set, stream, Rng};
use crate::scene::procedural_indoor::materials::paper::jacket::BookRun;

/// Compute the reading order from the fitted row. Some runs are packed
/// from the right, so array order alone would reverse their spine labels.
fn indices(row: &[Content], ink: &mut impl Rng) -> impl Iterator<Item = char> {
    let n = row.len() as u8;
    let backward = row[0].position.x > row[row.len() - 1].position.x;
    let first = if n <= 9 && ink.random_bool(0.71) {
        b'1'
    } else {
        ink.random_range(b'A'..=b'Z' + 1 - n)
    };
    (0..n).map(move |i| char::from(first + if backward { n - 1 - i } else { i }))
}

pub(super) fn dress(row: &mut [Content], version: u32) {
    dress_with(row, version, BookRun::new());
}

pub(super) fn dress_with(row: &mut [Content], version: u32, mut prints: BookRun) {
    if row.is_empty() {
        return;
    }
    if row[0].file.is_some() {
        if version >= shelf_set::VERSION {
            let mut ink = stream(row[0].seed, u64::from_le_bytes(*b"FileTabs"));
            if ink.random_bool(0.43) {
                let order = indices(row, &mut ink);
                for (file, code) in row.iter_mut().zip(order) {
                    if file.file.is_some_and(|f| f.has_insert()) {
                        file.series_mark = Some(code);
                    }
                }
            }
        }
        return;
    }
    let reverse = row[0].seed >> 63 != 0;
    let sets = row.chunk_by_mut(|a, b| a.edition.is_some() && a.edition == b.edition);
    let finish = |books: &mut [Content]| {
        if version >= shelf_set::VERSION && books.len() > 1 {
            let mut ink = stream(books[0].edition.unwrap(), u64::from_le_bytes(*b"FolioSet"));
            // Matching duplicates are useful for short textbook runs. Preserve
            // identical sizing and cover stock even when the contents differ.
            if books.len() > 3 || !ink.random_bool(0.18) {
                let indexed = ink.random_bool(0.36);
                let order = indices(books, &mut ink);
                for (book, code) in books.iter_mut().zip(order) {
                    if !indexed {
                        book.jacket_slot = prints.take(book.seed);
                    }
                    if book.jacket_slot.is_none() {
                        // Inlay on the existing binding. A printed title and
                        // an index never compete for the same spine face.
                        book.series_mark = Some(code);
                    }
                }
                return;
            }
        }
        let slot = prints.take(books[0].edition.unwrap_or(books[0].seed));
        for book in books {
            book.jacket_slot = slot;
        }
    };
    // Either end can exhaust the room's print stock in a long row.
    if reverse {
        sets.rev().for_each(finish);
    } else {
        sets.for_each(finish);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::prelude::*;
    use std::collections::BTreeSet;

    #[test]
    fn coordinated_trim_can_hold_distinct_titles_or_ordered_marks() {
        let mut duplicates = 0;
        let mut titles = 0;
        let mut numbered = 0;
        let mut letters = 0;
        for seed in 0..384_u64 {
            let n = (seed % 10 + 2) as usize;
            let direction = if seed % 3 == 0 { -1. } else { 1. };
            let mut set = (0..n)
                .map(|i| {
                    let mut book = Content::upright_book(
                        seed * 13 + i as u64,
                        Vec3::new(0.03, 0.23, 0.16),
                        Vec3::X * (direction * i as f32 * 0.033),
                        0.,
                    );
                    book.edition = Some(seed);
                    book
                })
                .collect::<Vec<_>>();
            let mut old = set.clone();
            dress(&mut old, shelf_set::VERSION - 1);
            assert!(old
                .iter()
                .all(|b| b.series_mark.is_none() && b.jacket_slot == old[0].jacket_slot));
            dress(&mut set, shelf_set::VERSION);
            if direction < 0. {
                set.reverse();
            }
            let distinct: BTreeSet<_> =
                set.iter().map(|b| (b.jacket_slot, b.series_mark)).collect();
            if distinct.len() == 1 {
                assert!(n <= 3);
                duplicates += 1;
                continue;
            }
            assert_eq!(distinct.len(), n);
            assert!(set
                .iter()
                .all(|b| b.jacket_slot.is_some() != b.series_mark.is_some()));
            if set.iter().all(|b| b.series_mark.is_some()) {
                let start = set[0].series_mark.unwrap() as u8;
                numbered += usize::from(start.is_ascii_digit());
                letters += usize::from(start.is_ascii_alphabetic());
                for (i, book) in set.iter().enumerate() {
                    assert_eq!(book.series_mark, Some(char::from(start + i as u8)));
                }
            } else {
                titles += 1;
            }
        }
        assert!(duplicates > 3 && titles > 140 && numbered > 35 && letters > 25);
    }
}
