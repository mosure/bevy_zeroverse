//! Bind the fitted library collection without changing the packing stream.
//! The edition still controls trim, spine tooling and plain cover stock.
use super::{jacket, stream, FeaturedBook, Rng};
use rand_chacha::ChaCha8Rng;

const INTRODUCED: u32 = 500;

/// The two aisles are curated independently. Stack inventory and mesh
/// construction visit faces in the same bay, side and level order.
pub(super) struct Display([jacket::BookRun; 2]);

impl Display {
    pub(super) fn new() -> Self {
        Self(std::array::from_fn(|_| jacket::BookRun::new()))
    }

    pub(super) fn for_title(&mut self, book: &FeaturedBook, version: u32) -> Option<usize> {
        if version < INTRODUCED {
            return jacket::slot(version, book.edition, false);
        }
        self.0[usize::from(book.side > 0)].cycle(book.edition, true)
    }
}

/// A series may share a binding without being a row of identical copies.
/// The short repeats also apply to tilted volumes on a return cart.
pub(super) struct Row {
    prints: jacket::BookRun,
    ink: ChaCha8Rng,
    repeat_chance: f64,
    last_edition: Option<u64>,
    last_jacket: Option<usize>,
    copies: u8,
}

impl Row {
    pub(super) fn new(seed: u64, index: u64) -> Self {
        let mut ink = stream(seed, u64::from_le_bytes(*b"LibWraps") + index);
        Self {
            prints: jacket::BookRun::new(),
            repeat_chance: ink.random_range(0.08..0.42),
            ink,
            last_edition: None,
            last_jacket: None,
            copies: 0,
        }
    }

    pub(super) fn for_spine(&mut self, edition: u64, version: u32) -> Option<usize> {
        if version < INTRODUCED {
            return jacket::slot(version, edition, false);
        }
        let related = self.last_edition == Some(edition);
        if related && self.copies < 3 && self.ink.random_bool(self.repeat_chance) {
            self.copies += 1;
            return self.last_jacket;
        }
        let seed = if related { self.ink.random() } else { edition };
        // Two unprinted books of the same edition are visually identical.
        self.last_jacket = self
            .prints
            .cycle(seed, related && self.last_jacket.is_none());
        self.last_edition = Some(edition);
        self.copies = 1;
        self.last_jacket
    }
}
