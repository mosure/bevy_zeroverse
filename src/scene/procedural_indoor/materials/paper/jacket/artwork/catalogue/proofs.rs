//! Proof the eight book titles together, even for a sparse print request.
//! Different editions can independently pick the same two words. Copies
//! intentionally sharing one edition still share its lettering.
use super::*;

const DISTINCT_TITLES: u32 = 576;
const PAIRS: usize = 3 * 3;
const _: () = assert!(BOOK_EDITIONS <= PAIRS && SUBJECTS.len() <= u8::MAX as usize);

/// A small index carried to the print worker. Keep the jacket's original
/// seed for the layout, illustration, binding stock and varnish.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Correction {
    subject: u8,
    pair: u8,
}

impl Correction {
    pub(crate) fn title(self) -> Title {
        let (first, second) = SUBJECTS[self.subject as usize];
        let i = self.pair as usize;
        [first[i / 3], second[i % 3]]
    }
}

pub(crate) struct Proofs {
    material_seed: u64,
    version: u32,
    corrections: Option<[Option<Correction>; BOOK_EDITIONS]>,
}

impl Proofs {
    pub(crate) fn new(material_seed: u64, version: u32) -> Self {
        Self {
            material_seed,
            version,
            corrections: None,
        }
    }

    pub(crate) fn correction(&mut self, slot: usize) -> Option<Correction> {
        // The first edition always keeps its own headline. A room with
        // stationery, notebooks or just that one book needs no proof run.
        if self.version < DISTINCT_TITLES || !(FIRST + 1..FIRST + BOOK_EDITIONS).contains(&slot) {
            return None;
        }
        self.corrections
            .get_or_insert_with(|| proofread(self.material_seed, self.version))[slot - FIRST]
    }
}

fn proposed(material_seed: u64, slot: usize, version: u32) -> Title {
    let seed = variants::content_seed(material_seed, Surface::PrintedPaper, slot);
    let mut ink = stream(seed, u64::from_le_bytes(*b"BookInks"));
    let (_, _, original) = heading(&mut ink, false);
    title(seed, version, false, original)
}

fn proofread(material_seed: u64, version: u32) -> [Option<Correction>; BOOK_EDITIONS] {
    let mut words = std::array::from_fn(|i| proposed(material_seed, FIRST + i, version));
    resolve(material_seed, &mut words)
}

fn resolve(seed: u64, words: &mut [Title; BOOK_EDITIONS]) -> [Option<Correction>; BOOK_EDITIONS] {
    std::array::from_fn(|i| {
        let old = words[i];
        if !words[..i].contains(&old) {
            return None;
        }
        let mut r = stream(seed, u64::from_le_bytes(*b"BookCopy") ^ i as u64);
        let subject = SUBJECTS
            .iter()
            .position(|(a, b)| a.contains(&old[0]) && b.contains(&old[1]))
            .unwrap_or_else(|| r.random_range(0..SUBJECTS.len()));
        // A subject has nine different word pairs. The other seven editions
        // cannot exhaust them. Reserve later originals too, so a correction
        // cannot force an otherwise distinct title to change.
        let start = r.random_range(0..PAIRS);
        for offset in 0..PAIRS {
            let new = Correction {
                subject: subject as u8,
                pair: ((start + offset) % PAIRS) as u8,
            };
            let candidate = new.title();
            if !words.contains(&candidate) {
                words[i] = candidate;
                return Some(new);
            }
        }
        None
    })
}

#[cfg(test)]
mod tests;
