//! The back of a portable display and the hardware carrying it on the hinge axis.
use super::*;

mod cover;
mod hinges;
pub use cover::{CoverStyle, Inset, RearCover};
pub use hinges::{HingeAssembly, HingeFinish, HingeStyle};

pub(crate) const INTRODUCED: u32 = 357;

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Enclosure {
    pub rear_cover: RearCover,
    pub hinge: HingeAssembly,
}

impl LaptopProgram {
    /// Product-local dimensions in metres. Earlier manifests have a flat back
    /// and two fixed-width exposed barrels.
    pub fn enclosure(&self, o: &IndoorObject, version: u32) -> Option<Enclosure> {
        (o.kind == ObjectKind::Laptop && version >= INTRODUCED)
            .then(|| Enclosure::fit(o, self, &Housing::for_object(o), Deck::fit(o, self)))
    }
}

impl Enclosure {
    pub(super) fn fit(o: &IndoorObject, p: &LaptopProgram, housing: &Housing, deck: Deck) -> Self {
        let style = CoverStyle::sample(o, housing);
        Self {
            rear_cover: RearCover::fit(style, o, p, deck.height),
            hinge: HingeAssembly::fit(o, p),
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod capture_tests;
