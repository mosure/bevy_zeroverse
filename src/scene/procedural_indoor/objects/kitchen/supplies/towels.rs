//! A cut of cloth can be folded on a work surface, rolled on a changing bench,
//! or threaded through a drawer pull. Each has its own support condition.
use super::*;
use crate::scene::procedural_indoor::objects::tables::LinenWeave;

mod drape;
mod loose;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod optical;
mod sheet;
#[cfg(test)]
mod tests;
pub(crate) use drape::Drape;
pub use loose::{Fold, Towel};
pub(crate) const VERSION: u32 = 381;
const ROLLED: u32 = 1 << 20;

pub(crate) fn weave(o: &IndoorObject) -> LinenWeave {
    let mut r = stream(
        o.finish_seed.unwrap_or(o.seed),
        u64::from_le_bytes(*b"TowlYarn"),
    );
    match r.random_range(0..12) {
        0..=3 => LinenWeave::Plain,
        4..=6 => LinenWeave::Herringbone,
        7..=9 => LinenWeave::AwningStripe,
        _ => LinenWeave::BistroCheck,
    }
}

pub(crate) fn has_drying_towel(o: &IndoorObject, p: &KitchenProgram) -> bool {
    o.kind == ObjectKind::KitchenCounter
        && !is_island(o)
        && !p.counter_doors
        && matches!(p.handles, 0 | 2)
        && o.seed.is_multiple_of(3)
}

pub(crate) fn installed_weave(o: &IndoorObject, version: u32) -> Option<LinenWeave> {
    if version < VERSION {
        return None;
    }
    match o.kind {
        ObjectKind::KitchenTowel => Some(weave(o)),
        ObjectKind::KitchenCounter
            if o.seed.is_multiple_of(3) && has_drying_towel(o, &parameters(o)) =>
        {
            Some(weave(o))
        }
        _ => None,
    }
}

/// Set the finished roll dimensions before bench or compartment support and collision checks.
pub(crate) fn dress_changing_towel(o: &mut IndoorObject) {
    let mut r = stream(o.seed, u64::from_le_bytes(*b"BenchRol"));
    if !r.random_bool(0.41) {
        return;
    }
    let diameter = r.random_range(0.083_f32..0.144).min(o.size.z);
    o.size.y = diameter * r.random_range(0.80..0.94);
    o.size.z = diameter;
    o.variant |= ROLLED;
}
