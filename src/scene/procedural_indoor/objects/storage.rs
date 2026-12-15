//! Compartment programs shared by cabinet geometry, contents and motion.
use super::*;
pub mod bookcase;
mod cabinet;
mod fronts;
pub mod library_stack;
pub(crate) use fronts::hinged;
mod program;
pub use program::{parameters, CabinetBay, ShelfProgram};

/// A wall-backed installation reserves the aisle in front of it. The low
/// variant bits keep their ordinary furniture meaning in archived manifests.
pub(crate) const WALL_VERSION: u32 = 467;
pub(crate) const WALL_UNIT: u32 = 1 << 8;

pub(crate) fn wall_unit(o: &IndoorObject) -> bool {
    matches!(o.kind, ObjectKind::Bookcase | ObjectKind::Cabinet) && o.variant & WALL_UNIT != 0
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, version: u32) {
    match o.kind {
        ObjectKind::Bookcase => bookcase::build(a, o, version),
        ObjectKind::LibraryStack => library_stack::build(a, o, version),
        ObjectKind::Cabinet => cabinet::build(a, o, version),
        _ => unreachable!("storage construction routed a non-storage object"),
    }
}

/// Record only visible compartments. Keep serialization out of mesh generation.
pub(super) fn inventory(o: &IndoorObject, case: &bookcase::BookcaseProgram) -> serde_json::Value {
    let mut stock =
        bookcase::contents::Inventory::new(o, case, super::super::layout::GENERATOR_VERSION);
    let mut cells = Vec::new();
    for (bay, b) in case.bays.iter().enumerate() {
        for level in 0..b.levels.len() - 1 {
            cells.push(
                serde_json::json!({"bay":bay, "level":level, "items":stock.shelf(bay,level)}),
            );
        }
    }
    cells.into()
}

pub(super) fn cabinet_inventory(o: &IndoorObject, p: &ShelfProgram) -> serde_json::Value {
    let (inside, case) = cabinet::content_program(o, p);
    inventory(&inside, &case)
}

#[cfg(test)]
mod tests;
