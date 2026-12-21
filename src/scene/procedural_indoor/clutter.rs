pub mod beverages;
pub mod microphone;
pub(crate) mod napkin;
pub mod pen_holder;
pub(crate) mod tabletop;
#[cfg(test)]
mod tests;
use super::{
    layout::{stream, IndoorObject, ObjectKind},
    materials::Surface,
    objects::Assembly,
};
use bevy::prelude::*;
use rand::Rng;

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, version: u32) {
    match o.kind {
        ObjectKind::TableNapkin => napkin::Napkin::for_object(o).build(a, o.size),
        ObjectKind::DrinkingGlass => beverages::glassware::build(a, o, version),
        ObjectKind::Mug | ObjectKind::CoffeeCup | ObjectKind::WaterBottle | ObjectKind::SodaCan => {
            beverages::build(a, o, version)
        }
        ObjectKind::Notepad | ObjectKind::Pencil | ObjectKind::Microphone | ObjectKind::Phone => {
            tabletop::build(a, o, version)
        }
        ObjectKind::PenHolder => pen_holder::build(a, o, version),
        _ => unreachable!("non-clutter object"),
    }
}
