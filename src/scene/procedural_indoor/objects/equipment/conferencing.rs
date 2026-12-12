//! Passive room AV hardware. These meshes share product stock across RGB,
//! semantic and geometric captures and never register an optical camera.
use super::*;
use crate::scene::procedural_indoor::{
    geometry::Geometry,
    materials::{
        input_housing::{Housing, LidStock},
        speaker,
    },
};
mod array;
mod camera;
pub(crate) use array::Construction;
pub use array::{Array, ArrayForm};
pub use camera::{Head, HeadForm};
pub(crate) const VERSION: u32 = 413;
pub(crate) const WALL: u32 = 0;
pub(crate) const DISPLAY_TOP: u32 = 1;

pub(crate) fn dimensions(kind: ObjectKind, seed: u64, mount: u32) -> Vec3 {
    match kind {
        ObjectKind::ConferenceCamera => camera::dimensions(seed, mount),
        ObjectKind::TableMicrophoneArray | ObjectKind::CeilingMicrophoneArray => {
            array::stock(kind, seed).1
        }
        _ => unreachable!("not meeting equipment"),
    }
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, version: u32) {
    if o.kind == ObjectKind::ConferenceCamera {
        camera::build(a, o);
    } else {
        array::build(a, o, version);
    }
}

#[cfg(test)]
mod tests;
