//! Wall hardware in a local +Z facing frame. Recesses are inset dark geometry.
use super::*;

/// Root-to-wall offset. Geometry rear faces differ for plates and clock cases.
/// A millimetre gap avoids coplanar faces while retaining a plausible mounting.
pub(crate) fn mount_offset(o: &IndoorObject) -> Option<f32> {
    let fraction = match o.kind {
        ObjectKind::WallArt if presentation::artwork::stand::applies(o) => return None,
        ObjectKind::Display
        | ObjectKind::VideoBar
        | ObjectKind::Whiteboard
        | ObjectKind::WallArt
        | ObjectKind::ProjectionScreen
        | ObjectKind::WallShelf
        | ObjectKind::NoticeBoard
        | ObjectKind::WallSconce
        | ObjectKind::HandwashBasin
        | ObjectKind::DrinkingFountain
        | ObjectKind::BasketballGoal
        | ObjectKind::FireExtinguisher
        | ObjectKind::FirePullStation
        | ObjectKind::Thermostat => 0.5,
        ObjectKind::PlantingBed if super::super::plants::bed::wall::stock(o).is_some() => 0.5,
        ObjectKind::ExitSign
            if equipment::signals::exit::mount(o) == equipment::signals::exit::ExitMount::Wall =>
        {
            0.5
        }
        ObjectKind::StringLights if !equipment::signals::strings::suspended(o) => 0.5,
        ObjectKind::FireAlarm => {
            if o.variant % 4 == 3 {
                0.46
            } else {
                0.5
            }
        }
        ObjectKind::Speaker if !o.solid && o.support.is_none() => {
            return Some(accessories::speaker::case_depth(o) * 0.5 + 0.001);
        }
        ObjectKind::ConferenceCamera if o.variant == equipment::conferencing::WALL => 0.5,
        ObjectKind::Clock => return Some(0.001 - clocks::case_planes(o).0),
        ObjectKind::WallOutlet | ObjectKind::LightSwitch => 0.35,
        _ => return None,
    };
    Some(o.size.z * fraction + 0.001)
}

mod fixtures;
pub(crate) mod plate;
mod receptacles;
pub mod switches;
pub(crate) use super::electrical::installed_variant;
pub use super::electrical::OutletFace;
pub mod thermostat;
pub(super) fn fixture(a: &mut Assembly, o: &IndoorObject, version: u32) {
    if o.kind == ObjectKind::Thermostat {
        thermostat::build(a, o);
    } else {
        fixtures::build(a, o, version);
    }
}
pub(crate) use fixtures::outlet_port_local;
pub use fixtures::{parameters, FixtureProgram};
pub use receptacles::OutletBank;
