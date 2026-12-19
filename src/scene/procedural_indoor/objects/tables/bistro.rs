//! Outdoor table stock. The shade is a separate installation so its
//! overhanging canvas doesn't turn into a solid, two-metre-tall tabletop.
use super::*;
use crate::scene::procedural_indoor::{
    envelope::courtyard::OPEN_EDGE_VERSION,
    layout::{IndoorLayout, IndoorManifest},
};

mod shade;
pub(crate) use shade::Shade;

pub(crate) const PLAIN: u32 = 0x0c43;
pub(crate) const SHADED: u32 = 0x0c44;
pub(crate) const CANOPY_CLEARANCE: f32 = 0.035;
const SOCKET_RADIUS: f32 = 0.062;

pub(crate) fn applies(o: &IndoorObject) -> bool {
    o.kind == ObjectKind::Table && matches!(o.variant, PLAIN | SHADED)
}

pub(super) fn specify(o: &IndoorObject, p: &mut TableProgram) {
    let mut r = stream(
        o.finish_seed.unwrap_or(o.seed),
        u64::from_le_bytes(*b"PatioSet"),
    );
    p.top_surface = match r.random_range(0..8) {
        0..=2 => Surface::Ceramic,
        3 => Surface::Plastic,
        4 => Surface::Concrete,
        _ => Surface::Wood,
    };
    p.frame_surface = Surface::Metal;
    p.support = 2;
    p.outline_exponent = match r.random_range(0..10) {
        0..=4 => 2.,
        5..=6 => r.random_range(2.4..4.0),
        _ => r.random_range(6.0..21.),
    };
    p.taper = 0.;
    p.boat_blend = 0.;
    p.capsule_blend = 0.;
    p.polygon_blend = 0.;
    p.top_thickness = r.random_range(0.026..0.041);
    p.edge_bevel = r.random_range(0.003..0.008);
    p.pedestal_radius = r.random_range(0.046..0.073);
    p.pedestal_base_radius = r.random_range(0.25..0.345);
}

pub(crate) fn socket_clear(lo: Vec2, hi: Vec2, margin: f32) -> bool {
    // A supported box can pass beside the socket but never through it.
    let gap = lo.max(-hi).max(Vec2::ZERO);
    gap.length_squared() > (SOCKET_RADIUS + margin).powi(2)
}

pub(crate) fn installations(
    scene: &IndoorManifest,
) -> impl Iterator<Item = (&IndoorObject, Shade)> {
    let enabled =
        scene.layout == IndoorLayout::Courtyard && scene.generator_version >= OPEN_EDGE_VERSION;
    let objects = if enabled {
        scene.objects.as_slice()
    } else {
        &[]
    };
    objects
        .iter()
        .filter(|o| o.kind == ObjectKind::Table && o.variant == SHADED && !o.neighbor)
        .map(|o| (o, Shade::stock(o)))
}

#[cfg(test)]
mod tests;
