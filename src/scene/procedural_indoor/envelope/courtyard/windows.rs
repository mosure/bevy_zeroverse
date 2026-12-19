//! High windows let the rooms behind a private garden borrow light without
//! opening the whole wall at eye level. Select at most one solid elevation.
use super::*;
use crate::scene::procedural_indoor::{
    architecture::facade::{Facade, Shade, WindowFrontage},
    envelope::EnvelopeProgram,
    layout::IndoorManifest,
};

/// A shade belongs on the interior side of an outdoor window.
pub(in super::super) fn exterior(f: &mut Facade) {
    f.shade = Shade::None;
    f.treatment = None;
    f.shade_coverage = 0.;
    f.shade_tilt = 0.;
}

pub(in super::super) fn clerestory(
    e: &mut EnvelopeProgram,
    scene: &IndoorManifest,
    thickness: f32,
    frontage_bias: f64,
) {
    let mut site = stream(scene.seed, u64::from_le_bytes(*b"YardCler"));
    let available = || {
        e.walls
            .iter()
            .enumerate()
            .filter(|(_, w)| w.facade.is_none() && w.open_frontage.is_none())
    };
    let chance = match available().count() {
        0 => return,
        1 => 0.12,
        2 => 0.39,
        _ => 0.76,
    };
    if !site.random_bool(chance) {
        return;
    }
    let Some((index, wall)) = available().choose(&mut site) else {
        return;
    };
    let a = e.footprint[wall.edge];
    let b = e.footprint[(wall.edge + 1) % e.footprint.len()];
    let height = e
        .ceiling_height(scene.room_size, a)
        .min(e.ceiling_height(scene.room_size, b));
    let span = a.distance(b);
    if height < 2.70 || span < 2. * thickness + 1.20 {
        return;
    }
    let seed = scene.seed.wrapping_add(wall.edge as u64 * 7919);
    let frontage = WindowFrontage::sample(seed, scene.layout, frontage_bias);
    let mut f = Facade::sample_edge(seed, span, height, thickness, frontage);
    let head = height - site.random_range(0.13..0.32);
    let sill = (head - site.random_range(0.58..1.28)).max(1.91);
    f.fit_clerestory(sill, head);
    exterior(&mut f);
    f.fit_wall_junctions(a, b, scene);
    if !f.openings.is_empty() {
        e.walls[index].facade = Some(f);
    }
}
