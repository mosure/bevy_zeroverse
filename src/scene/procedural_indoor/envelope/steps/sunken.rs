//! Construction dimensions for a recessed seating or activity bay. The main
//! floor beside a narrower stair forms the returns of the opening.
use super::{stream, IndoorManifest};
use crate::scene::procedural_indoor::{
    layout::{ArchitectureStyle, IndoorLayout},
    materials::Surface,
};
use bevy::prelude::*;
use rand::Rng;

/// Conditional on a proposed depression. Public programs use their envelope
/// proposal for structural spacing, then install their own final floor.
pub(in crate::scene::procedural_indoor::envelope) fn permits_bay(
    room: &IndoorManifest,
    lo: Vec2,
    hi: Vec2,
) -> bool {
    if room.layout.is_public() {
        return true;
    }
    let zone = room
        .program
        .as_ref()
        .and_then(|p| p.zone_containing(lo, hi));
    let activity = zone.map_or(room.layout, |z| z.activity);
    if room.layout.is_kitchen()
        || activity.is_kitchen()
        || (room.program.is_some() && zone.is_none())
    {
        return false;
    }
    let base = match activity {
        IndoorLayout::Lounge => 1.,
        IndoorLayout::Reception | IndoorLayout::Studio => 0.72,
        IndoorLayout::Library | IndoorLayout::Breakroom => 0.48,
        IndoorLayout::Coworking | IndoorLayout::Training | IndoorLayout::Conference => 0.38,
        IndoorLayout::Workshop => 0.12,
        _ => 0.24,
    };
    // A collaboration or reading nook can occupy a floor otherwise devoted
    // to desks. Use the same continuous activity mixture as its furnishings.
    let seating = zone
        .and_then(|z| z.composition.as_ref())
        .map_or(0., |mix| mix.weights[2]);
    let share = base + (1. - base) * seating;
    stream(room.seed, u64::from_le_bytes(*b"SunkenRm")).random_bool(f64::from(share))
}

pub(super) struct BaySection {
    pub upper_landing: f32,
    pub lower_landing: f32,
    pub clear_width: f32,
    pub retaining_surface: Surface,
    stair_width: Option<f32>,
    cross_fraction: f32,
}

impl BaySection {
    pub fn sample(room: &IndoorManifest, risers: usize) -> Self {
        let mut rng = stream(room.seed, u64::from_le_bytes(*b"SunkenFt"));
        Self {
            upper_landing: rng.random_range(0.98..1.32),
            lower_landing: rng.random_range(0.96..1.23),
            clear_width: rng.random_range(0.92..1.12),
            // A single step is a threshold along the full bay front. Multi-step
            // bays may have a broad terraced front or a narrower flight.
            stair_width: (risers > 1 && rng.random_bool(0.73))
                .then(|| rng.random_range(1.16..1.72)),
            cross_fraction: rng.random_range(0.0..1.0),
            retaining_surface: match room.architecture_style {
                ArchitectureStyle::Timber => [Surface::Wood, Surface::Paint, Surface::Wood],
                ArchitectureStyle::Industrial => {
                    [Surface::Concrete, Surface::Paint, Surface::Concrete]
                }
                _ => [Surface::Paint, Surface::Wood, Surface::Ceramic],
            }[rng.random_range(0..3)],
        }
    }

    pub fn fits(&self, depth: f32, width: f32) -> bool {
        depth >= self.lower_landing + 0.70 && width >= 1.85 && depth * width >= 3.6
    }

    pub fn stair_span(&self, full: Vec2) -> Vec2 {
        let Some(width) = self.stair_width else {
            return full;
        };
        let spare = full.y - full.x - width;
        if spare < 0.42 {
            return full;
        }
        // Finish to the side wall of the bay when a cut would leave a thin
        // projecting strip. Otherwise both returns have usable material width.
        let left = spare * self.cross_fraction;
        if left < 0.36 {
            Vec2::new(full.x, full.x + width)
        } else if spare - left < 0.36 {
            Vec2::new(full.y - width, full.y)
        } else {
            Vec2::new(full.x + left, full.x + left + width)
        }
    }
}
