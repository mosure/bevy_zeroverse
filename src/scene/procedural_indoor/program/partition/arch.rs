//! Continuous returns for elliptical openings. The wall, lining and optical
//! test share a section, including at the two transitions to vertical jambs.
mod mesh;
mod optics;
pub(crate) use optics::ArchCut;
#[cfg(test)]
mod tests;

use super::{Partition, JAMB_CUT};
use crate::scene::procedural_indoor::{
    architecture::interior_glazing::InteriorGlazing,
    layout::{stream, IndoorManifest},
    materials::Surface,
};
use bevy::prelude::*;
use rand::Rng;
use std::sync::OnceLock;

pub(crate) const INTRODUCED: u32 = 530;
const STEPS: usize = 32;

// Even angles keep a high density of joints near the spring of a wide arch.
// Exact endpoints matter where a tangent becomes a vertical jamb.
fn arc() -> &'static [Vec2; STEPS + 1] {
    static POINTS: OnceLock<[Vec2; STEPS + 1]> = OnceLock::new();
    POINTS.get_or_init(|| {
        std::array::from_fn(|i| match i {
            0 => Vec2::NEG_X,
            STEPS => Vec2::X,
            _ if i == STEPS / 2 => Vec2::Y,
            _ => {
                let (y, x) = (i as f32 * (std::f32::consts::PI / STEPS as f32)).sin_cos();
                Vec2::new(-x, y)
            }
        })
    })
}

#[derive(Clone, Copy)]
struct Lining {
    finish: Surface,
    projection: f32,
    uv: Vec2,
}

#[derive(Clone, Copy)]
pub(crate) struct Arch {
    spring: f32,
    outer: Vec2,
    inner: Vec2,
    lining: Option<Lining>,
}

impl Partition {
    /// The clear dimensions exclude the lining, unlike the rough opening
    /// used for laying out the two adjacent wall spans.
    pub(crate) fn fitted_arch(&self, scene: &IndoorManifest) -> Option<Arch> {
        (self.arch_rise > 0. && self.has_portal() && scene.generator_version >= INTRODUCED)
            .then(|| Arch::fitted(self, InteriorGlazing::for_scene(scene)))
    }
}

impl Arch {
    pub(crate) fn clear_span(&self) -> f32 {
        2. * self.inner.x
    }

    pub(crate) fn clear_rise(&self) -> f32 {
        self.inner.y
    }

    pub(crate) fn trim(&self) -> Option<(Surface, f32)> {
        self.lining.map(|l| (l.finish, l.projection))
    }

    pub(super) fn fitted(w: &Partition, g: Option<&InteriorGlazing>) -> Self {
        let nominal = Vec2::new(w.door_width * 0.5, w.arch_rise);
        // An open passage can be plastered straight through. When cased,
        // use either cut timber or the nearby window stock. A room-wide
        // seed gives the installation a common specification across openings.
        let seed = g.map_or(u64::from(w.mullion_pitch.to_bits()), |g| g.joinery.identity);
        let mut rng = stream(seed, u64::from_le_bytes(*b"ArchJamb"));
        let mut stock = stream(
            seed,
            u64::from_le_bytes(*b"ArchCuts") ^ u64::from(w.door_center.to_bits()),
        );
        let lining = rng.random_bool(0.61).then(|| Lining {
            finish: g
                .filter(|_| rng.random_bool(0.59))
                .map_or(Surface::WoodEdge, |p| p.frame),
            projection: rng.random_range(0.005..0.017),
            uv: Vec2::new(stock.random_range(0.0..4.0), stock.random_range(0.0..4.0)),
        });
        // Keep the clear opening inside the movement reserve (25 mm).
        // Even an unusually shallow head retains a positive inside radius.
        let intrusion = if lining.is_some() {
            rng.random_range(0.007..0.021)
        } else {
            0.
        };
        Self {
            spring: w.door_height - w.arch_rise,
            outer: nominal + Vec2::splat(JAMB_CUT),
            inner: nominal - Vec2::splat(intrusion).min(nominal * 0.50),
            lining,
        }
    }
}
