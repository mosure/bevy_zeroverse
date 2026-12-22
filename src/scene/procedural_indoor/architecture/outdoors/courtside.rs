//! Open galleries expose whole streets. Leave room for a few broad buildings
//! facing those public edges before subdividing the remaining land into lots.
use super::*;
use crate::scene::procedural_indoor::{
    envelope::courtyard::OPEN_EDGE_VERSION, layout::IndoorLayout,
};

#[cfg(test)]
mod tests;

pub(super) fn active(scene: &IndoorManifest) -> bool {
    scene.generator_version >= OPEN_EDGE_VERSION && scene.layout == IndoorLayout::Courtyard
}

/// Include the adjoining room and sidewalk. The remaining margins pay for
/// projections on both sides of a gap, including eaves and plinths.
pub(super) struct SiteLimits {
    min: Vec2,
    max: Vec2,
    radius: f32,
}

impl SiteLimits {
    pub(super) fn new(scene: &IndoorManifest, district: &District) -> Self {
        let half = scene.room_size.xz() * 0.5;
        let edge = 0.65 + district.paving_width;
        let level = district.elevation;
        Self {
            min: -half - edge,
            max: Vec2::new(
                half.x + edge,
                half.y + scene.adjoining_space().max_depth() + edge,
            ),
            radius: if level.street.is_some() || active(scene) {
                level.radius(scene)
            } else {
                super::super::background::radius(scene)
            } - 1.,
        }
    }
    pub(super) fn fits(&self, sites: &[Parcel], center: Vec2, radius: f32) -> bool {
        center.distance(center.clamp(self.min, self.max)) >= radius + 0.5
            && center.length() + radius <= self.radius
            && sites
                .iter()
                .all(|p| center.distance(p.center) >= radius + p.size.length() * 0.5 + 0.6)
    }
}

/// Sample school, office and residential frontages independently of the
/// cameras. Open campus landscapes are also possible, particularly in the
/// less built-up districts. Every block consumes a regular parcel slot.
pub(super) fn reserve_frontages(
    scene: &IndoorManifest,
    windows: &[WindowView],
    district: &District,
    limits: &SiteLimits,
    sites: &mut Vec<Parcel>,
) {
    if !active(scene) && district.elevation.storeys == 0 {
        return;
    }
    let mut rng = stream(scene.seed, u64::from_le_bytes(*b"CourtRd1"));
    let want = (district.building_fraction * 3.75 + rng.random_range(-2.45..1.5))
        .round()
        .clamp(0., 4.) as usize;
    if want == 0 {
        return;
    }
    // Weight openings by the length of street they expose. A completely
    // open edge should not be drowned out by a bank of small windows.
    let total = windows.iter().map(|w| w.width).sum::<f32>();
    if total <= 0. {
        return;
    }
    for _ in 0..want * 6 {
        let mut pick = rng.random_range(0.0..total);
        let Some(w) = windows.iter().find(|w| {
            pick -= w.width;
            pick < 0.
        }) else {
            continue;
        };
        let size = Vec2::new(rng.random_range(7.1..13.8), rng.random_range(4.4..7.7));
        let radius = size.length() * 0.5;
        let offset = w.width * rng.random_range(-0.52..0.52) + rng.random_range(-2.5..2.5);
        let depth = radius + 1.15 + district.paving_width + rng.random_range(0.15..4.1);
        let center = w.center + w.normal * depth + w.normal.perp() * offset;
        if !limits.fits(sites, center, radius) {
            continue;
        }
        sites.push(Parcel {
            center,
            size,
            yaw: (-w.normal.x).atan2(-w.normal.y) + rng.random_range(-0.14..0.14),
            kind: 0,
            seed: rng.random(),
        });
        if sites.len() == want {
            break;
        }
    }
}

/// Tiny infill plots see lower buildings. Some sites still support narrow
/// tall townhouses. Use a separate local stream for the varied roof line.
pub(super) fn height_ratio(p: &Parcel) -> f32 {
    let mut r = stream(p.seed, u64::from_le_bytes(*b"CourtRd2"));
    if p.size.x >= 7. {
        r.random_range(2.05..3.75)
    } else if r.random_bool(0.31) {
        r.random_range(2.48..3.8)
    } else {
        r.random_range(1.46..2.47)
    }
}
