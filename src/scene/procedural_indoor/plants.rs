//! Potted botanical forms with real leaf silhouettes, petioles and tapered stems.
//! The curved lamina/branch approach follows the review of bevy_ftb; geometry is
//! generated here independently, without its assets, shaders or runtime dependency.
pub(super) mod bed;
mod broadleaf;
mod cactus;
mod fitted;
mod strelitzia;
pub(super) use strelitzia::PaddleFan;
mod cane;
pub(crate) use cane::CaneHabit;
pub(super) mod landscape;
mod leaf;
mod venation;
pub(super) use super::geometry::patch::append_patch as append_leaf_patch;
use leaf::{blade, incline};
mod habits;
mod palm;
pub(super) use palm::crown::FanPalm;
pub(super) mod pinnate;
pub(crate) mod pots;
mod rosette;
pub(crate) use rosette::RosetteHabit;
mod sampling;
pub(crate) mod soil;
mod split_leaf;
pub(super) use split_leaf::{canopy_stats as split_leaf_stats, VERSION as SPLIT_LEAF_VERSION};
pub(super) mod upright;
mod vines;
pub(super) mod woody;

pub use pots::PotProfile;
pub(super) use sampling::{sample_size, sample_species};

use super::{
    layout::{stream, IndoorObject},
    materials::Surface,
    objects::Assembly,
};
use bevy::prelude::*;
use rand::Rng;
use std::f32::consts::{PI, TAU};

pub const SPECIES: u32 = 17;
pub(super) const LANDSCAPE_VERSION: u32 = 330;

pub fn species_name(variant: u32) -> &'static str {
    [
        "rubber_plant",
        "palm",
        "snake_plant",
        "split_leaf",
        "fern",
        "dracaena",
        "branching_ficus",
        "succulent_rosette",
        "ribbed_cactus",
        "paddle_cactus",
        "bamboo",
        "trailing_vine",
        "umbrella_plant",
        "leafy_shrub",
        "bird_of_paradise",
        "fan_palm",
        "zz_plant",
    ][(variant % SPECIES) as usize]
}

/// Independent morphology controls; species constrains growth habit, not a mesh.
#[derive(Debug, Clone, serde::Serialize)]
pub(super) struct Growth {
    #[serde(skip)]
    veins: venation::Atlas,
    pub pot_fraction: f32,
    pub pot_radius: f32,
    pub pot_taper: f32,
    pub density: f32,
    pub phyllotaxis: f32,
    pub leaf_aspect: f32,
    pub crown_skew: f32,
    pub droop: f32,
    pub branching: f32,
    pub maturity: f32,
    pub crown_spread: f32,
    pub shoot_phase: f32,
    pub internode_exponent: f32,
    pub angular_irregularity: f32,
    pub leader_count: usize,
    pub leaf_curl: f32,
    pub leaf_lobes: f32,
    pub leaf_tip_exponent: f32,
    /// Height of the first woody branch, as a fraction of the live stem.
    pub crown_base: f32,
    /// Continuous rounded versus conical crown profile.
    pub crown_roundness: f32,
    /// Lower shoots splay farther; upper growth stays more upright.
    pub shoot_splay: f32,
}
impl Growth {
    pub fn sample(seed: u64) -> Self {
        let mut rng = stream(seed, 271);
        let mut age = stream(seed, 6283);
        let mut crown = stream(seed, 6440);
        let maturity: f32 = age.random_range(0.25..1.);
        let mut growth = Self {
            veins: venation::Atlas::default(),
            maturity,
            pot_fraction: rng.random_range(0.22..0.48),
            pot_radius: rng.random_range(0.38..0.88),
            pot_taper: rng.random_range(0.52..0.98),
            density: rng.random_range(0.78..1.08),
            phyllotaxis: rng.random_range(2.18..2.62),
            leaf_aspect: rng.random_range(0.88..1.28),
            crown_skew: rng.random_range(-0.16..0.16),
            droop: rng.random_range(0.08..0.42),
            branching: rng.random_range(0.38..0.92),
            crown_spread: crown.random_range(0.90..1.0),
            shoot_phase: crown.random_range(0.0..TAU),
            internode_exponent: crown.random_range(0.65..1.65),
            angular_irregularity: crown.random_range(0.04..0.38),
            leader_count: crown.random_range(2..=4),
            leaf_curl: crown.random_range(0.12..0.38),
            leaf_lobes: crown.random_range(3.0..6.0),
            leaf_tip_exponent: crown.random_range(0.60..1.25),
            crown_base: crown.random_range(0.18..0.34),
            crown_roundness: crown.random_range(0.35..0.85),
            shoot_splay: crown.random_range(0.36..0.72),
        };
        // Age drives connected leader/leaf occupancy jointly. Mature plants
        // should not independently draw both sparse foliage and weak branching.
        growth.density = (growth.density * 0.30 + (0.80 + maturity * 0.28) * 0.70).min(1.08);
        growth.branching = growth.branching * 0.45 + (0.45 + maturity * 0.40) * 0.55;
        growth
    }
    fn count(&self, nominal: usize) -> usize {
        (nominal as f32 * self.density).round().max(3.0) as usize
    }
    fn angle(&self, index: usize) -> f32 {
        self.shoot_phase
            + index as f32 * self.phyllotaxis
            + self.angular_irregularity * (index as f32 * 2.37).sin()
    }
    fn node(&self, index: usize, count: usize) -> f32 {
        let t = index as f32 / count as f32;
        t * 0.35 + t.powf(self.internode_exponent) * 0.65
    }
}

fn radial(angle: f32) -> Vec3 {
    Vec3::new(angle.cos(), 0.0, angle.sin())
}

/// Attach petioles to the emitted piecewise-linear stem, not an idealized curve.
fn along(points: &[Vec3], t: f32) -> Vec3 {
    let u = t.clamp(0., 1.) * (points.len() - 1) as f32;
    let i = (u.floor() as usize).min(points.len() - 2);
    points[i].lerp(points[i + 1], u - i as f32)
}

#[cfg(test)]
pub(super) fn pot_dimensions(o: &IndoorObject, growth: &Growth) -> (f32, f32) {
    PotProfile::sample(o.seed).dimensions(o, growth)
}

pub(super) const CANOPY_VERSION: u32 = 453;

#[derive(Clone, Copy)]
struct Canopy {
    base: Vec3,
    rim: f32,
    height: f32,
    roots: f32,
    spread: f32,
    radius: f32,
}

impl Canopy {
    // Distance to the reserved circle along a horizontal line, leaving room
    // for the curved sides of the blade even on the outside of a clump.
    fn reach(&self, from: Vec3, direction: Vec3, margin: f32) -> f32 {
        let dot = from.xz().dot(direction.xz());
        let r = self.radius - margin;
        ((r * r - from.xz().length_squared() + dot * dot)
            .max(0.)
            .sqrt()
            - dot)
            .max(0.)
    }
}

// Only the short, millimetre-scale leaf stalks use a lighter cross-section.
// Retain both end caps, the attachment centres, taper, and smooth shading.
fn petiole(a: &mut Assembly, from: Vec3, to: Vec3, radius: f32, version: u32) {
    if version < CANOPY_VERSION {
        stem(a, &[from, to], radius);
    } else {
        a.part(Surface::Bark, "other_prop")
            .tapered_tube(&[from, to], radius, radius * 0.675, 5);
    }
}

fn stem(a: &mut Assembly, points: &[Vec3], radius: f32) {
    if points.len() >= 2 {
        let tip_radius = radius * (1.0 - 0.65 * (points.len() - 1) as f32 / points.len() as f32);
        a.part(Surface::Bark, "other_prop")
            .tapered_tube(points, radius, tip_radius, 8);
    }
}

#[cfg(test)]
pub(super) fn build(a: &mut Assembly, o: &IndoorObject) {
    build_at_version(a, o, super::layout::GENERATOR_VERSION);
}

pub(super) fn build_at_version(a: &mut Assembly, o: &IndoorObject, version: u32) {
    if o.kind == super::layout::ObjectKind::PlantingBed {
        bed::build(a, o, version);
    } else {
        build_plant(a, o, version, Roots::Container);
    }
}

pub(super) fn build_in_ground(a: &mut Assembly, o: &IndoorObject, version: u32) {
    let roots = if version >= LANDSCAPE_VERSION {
        Roots::Bed
    } else {
        Roots::Landscape
    };
    build_plant(a, o, version, roots);
}

enum Roots {
    Container,
    Landscape,
    Bed,
}

fn build_plant(a: &mut Assembly, o: &IndoorObject, version: u32, roots: Roots) {
    let h = o.size.y;
    let growth = Growth {
        veins: venation::Atlas::for_plant(o.seed, version),
        ..Growth::sample(o.seed)
    };
    // The foliage envelope includes maximum leaf-width modulation and droop.
    let spread = o.size.x.min(o.size.z) * 0.40;
    let (soil, soil_radius, rim, outer) = if matches!(roots, Roots::Bed) {
        // In continuous earth the crown meets grade. Pot height would leave the
        // lower rosette leaves hovering over an imaginary lip.
        (
            0.,
            spread * (0.34 + 0.25 * growth.maturity),
            0.,
            spread * 0.55,
        )
    } else {
        let pot_program = PotProfile::sample(o.seed);
        let (r, ph) = pot_program.dimensions(o, &growth);
        let fill = if matches!(roots, Roots::Container) {
            let pot = match stream(o.seed, 6441).random_range(0..5) {
                0 => Surface::Terracotta,
                1 => Surface::Concrete,
                2 => Surface::Plastic,
                3 => Surface::Metal,
                _ => Surface::Ceramic,
            };
            let medium = if version >= soil::INTRODUCED {
                soil::Medium::sample(o)
            } else {
                soil::Medium::Loam
            };
            let soil_label = medium.label(soil::Layer::Bed);
            let fill = if version >= pots::FORMED {
                pots::Vessel::fit(o.seed, &pot_program, growth.pot_taper, r, ph).build(
                    a,
                    pot,
                    &pot_program,
                    &soil_label,
                )
            } else {
                pots::legacy(a, pot, r, ph, growth.pot_taper, &pot_program, &soil_label)
            };
            if version >= soil::INTRODUCED {
                soil::build(a, o.seed, medium, fill);
            } else {
                soil::legacy::dressing(
                    a.part(Surface::Soil, "other_prop"),
                    o.seed,
                    fill.level,
                    fill.roots,
                    &mut stream(o.seed, 5),
                );
            }
            fill
        } else {
            // The planting height still determines branch positions in a garden bed.
            // Constructing a hidden planter and aggregates there wastes mesh work.
            pots::Fill::new(r, ph, &pot_program)
        };
        (
            fill.level,
            fill.roots,
            ph,
            if o.variant % SPECIES == 11 {
                r * pot_program.outer_radius_factor().max(1.10)
            } else {
                0.
            },
        )
    };
    let base = Vec3::Y * soil;
    // Broad nursery pots need compact crowns: a horizontal leaf's rise must
    // fit the headroom too. Stem and pot dimensions retain their metric scale.
    let spread = spread.min((h - soil) * 0.80) * growth.crown_spread;
    let space = Canopy {
        base,
        rim,
        height: h - soil,
        roots: soil_radius,
        spread,
        radius: o.size.x.min(o.size.z) * 0.48,
    };
    if version >= fitted::VERSION {
        match o.variant % SPECIES {
            3 => return split_leaf::fitted(a, o, &growth, space),
            14 => return PaddleFan::sample(o.seed, &growth).build(a, o.seed, &growth, space),
            15 => {
                return FanPalm::sample(o.seed, &growth, version).fitted(a, o.seed, &growth, space)
            }
            _ => {}
        }
    }
    if version >= cactus::VERSION && matches!(o.variant % SPECIES, 8 | 9) {
        cactus::build(a, o, &growth, space);
        return;
    }
    if version >= CANOPY_VERSION {
        match o.variant % SPECIES {
            2 => return upright::Sword::sample(o.seed, &growth).build(a, o.seed, &growth, space),
            10 => return upright::Bamboo::sample(o.seed, &growth).build(a, o.seed, &growth, space),
            _ => {}
        }
    }
    if version >= pinnate::INTRODUCED {
        if let Some(habit) = pinnate::Habit::sample(o, &growth) {
            habit.build(a, o, &growth, base, spread, soil_radius);
            return;
        }
    }
    if matches!(o.variant % SPECIES, 0 | 6 | 12 | 13) {
        woody::build(a, o, &growth, space, version);
        return;
    }
    if o.variant % SPECIES == 7 {
        rosette::build(a, o, &growth, base, spread, soil_radius, rim);
        return;
    }
    if o.variant % SPECIES == 11 {
        vines::build(a, o, &growth, base, spread, soil_radius, (outer, rim));
        return;
    }
    if o.variant % SPECIES == 15 && version >= palm::crown::VERSION {
        FanPalm::sample(o.seed, &growth, version).build(a, o, &growth, base, spread, rim);
        return;
    }
    if o.variant % SPECIES >= 14 {
        broadleaf::build(a, o, &growth, space, version);
        return;
    }
    if o.variant % SPECIES >= 6 {
        habits::build(a, o, &growth, base, spread, soil_radius);
        return;
    }
    // Historical foliage starts after three placement words for each of 18 clods.
    // The canopy must be identical in a planter, in open ground and on replay.
    let mut rng = stream(o.seed, 5);
    rng.set_word_pos(54);
    match o.variant % SPECIES {
        1 | 4 => {
            // Palm / fern: arching rachises with paired, tapered pinnae.
            let palm = o.variant % SPECIES == 1;
            // Keep the existing <20k-triangle per-plant budget at the lush tail.
            for frond in 0..growth.count(if palm { 14 } else { 16 }).min(16) {
                let dir = radial(growth.angle(frond));
                let outward = rng.random_range(0.0..1.0);
                let reach = spread * (0.65 + outward * 0.31);
                let rise = (h - soil)
                    * if palm {
                        rng.random_range(0.55..0.92)
                    } else {
                        0.70 - outward * 0.25
                    };
                // Older outer fronds arch and descend; new central growth
                // stands higher. Avoid a flat bowl of identical radial ribs.
                let sag = if palm {
                    rng.random_range(1.05..1.35)
                } else {
                    1.18 + outward * 0.50
                };
                let points: Vec<_> = (0..9)
                    .map(|i| {
                        let t = i as f32 / 8.0;
                        base + dir * reach * t + Vec3::Y * rise * (1.9 * t - sag * t * t)
                    })
                    .collect();
                stem(a, &points, h * 0.0027);
                let side = Vec3::Y.cross(dir);
                let pinnae = rng.random_range(12..=15);
                for j in 2..pinnae {
                    let t = j as f32 / (pinnae + 1) as f32 + rng.random_range(-0.008..0.008);
                    let p = along(&points, t);
                    let length = spread * (if palm { 0.56 } else { 0.48 }) * (PI * t).sin();
                    for sign in [-1.0, 1.0] {
                        blade(
                            a,
                            p,
                            side * sign * length + dir * length * 0.32 - Vec3::Y * length * 0.15,
                            length
                                * if palm {
                                    0.13
                                } else {
                                    rng.random_range(0.22..0.27)
                                },
                            1,
                            rng.random(),
                            &growth,
                        );
                    }
                }
            }
        }
        2 => {
            // Snake plant: upright, stiff, gently twisted variegated swords.
            for i in 0..growth.count(15) {
                let dir = radial(growth.angle(i));
                let p = base + dir * soil_radius * 0.5;
                blade(
                    a,
                    p,
                    Vec3::Y * (h - soil) * rng.random_range(0.48..0.96) + dir * spread * 0.32,
                    spread * rng.random_range(0.075..0.13),
                    2,
                    rng.random(),
                    &growth,
                );
            }
        }
        3 if version >= SPLIT_LEAF_VERSION => split_leaf::build(a, o, &growth, base, spread),
        3 => {
            // Split-leaf tropical: independent arched petioles, deeply lobed blades.
            for i in 0..growth.count(11) {
                let dir = radial(growth.angle(i));
                let top = base
                    + Vec3::Y * (h - soil) * rng.random_range(0.40..0.86)
                    + dir * spread * 0.20;
                stem(
                    a,
                    &[base, base.lerp(top, 0.55) - dir * spread * 0.09, top],
                    h * 0.004,
                );
                blade(
                    a,
                    top,
                    dir * spread * 0.69 - Vec3::Y * h * 0.07,
                    spread * 0.31,
                    3,
                    rng.random(),
                    &growth,
                );
            }
        }
        _ => cane::build(a, o, &growth, base, spread, soil_radius),
    }
}

#[cfg(test)]
mod tests;
