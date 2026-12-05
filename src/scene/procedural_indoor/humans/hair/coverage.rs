//! Loss of coverage across the forehead and vertex of a short cut. Geometry
//! and pigment share one equal-area chart fitted to the wearer's head.
use super::HairStyle;
use crate::scene::procedural_indoor::layout::stream;
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

/// Partial hair coverage in the fitted head's top-down equal-area chart.
/// The equator has unit radius. Positive Y in the chart points to the nape.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScalpCoverage {
    /// Length of the frontal opening. Zero keeps the original front hairline.
    pub front_depth: f32,
    /// Lateral half-width of the frontal opening.
    pub temple_width: f32,
    /// How far the central hairline extends forward between the temples.
    pub forelock: f32,
    /// Lateral radius of the crown opening. Zero keeps the crown covered.
    pub crown_radius: f32,
    /// Ratio of front-to-back to lateral radius.
    pub crown_aspect: f32,
    /// Lateral and posterior offset of the center of the crown opening.
    pub crown_center: [f32; 2],
    /// Half-width of the band over which fibres change from sparse to dense.
    pub feather: f32,
}

impl ScalpCoverage {
    pub(super) fn frequency(style: HairStyle) -> f64 {
        match style {
            HairStyle::Buzz => 0.56,
            HairStyle::SidePart | HairStyle::Swept | HairStyle::TightCurls | HairStyle::Pixie => {
                0.34
            }
            _ => 0.,
        }
    }

    pub(super) fn sample(seed: u64, style: HairStyle) -> Option<Self> {
        let frequency = Self::frequency(style);
        if frequency == 0. {
            return None;
        }
        let mut r = stream(seed, u64::from_le_bytes(*b"ScalpCov"));
        if !r.random_bool(frequency) {
            return None;
        }
        let pattern = r.random::<f32>();
        let joined = pattern >= 0.87;
        Some(Self {
            front_depth: if joined {
                r.random_range(1.13..1.32)
            } else if !(0.38..0.65).contains(&pattern) {
                r.random_range(0.50..1.04)
            } else {
                0.
            },
            temple_width: r.random_range(0.48..0.79),
            forelock: if joined {
                r.random_range(0.01..0.15)
            } else {
                r.random_range(0.04..0.32)
            },
            crown_radius: if joined {
                r.random_range(0.42..0.64)
            } else if pattern >= 0.38 {
                r.random_range(0.17..0.47)
            } else {
                0.
            },
            crown_aspect: r.random_range(0.74..1.20),
            crown_center: [r.random_range(-0.085..0.085), r.random_range(0.12..0.31)],
            feather: r.random_range(0.066..0.175),
        })
    }

    pub(super) fn valid(self) -> bool {
        (0.0..=1.35).contains(&self.front_depth)
            && (0.46..=0.81).contains(&self.temple_width)
            && (0.0..=0.34).contains(&self.forelock)
            && (0.0..=0.66).contains(&self.crown_radius)
            && (self.front_depth > 0. || self.crown_radius > 0.)
            && (0.72..=1.22).contains(&self.crown_aspect)
            && (-0.09..=0.09).contains(&self.crown_center[0])
            && (0.10..=0.33).contains(&self.crown_center[1])
            && (0.06..=0.18).contains(&self.feather)
    }

    /// Lambert azimuthal equal-area projection. Its only singularity is under
    /// the chin. Both the crown and the entire rear hairline are continuous.
    pub(super) fn project(local: Vec3) -> Vec2 {
        let n = local.normalize_or(Vec3::Y);
        n.xz() / (1. + n.y).max(1e-5).sqrt()
    }

    pub(crate) fn uv(point: Vec2) -> Vec2 {
        Vec2::splat(0.5) + point / 2.86
    }

    pub(crate) fn point(uv: Vec2) -> Vec2 {
        (uv - 0.5) * 2.86
    }

    /// Negative in the exposed area. The two regions can meet across the top
    /// while retaining both lateral banks and the occipital band.
    pub(crate) fn distance(self, p: Vec2) -> f32 {
        let mut d = f32::INFINITY;
        if self.front_depth > 0. {
            let x = (p.x - self.crown_center[0] * 0.45) / self.temple_width;
            let peak = (1. - (x / 0.52).powi(2)).max(0.).powi(2);
            let z = (p.y + 0.98 + self.forelock * peak) / self.front_depth;
            d = (Vec2::new(x, z).length() - 1.) * self.temple_width.min(self.front_depth);
        }
        if self.crown_radius > 0. {
            let q = p - Vec2::from_array(self.crown_center);
            let x = q.x + self.crown_center[0] * q.y * 2.4;
            d = d.min(Vec2::new(x, q.y / self.crown_aspect).length() - self.crown_radius);
        }
        d
    }

    pub(crate) fn density(self, distance: f32) -> f32 {
        super::cut::smooth(0.5 + distance / (2. * self.feather))
    }
}

#[cfg(test)]
mod tests;
