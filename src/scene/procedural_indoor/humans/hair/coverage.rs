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
    /// Missing in older manifests, which retain their original even falloff.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinning: Option<ScalpThinning>,
}

/// Gradual loss around the crown and unequal recession at the two temples.
/// All lengths use the same head-relative chart as the scalp mesh.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScalpThinning {
    /// Direction of the more diffuse side of the crown, in the chart plane.
    pub sweep: [f32; 2],
    /// Extra half-width of the transition into dense hair.
    pub spread: f32,
    /// Signed difference between sides at the frontal hairline.
    pub temple_shift: f32,
}

impl ScalpThinning {
    fn sample(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"ScalpMix"));
        Self {
            sweep: Vec2::from_angle(r.random_range(0.0..std::f32::consts::TAU)).to_array(),
            spread: r.random_range(0.042..0.137),
            temple_shift: r.random_range(-0.063..0.063),
        }
    }

    fn valid(self) -> bool {
        (Vec2::from_array(self.sweep).length_squared() - 1.).abs() < 1e-4
            && (0.04..=0.14).contains(&self.spread)
            && (-0.065..=0.065).contains(&self.temple_shift)
    }

    // Widen the transition more on the dense side. The caller can keep using
    // -feather as the exact edge for clipping, part lines and normal blending.
    fn soften(distance: f32, feather: f32, extra: f32) -> f32 {
        (distance - 0.4 * extra) * (feather / (feather + extra))
    }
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
            thinning: Some(ScalpThinning::sample(seed)),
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
            && self.thinning.is_none_or(ScalpThinning::valid)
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
        // Blend back into the original banks around the ears and nape.
        let falloff = self.thinning.map(|t| {
            let side = super::cut::smooth((0.99 - p.x.abs()) / 0.23);
            let rear = super::cut::smooth((1.22 - p.y) / 0.27);
            (t, side * rear)
        });
        let mut d = f32::INFINITY;
        if self.front_depth > 0. {
            let x = (p.x - self.crown_center[0] * 0.45) / self.temple_width;
            let peak = (1. - (x / 0.52).powi(2)).max(0.).powi(2);
            let z = (p.y + 0.98 + self.forelock * peak) / self.front_depth;
            d = (Vec2::new(x, z).length() - 1.) * self.temple_width.min(self.front_depth);
            if let Some((t, weight)) = falloff {
                let lateral = x.clamp(-1., 1.);
                let offset = t.temple_shift * lateral * weight;
                let extra = t.spread * (0.22 + 0.42 * lateral * lateral) * weight;
                d = ScalpThinning::soften(d - offset, self.feather, extra);
            }
        }
        if self.crown_radius > 0. {
            let q = p - Vec2::from_array(self.crown_center);
            let x = q.x + self.crown_center[0] * q.y * 2.4;
            let radial = Vec2::new(x, q.y / self.crown_aspect);
            let r = radial.length();
            let mut crown = r - self.crown_radius;
            if let Some((t, weight)) = falloff {
                // Low-frequency asymmetry in the local sweep frame. Fade the
                // angular terms inside the opening to avoid a pole singularity.
                let sweep = Vec2::from_array(t.sweep);
                let direction = radial / r.max(0.75 * self.crown_radius);
                let along = direction.dot(sweep);
                let across = direction.perp_dot(sweep);
                let lean = 0.57 * along + across * (0.91 - 2.36 * along * along + 0.43 * along);
                let scale = weight * self.crown_radius.min(0.41);
                let offset = scale * (0.09 + 0.63 * t.spread) * lean;
                // Even a small opening keeps a bare centre.
                let extra = (weight * t.spread * (1. + 0.35 * along))
                    .min(1.45 * (self.crown_radius - self.feather).max(0.));
                crown = ScalpThinning::soften(crown - offset, self.feather, extra);
            }
            d = d.min(crown);
        }
        d
    }

    pub(crate) fn density(self, distance: f32) -> f32 {
        super::cut::smooth(0.5 + distance / (2. * self.feather))
    }
}

#[cfg(test)]
mod tests;
