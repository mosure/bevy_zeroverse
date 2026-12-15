//! The cut in front of, over and behind each exposed ear on a short groom.
use super::{cut::smooth, HairStyle};
use crate::scene::procedural_indoor::layout::stream;
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TempleCut {
    /// Distance from the superior rim towards the lobule, in ear heights.
    pub sideburn_drop: f32,
    /// Width at the sideburn root in nominal adult metres.
    pub sideburn_width_m: f32,
    /// Fraction of the root width retained at the lower tip.
    pub tip_fraction: f32,
    /// Distance left above the ear rim in nominal adult metres.
    pub rim_gap_m: f32,
    /// Small opposing adjustment to the two sideburns, in ear heights.
    pub asymmetry: f32,
}

impl TempleCut {
    pub(super) fn supports(style: HairStyle) -> bool {
        matches!(
            style,
            HairStyle::Buzz
                | HairStyle::SidePart
                | HairStyle::Swept
                | HairStyle::Pixie
                | HairStyle::TightCurls
        )
    }

    pub(super) fn sample(seed: u64, style: HairStyle) -> Option<Self> {
        Self::supports(style).then(|| {
            let mut r = stream(seed, u64::from_le_bytes(*b"EarEdg01"));
            Self {
                sideburn_drop: r.random_range(0.18..0.78),
                sideburn_width_m: r.random_range(0.010..0.024),
                tip_fraction: r.random_range(0.12..0.74),
                rim_gap_m: r.random_range(0.002..0.008),
                asymmetry: r.random_range(-0.045..0.045),
            }
        })
    }

    pub(super) fn valid(self) -> bool {
        (0.15..=0.80).contains(&self.sideburn_drop)
            && (0.009..=0.025).contains(&self.sideburn_width_m)
            && (0.10..=0.75).contains(&self.tip_fraction)
            && (0.001..=0.009).contains(&self.rim_gap_m)
            && (-0.05..=0.05).contains(&self.asymmetry)
    }
}

// Mirrored fullbody_default landmarks, from front to back: anterior attachment,
// superior ear fold, posterior superior fold, outer rear rim, inferior lobule.
const EAR: [[usize; 5]; 2] = [
    [12319, 12332, 12323, 11984, 12297],
    [5738, 5751, 5742, 5401, 5716],
];
// The free rim can rise above the attachment folds on a shaped ear.
const OUTER_HELIX: [[usize; 3]; 2] = [[11982, 11980, 11983], [5399, 5397, 5400]];

pub(super) struct TempleLine {
    /// Head-local depth and absolute rest height. Endpoints blend into the
    /// wearer's existing front hairline and nape at the bounds of this interval.
    points: [Vec2; 7],
    start: f32,
    end: f32,
}

impl TempleLine {
    pub(super) fn fit(
        rest: &[Vec3],
        centre: Vec3,
        size: Vec3,
        cut: TempleCut,
        style: HairStyle,
    ) -> Option<[Self; 2]> {
        let ear = |side: usize| {
            let [front, crest, upper_back, back, lobe] = EAR[side].map(|i| rest.get(i).copied());
            let (front, crest, upper_back, back, lobe) =
                (front?, crest?, upper_back?, back?, lobe?);
            let [outer_front, outer_top, outer_back] =
                OUTER_HELIX[side].map(|i| rest.get(i).copied());
            let (outer_front, outer_top, outer_back) = (outer_front?, outer_top?, outer_back?);
            let sign = if side == 0 { -1. } else { 1. };
            let height = crest.y - lobe.y;
            if !(0.019..0.11).contains(&height)
                || (front.x - centre.x) * sign < size.x * 0.23
                || !(front.z < crest.z && crest.z < upper_back.z && upper_back.z < back.z)
            {
                return None;
            }
            let scale = (height / 0.055).clamp(0.65, 1.45);
            let width = cut.sideburn_width_m * scale;
            // Individual curls can extend a few mm beyond the nominal cut.
            let gap = (cut.rim_gap_m
                + if style == HairStyle::TightCurls {
                    0.003
                } else {
                    0.
                })
                * scale;
            let tip = crest.y - height * (cut.sideburn_drop + sign * cut.asymmetry);
            let tip_z = front.z - width * 0.67;
            let half_tip = width * cut.tip_fraction * 0.5;
            let depth = |z| (z - centre.z) * (2. / size.z);
            let point = |z, y| Vec2::new(depth(z), y);
            Some(Self {
                start: depth(tip_z - width * 1.35 - 0.009 * scale),
                points: [
                    point(tip_z - half_tip, tip),
                    point(tip_z + half_tip, tip + half_tip * 0.20),
                    point(front.z - 0.002 * scale, front.y + gap),
                    point(crest.z, crest.y.max(outer_front.y) + gap),
                    point(upper_back.z, upper_back.y.max(outer_top.y) + gap),
                    point(outer_back.z.clamp(upper_back.z, back.z), outer_back.y + gap),
                    point(back.z + 0.002 * scale, back.y + gap),
                ],
                end: depth(back.z + 0.023 * scale),
            })
        };
        Some([ear(0)?, ear(1)?])
    }

    pub(super) fn height(&self, z: f32, side: f32, original: f32) -> f32 {
        if side <= 0.45 || z <= self.start || z >= self.end {
            return original;
        }
        let i = self.points.partition_point(|point| point.x < z);
        let left = if i == 0 {
            Vec2::new(self.start, original)
        } else {
            self.points[i - 1]
        };
        let right = self
            .points
            .get(i)
            .copied()
            .unwrap_or(Vec2::new(self.end, original));
        let t = smooth((z - left.x) / (right.x - left.x));
        let edge = left.y + (right.y - left.y) * t;
        original + (edge - original) * smooth((side - 0.45) / 0.26)
    }
}

#[cfg(test)]
mod tests;
