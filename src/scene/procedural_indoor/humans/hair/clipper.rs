//! Close-cut sides and nape, expressed in the fitted scalp chart. One guard
//! profile controls both how far the fibres stand off the head and how much
//! skin shows between them.
use super::{cut::smooth, HairStyle};
use crate::scene::procedural_indoor::layout::stream;
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClipperTaper {
    /// Rise of the fade and width of its blend, in units of head half-height.
    pub rise: f32,
    pub blend: f32,
    /// Fraction of the crown guard remaining at the shortest setting.
    pub edge_fraction: f32,
    /// Amount by which the guide drops behind the ears towards the nape.
    pub nape_drop: f32,
}

impl ClipperTaper {
    pub(super) fn supports(style: HairStyle) -> bool {
        matches!(
            style,
            HairStyle::Buzz | HairStyle::SidePart | HairStyle::Swept | HairStyle::Pixie
        )
    }

    pub(super) fn sample(seed: u64, style: HairStyle) -> Option<Self> {
        if !Self::supports(style) {
            return None;
        }
        let mut r = stream(seed, u64::from_le_bytes(*b"ClipFade"));
        if style != HairStyle::Buzz && !r.random_bool(0.56) {
            return None;
        }
        Some(Self {
            rise: r.random_range(-0.04..0.22),
            blend: r.random_range(0.24..0.62),
            edge_fraction: r.random_range(0.025..0.50),
            nape_drop: r.random_range(0.16..0.44),
        })
    }

    pub(super) fn valid(self) -> bool {
        (-0.05..=0.23).contains(&self.rise)
            && (0.23..=0.63).contains(&self.blend)
            && (0.01..=0.52).contains(&self.edge_fraction)
            && (0.15..=0.45).contains(&self.nape_drop)
    }

    /// Inverse equal-area projection gives the same height and heading on
    /// the mesh and in the baked pigment, including behind either ear.
    pub(crate) fn guard(self, p: Vec2) -> f32 {
        let radius_sq = p.length_squared();
        let up = 1. - radius_sq;
        let z = p.y * (2. - radius_sq).max(0.).sqrt();
        let front = (-z).max(0.);
        let back = z.max(0.);
        let guide = self.rise + 0.02 + 0.58 * front * front - self.nape_drop * back * back;
        // The barber keeps more length and a shorter blend at the forehead.
        let t = smooth((up - guide) / (self.blend * (1. - 0.60 * front * front)));
        let low = self.edge_fraction + (1. - self.edge_fraction) * 0.24 * front * front;
        low + (1. - low) * t
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::humans::hair::{HairProgram, ScalpCoverage};

    #[test]
    fn guards_follow_the_head_and_span_close_and_full_edges() {
        let mut sides = Vec::new();
        let mut clipped = 0;
        let mut eligible = 0;
        for seed in 0..1024 {
            let mut p = HairProgram::sample(seed);
            p.fit_style(seed, HairStyle::Buzz);
            let t = p.worn_clipper(HairStyle::Buzz).unwrap();
            assert!(t.valid() && p.validate().is_ok());
            assert_eq!(Some(t), ClipperTaper::sample(seed, HairStyle::Buzz));
            assert_eq!(
                serde_json::from_value::<ClipperTaper>(serde_json::to_value(t).unwrap()).unwrap(),
                t
            );
            assert_eq!(t.guard(Vec2::ZERO), 1.);
            sides.push(t.guard(Vec2::X));
            for z in [-1., -0.5, 0., 0.5, 1.] {
                let heading = Vec2::new((1_f32 - z * z).sqrt(), z);
                let mut last = 0.;
                for j in 0..=48 {
                    let up = -0.5 + 1.5 * j as f32 / 48.;
                    let d = heading * (1. - up * up).sqrt();
                    let value = t.guard(ScalpCoverage::project(Vec3::new(d.x, up, d.y)));
                    assert!(value.is_finite() && (t.edge_fraction..=1.).contains(&value));
                    // At the forehead its retained guard can fall slightly
                    // with heading before the blend into the crown begins.
                    assert!(value >= last - 0.012);
                    last = value;
                }
            }
            for style in [HairStyle::SidePart, HairStyle::Swept, HairStyle::Pixie] {
                let mut p = HairProgram::sample(seed);
                p.fit_style(seed, style);
                eligible += usize::from(!p.wears_fringe(style));
                clipped += usize::from(p.worn_clipper(style).is_some());
                assert!(!p.wears_fringe(style) || p.clipper.is_none());
                assert!(p.worn_clipper(HairStyle::Ponytail).is_none());
            }
        }
        sides.sort_by(f32::total_cmp);
        println!("1024 buzz cuts, temple guard fraction p05/50/95 {:.3}/{:.3}/{:.3}; clippered {clipped} of {eligible} eligible combed styles", sides[51], sides[512], sides[972]);
        assert!(sides[51] < 0.11 && sides[972] > 0.43);
        assert!((0.48..0.64).contains(&(clipped as f32 / eligible as f32)));
        let mut old: HairProgram = serde_json::from_str("{}").unwrap();
        assert!(old.clipper.is_none() && old.validate().is_ok());
        old.clipper = ClipperTaper::sample(27, HairStyle::Buzz);
        assert!(old.validate().is_err());
        let mut bad = HairProgram::sample(27);
        bad.fit_style(27, HairStyle::Buzz);
        bad.clipper.as_mut().unwrap().blend = f32::NAN;
        assert!(bad.validate().is_err());
    }
}
