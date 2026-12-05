//! A flight uses one cut length and profile, fitted flush to the surveyed step tops.
use super::*;
use crate::scene::procedural_indoor::{envelope::steps::StepNosing, layout::stream};
use rand::Rng;

pub(super) mod mesh;
#[cfg(test)]
mod tests;

pub(super) const VERSION: u32 = 367;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TreadEdge {
    pub kind: StepNosing,
    /// Along the direction of travel, from the front arris to the start of an inset.
    pub setback_m: f32,
    /// Bare tread at each cut end, measured across the flight.
    pub end_clearance_m: f32,
    /// Amount of edge facing that turns down the riser.
    pub face_return_m: f32,
    /// Exposed carrier on both sides of a replaceable insert, along the tread.
    pub insert_margin_m: f32,
    /// Mark the first and last risers of each run, including intermediate landings.
    pub flight_ends_only: bool,
}

impl TreadEdge {
    pub(super) const BARE: Self = Self {
        kind: StepNosing::Integral,
        setback_m: 0.,
        end_clearance_m: 0.,
        face_return_m: 0.,
        insert_margin_m: 0.,
        flight_ends_only: false,
    };

    /// Zero-based tread index in ascending order.
    pub fn on_tread(self, index: u32, m: &Mezzanine) -> bool {
        index < m.steps
            && self.kind != StepNosing::Integral
            && (!self.flight_ends_only
                || index == 0
                || index + 1 == m.steps
                || m.construction
                    .as_ref()
                    .and_then(|c| c.landing.as_ref())
                    .is_some_and(|l| index + 1 == l.after_riser || index == l.after_riser))
    }

    pub(super) fn fits(self, m: &Mezzanine, c: &Construction) -> bool {
        if self.kind == StepNosing::Integral {
            return self == Self::BARE && c.nosing_depth == 0.;
        }
        if !(0.018..=0.065).contains(&c.nosing_depth)
            || !(0.001..=0.055).contains(&self.end_clearance_m)
            || !(0.0..=0.030).contains(&self.setback_m)
            || !(0.0..=c.tread_thickness).contains(&self.face_return_m)
            || c.nosing_depth + self.setback_m >= m.tread_depth()
            || 2. * self.end_clearance_m >= m.stair_width()
        {
            return false;
        }
        match self.kind {
            StepNosing::MetalWithInsert => {
                (0.002..=0.25 * c.nosing_depth).contains(&self.insert_margin_m)
                    && self.setback_m == 0.
                    && self.face_return_m > 0.
                    && !self.flight_ends_only
            }
            StepNosing::Timber => {
                self.insert_margin_m == 0.
                    && self.setback_m == 0.
                    && self.face_return_m > 0.
                    && !self.flight_ends_only
            }
            StepNosing::Resilient => {
                self.insert_margin_m == 0.
                    && if self.setback_m > 0. {
                        self.face_return_m == 0.
                    } else {
                        self.face_return_m > 0. && !self.flight_ends_only
                    }
            }
            StepNosing::Integral => unreachable!(),
        }
    }
}

impl Construction {
    pub(super) fn fit_tread_edge(&mut self, seed: u64, version: u32) {
        if version < VERSION {
            return;
        }
        use StepNosing::{Integral, MetalWithInsert, Resilient, Timber};
        let mut r = stream(seed, u64::from_le_bytes(*b"TreadLip"));
        let options = match self.tread_surface {
            Surface::Wood => [Integral, Integral, Resilient, Resilient, MetalWithInsert],
            Surface::Floor => [Timber, Timber, Resilient, MetalWithInsert, MetalWithInsert],
            Surface::Metal => [
                Integral,
                Resilient,
                MetalWithInsert,
                Integral,
                MetalWithInsert,
            ],
            _ => [
                Integral,
                Resilient,
                Resilient,
                MetalWithInsert,
                MetalWithInsert,
            ],
        };
        let kind = if self.nosing_depth == 0. {
            Integral
        } else {
            options[r.random_range(0..options.len())]
        };
        let mut edge = TreadEdge {
            kind,
            ..TreadEdge::BARE
        };
        self.nosing_depth = match kind {
            Integral => 0.,
            Timber => {
                edge.end_clearance_m = r.random_range(0.002..0.009);
                edge.face_return_m = r.random_range(0.016..0.034);
                r.random_range(0.030..0.057)
            }
            Resilient => {
                if r.random_bool(0.61) {
                    edge.setback_m = r.random_range(0.006..0.023);
                    edge.end_clearance_m = r.random_range(0.014..0.052);
                    edge.flight_ends_only = r.random_bool(0.40);
                } else {
                    edge.end_clearance_m = r.random_range(0.003..0.014);
                    edge.face_return_m = r.random_range(0.015..0.031);
                }
                r.random_range(0.032..0.064)
            }
            MetalWithInsert => {
                // Nominal narrow and wide wear surfaces, with two exposed carrier shoulders.
                let wear = if r.random_bool(0.46) { 0.026 } else { 0.052 };
                edge.insert_margin_m = r.random_range(0.0025..0.0055);
                edge.face_return_m = r.random_range(0.010..0.030);
                edge.end_clearance_m = r.random_range(0.002..0.011);
                wear * r.random_range(0.97..1.03) + 2. * edge.insert_margin_m
            }
        };
        self.tread_edge = Some(edge);
    }
}
