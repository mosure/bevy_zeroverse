//! Sewn cuts and fit in rest-body metres, independent of colour and phenotype.
use super::super::HumanOutfit;
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NecklineShape {
    Crew,
    Scoop,
    V,
}

/// Drop from the side seam to the centre front and back, in rest-body metres.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShirtHem {
    pub front_drop_m: f32,
    pub back_drop_m: f32,
}

impl ShirtHem {
    pub(crate) fn sample(seed: u64, outfit: HumanOutfit) -> Self {
        let mut rng = super::super::stream(seed, 0x534849525448454d);
        let (max_drop, straight) = match outfit {
            HumanOutfit::Shirt => (0.065, 0.22),
            HumanOutfit::Tee | HumanOutfit::Cardigan => (0.041, 0.49),
            HumanOutfit::Polo | HumanOutfit::Knitwear => (0.032, 0.52),
            HumanOutfit::Blazer => (0.018, 0.73),
        };
        let drop = if rng.random_bool(straight) {
            0.
        } else {
            rng.random_range(0.010..max_drop)
        };
        let front_drop_m = drop * rng.random_range(0.32..0.92);
        Self {
            front_drop_m,
            back_drop_m: drop * rng.random_range(0.52..1.0),
        }
    }
    pub(crate) fn valid(self) -> bool {
        [self.front_drop_m, self.back_drop_m]
            .into_iter()
            .all(|v| (0.0..=0.075).contains(&v))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GarmentProgram {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upper_panels: Option<super::UpperPanels>,
    /// Fraction of the front transferred onto the suspended cloth envelope.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub front_suspension: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outer_front: Option<super::OuterFront>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub neckline_shape: Option<NecklineShape>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hem: Option<ShirtHem>,
    /// Width of an optional second-colour neck and cuff binding in rest metres.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub binding_width_m: Option<f32>,
    pub torso_ease_m: f32,
    pub waist_taper: f32,
    pub neckline_width: f32,
    pub neckline_depth: f32,
    pub neckline_roundness: f32,
    pub drape: f32,
    pub section_roundness: f32,
    /// Knee-to-ankle coverage; zero is a knee-length cut, one a full trouser.
    pub trouser_coverage: f32,
    pub trouser_ease: f32,
    /// Zero follows the calf; one hangs straighter from the knee.
    pub leg_straightness: f32,
    /// Ankle width relative to the fitted calf (taper through modest flare).
    pub hem_width: f32,
    pub collar_width: f32,
    pub placket_width: f32,
    pub pocket_width: f32,
    pub pocket_height: f32,
    pub pocket: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pocket_cut: Option<super::PocketCut>,
}
impl Default for GarmentProgram {
    fn default() -> Self {
        Self {
            upper_panels: None,
            front_suspension: None,
            outer_front: None,
            neckline_shape: None,
            hem: None,
            binding_width_m: None,
            torso_ease_m: 0.008,
            waist_taper: 0.94,
            neckline_width: 0.075,
            neckline_depth: 0.012,
            neckline_roundness: 2.0,
            drape: 0.55,
            section_roundness: 2.05,
            trouser_coverage: 0.96,
            trouser_ease: 0.009,
            leg_straightness: 0.5,
            hem_width: 0.92,
            collar_width: 0.055,
            placket_width: 0.014,
            pocket_width: 0.095,
            pocket_height: 0.10,
            pocket: false,
            pocket_cut: None,
        }
    }
}
impl GarmentProgram {
    pub fn sample(seed: u64) -> Self {
        Self::sample_for(seed, HumanOutfit::Shirt)
    }
    pub(crate) fn fit_top(&mut self, seed: u64, outfit: HumanOutfit) {
        self.upper_panels = super::UpperPanels::sample(seed, outfit);
        let range = match outfit {
            HumanOutfit::Tee | HumanOutfit::Knitwear => 0.24..0.94,
            HumanOutfit::Polo | HumanOutfit::Cardigan => 0.38..0.96,
            HumanOutfit::Shirt | HumanOutfit::Blazer => 0.55..0.99,
        };
        self.front_suspension =
            Some(super::super::stream(seed, u64::from_le_bytes(*b"TopDrape")).random_range(range));
        self.hem = Some(ShirtHem::sample(seed, outfit));
        self.outer_front = super::OuterFront::sample(seed, outfit);
        let mut neck = super::super::stream(seed, 0x4e45434b43555256);
        let draw = neck.random::<f32>();
        let shape = match outfit {
            HumanOutfit::Shirt | HumanOutfit::Polo => NecklineShape::V,
            HumanOutfit::Tee | HumanOutfit::Knitwear if draw < 0.60 => NecklineShape::Crew,
            _ if draw < 0.36 => NecklineShape::Crew,
            _ if draw < 0.80 => NecklineShape::Scoop,
            _ => NecklineShape::V,
        };
        self.neckline_shape = Some(shape);
        let (width, depth) = match shape {
            NecklineShape::Crew => (0.065..0.100, 0.010..0.036),
            NecklineShape::Scoop => (0.080..0.125, 0.034..0.082),
            NecklineShape::V => (0.065..0.115, 0.035..0.11),
        };
        self.neckline_width = neck.random_range(width);
        self.neckline_depth = neck.random_range(depth);
        let mut binding = super::super::stream(seed, 0x4355464642494e44);
        let frequency = match outfit {
            HumanOutfit::Polo => 0.42,
            HumanOutfit::Tee | HumanOutfit::Knitwear => 0.26,
            HumanOutfit::Shirt => 0.12,
            HumanOutfit::Blazer | HumanOutfit::Cardigan => 0.,
        };
        self.binding_width_m = binding
            .random_bool(frequency)
            .then(|| binding.random_range(0.005..0.023));
    }
    pub(crate) fn sample_for(seed: u64, outfit: HumanOutfit) -> Self {
        let mut rng = super::super::stream(seed, 0x5345574e435554);
        let mut fit = super::super::stream(seed, 0x5345574e464954);
        let mut program = Self {
            upper_panels: None,
            front_suspension: None,
            outer_front: None,
            neckline_shape: None,
            hem: None,
            binding_width_m: None,
            torso_ease_m: fit.random_range(0.004..0.022),
            waist_taper: fit.random_range(0.85..1.04),
            neckline_width: rng.random_range(0.058..0.115),
            neckline_depth: rng.random_range(0.008..0.115),
            neckline_roundness: rng.random_range(1.05..3.4),
            drape: rng.random_range(0.18..0.92),
            section_roundness: rng.random_range(1.9..2.2),
            trouser_coverage: if rng.random_bool(0.88) {
                rng.random_range(0.82..0.99)
            } else {
                rng.random_range(0.08..0.55)
            },
            trouser_ease: rng.random_range(0.005..0.023),
            collar_width: rng.random_range(0.036..0.072),
            placket_width: rng.random_range(0.009..0.022),
            pocket_width: rng.random_range(0.065..0.105),
            pocket_height: rng.random_range(0.065..0.11),
            pocket: rng.random_bool(0.38),
            pocket_cut: None,
            leg_straightness: rng.random_range(0.15..0.98),
            hem_width: rng.random_range(0.70..1.35),
        };
        program.fit_top(seed, outfit);
        program.pocket_cut = program.pocket.then(|| super::PocketCut::sample(seed));
        program
    }
    pub(super) fn neckline(&self, p: Vec3, neck: f32, depth_center: f32) -> f32 {
        let x = (p.x.abs() / self.neckline_width).min(1.);
        let curve = match self.neckline_shape {
            Some(NecklineShape::Crew) => (1. - x * x).powi(2),
            Some(NecklineShape::Scoop) => 1. - x * x,
            Some(NecklineShape::V) => 1. - x,
            None => (1. - x).powf(self.neckline_roundness),
        };
        let front = 1.0 - super::fit::smooth(depth_center - 0.045, depth_center + 0.025, p.z);
        p.y - neck + self.neckline_depth * curve * front
    }
}
