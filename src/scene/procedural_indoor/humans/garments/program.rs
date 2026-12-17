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
    /// Cloth taken up over a horizontal thigh. Earlier cuts stay at hip height.
    #[serde(default)]
    pub lap_allowance_m: f32,
}

/// A shirt worn at the trouser waist. The loose cut remains visible wherever
/// a front tuck fades towards the side seams. Distances are in rest-body metres.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShirtTuck {
    pub rise_m: f32,
    /// None for a full tuck. A front tuck may sit slightly to either side.
    pub front_offset_m: Option<f32>,
}

impl ShirtTuck {
    fn sample(seed: u64, outfit: HumanOutfit) -> Option<Self> {
        let (full, front) = match outfit {
            HumanOutfit::Shirt => (0.49, 0.16),
            HumanOutfit::Polo => (0.39, 0.14),
            HumanOutfit::Tee => (0.22, 0.18),
            HumanOutfit::Knitwear => (0.12, 0.20),
            HumanOutfit::Cardigan | HumanOutfit::Blazer => return None,
        };
        let mut rng = super::super::stream(seed, u64::from_le_bytes(*b"WaistFit"));
        let draw: f32 = rng.random();
        (draw < full + front).then(|| Self {
            rise_m: rng.random_range(0.038..0.085),
            front_offset_m: (draw >= full).then(|| rng.random_range(-0.037..0.037)),
        })
    }

    pub(crate) fn valid(self) -> bool {
        (0.025..=0.095).contains(&self.rise_m)
            && self.front_offset_m.is_none_or(|v| v.abs() <= 0.045)
    }

    pub(super) fn coverage(self, x: f32, z: f32) -> f32 {
        self.front_offset_m.map_or(1., |offset| {
            // Signed azimuth fades over the flanks. The rear retains its shirt tail.
            let forward = -z / ((x - offset).powi(2) + z * z).max(1e-6).sqrt();
            super::fit::smooth(-0.08, 0.91, forward)
        })
    }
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
            lap_allowance_m: rng.random_range(0.043..0.090),
        }
    }
    pub(in crate::scene::procedural_indoor::humans) fn seated_rise(
        self,
        person: &super::IndoorHuman,
    ) -> [f32; 2] {
        if !person.pose.seated() || self.lap_allowance_m == 0. {
            return [0.; 2];
        }
        [13, 17].map(|hip| {
            let thigh = (person.joints[hip + 1] - person.joints[hip]).normalize_or_zero();
            self.lap_allowance_m * super::fit::smooth(0.18, 0.96, -thigh.z)
        })
    }
    pub(crate) fn valid(self) -> bool {
        [self.front_drop_m, self.back_drop_m]
            .into_iter()
            .all(|v| (0.0..=0.075).contains(&v))
            && (0.0..=0.095).contains(&self.lap_allowance_m)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GarmentProgram {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub collar: Option<super::ShirtCollar>,
    /// Omitted by earlier wardrobes, whose cuffs use the forearm axis at every length.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sleeves: Option<super::Sleeves>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tuck: Option<ShirtTuck>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upper_panels: Option<super::UpperPanels>,
    /// Fraction of the front transferred onto the suspended cloth envelope.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub front_suspension: Option<f32>,
    /// Downward fall of front cloth per metre of recess below its chest support.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub front_fall: Option<f32>,
    /// Fraction of neighbour tension carried by a supported shirt front.
    /// Older cuts retain the purely pointwise fitted surface.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub panel_tension: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outer_front: Option<super::OuterFront>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub neckline_shape: Option<NecklineShape>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hem: Option<ShirtHem>,
    /// Width of the cuff binding, also used at the neck on earlier cuts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub binding_width_m: Option<f32>,
    /// Ribbed trim measured across the fabric from the neck opening in rest metres.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub neck_binding_width_m: Option<f32>,
    /// Full width across a raised flat stitch, in metres. Absent on round piping.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stitch_width_m: Option<f32>,
    /// Matching fasteners. Earlier cuts use the original dark ellipsoids.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub buttons: Option<super::ButtonFinish>,
    /// Available depth for cloth to gather above a tucked hem or bent hip.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waist_slack_m: Option<f32>,
    /// Distance over which a loose shell draws in to its neck and sleeve
    /// openings. Older cuts step directly from the full thickness to skin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facing_depth_m: Option<f32>,
    pub torso_ease_m: f32,
    pub waist_taper: f32,
    pub neckline_width: f32,
    pub neckline_depth: f32,
    pub neckline_roundness: f32,
    pub drape: f32,
    pub section_roundness: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub legwear: Option<super::Legwear>,
    /// Knee-to-ankle fraction. Negative values reach up the fitted thigh on new cuts.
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
            collar: None,
            sleeves: None,
            tuck: None,
            upper_panels: None,
            front_suspension: None,
            front_fall: None,
            panel_tension: None,
            outer_front: None,
            neckline_shape: None,
            hem: None,
            binding_width_m: None,
            neck_binding_width_m: None,
            stitch_width_m: None,
            buttons: None,
            waist_slack_m: None,
            facing_depth_m: None,
            torso_ease_m: 0.008,
            waist_taper: 0.94,
            neckline_width: 0.075,
            neckline_depth: 0.012,
            neckline_roundness: 2.0,
            drape: 0.55,
            section_roundness: 2.05,
            legwear: None,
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
        self.collar = super::ShirtCollar::sample(seed, outfit);
        self.buttons = super::ButtonFinish::sample(seed, outfit);
        let seam = match outfit {
            HumanOutfit::Shirt | HumanOutfit::Blazer => 0.0012..0.0025,
            HumanOutfit::Tee | HumanOutfit::Polo => 0.0015..0.0034,
            HumanOutfit::Knitwear | HumanOutfit::Cardigan => 0.0018..0.0044,
        };
        self.stitch_width_m =
            Some(super::super::stream(seed, u64::from_le_bytes(*b"StitchSz")).random_range(seam));
        let slack = match outfit {
            HumanOutfit::Blazer => 0.001..0.004,
            HumanOutfit::Cardigan | HumanOutfit::Knitwear => 0.002..0.0065,
            _ => 0.0015..0.0075,
        };
        self.waist_slack_m =
            Some(super::super::stream(seed, u64::from_le_bytes(*b"ClothHip")).random_range(slack));
        let facing = match outfit {
            HumanOutfit::Tee | HumanOutfit::Knitwear => 0.027..0.044,
            HumanOutfit::Polo | HumanOutfit::Shirt => 0.032..0.055,
            HumanOutfit::Cardigan | HumanOutfit::Blazer => 0.040..0.062,
        };
        self.facing_depth_m =
            Some(super::super::stream(seed, u64::from_le_bytes(*b"TurnBack")).random_range(facing));
        self.tuck = ShirtTuck::sample(seed, outfit);
        self.upper_panels = super::UpperPanels::sample(seed, outfit);
        let range = match outfit {
            HumanOutfit::Tee | HumanOutfit::Knitwear => 0.24..0.94,
            HumanOutfit::Polo | HumanOutfit::Cardigan => 0.38..0.96,
            HumanOutfit::Shirt | HumanOutfit::Blazer => 0.55..0.99,
        };
        let suspension =
            super::super::stream(seed, u64::from_le_bytes(*b"TopDrape")).random_range(range);
        self.front_suspension = Some(suspension);
        let mut fabric = super::super::stream(seed, u64::from_le_bytes(*b"FrontLay"));
        self.front_fall = Some(fabric.random_range(0.42..0.94) + 0.56 * suspension);
        // Stiffer cloth spans local folds. Preserve the softer shape of a
        // close-fitting tee, with variation even within a given cut.
        let tension = match outfit {
            HumanOutfit::Knitwear | HumanOutfit::Tee => 0.44..0.67,
            HumanOutfit::Polo | HumanOutfit::Cardigan => 0.54..0.74,
            HumanOutfit::Shirt | HumanOutfit::Blazer => 0.63..0.81,
        };
        self.panel_tension = Some(fabric.random_range(tension) + 0.12 * suspension);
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
        match self.collar {
            Some(super::ShirtCollar::Band { .. }) => self.neckline_depth *= 0.40,
            Some(super::ShirtCollar::TurnDown {
                style: super::CollarStyle::Camp,
                ..
            }) => self.neckline_depth = 0.065 + 0.45 * self.neckline_depth,
            _ => {}
        }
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
        // A ringer tee can have matching cuffs. A contrast rib band
        // also occurs on its own, especially on finer knits.
        let mut rib = super::super::stream(seed, u64::from_le_bytes(*b"NeckRib1"));
        self.neck_binding_width_m = matches!(outfit, HumanOutfit::Tee | HumanOutfit::Knitwear)
            .then(|| match self.binding_width_m {
                Some(width) => Some((width * rib.random_range(0.76..1.32)).clamp(0.006, 0.025)),
                None if rib.random_bool(if outfit == HumanOutfit::Tee {
                    0.16
                } else {
                    0.22
                }) =>
                {
                    Some(rib.random_range(0.006..0.019))
                }
                _ => None,
            })
            .flatten();
        self.sleeves = Some(super::Sleeves::sample(seed, outfit, self));
    }
    pub(crate) fn sample_for(seed: u64, outfit: HumanOutfit) -> Self {
        let mut program = Self::sewn_base(seed, outfit);
        program.fit_legwear(seed, outfit, None);
        program
    }

    pub(in crate::scene::procedural_indoor::humans) fn sewn_base(
        seed: u64,
        outfit: HumanOutfit,
    ) -> Self {
        let mut rng = super::super::stream(seed, 0x5345574e435554);
        let mut fit = super::super::stream(seed, 0x5345574e464954);
        let mut program = Self {
            collar: None,
            sleeves: None,
            tuck: None,
            upper_panels: None,
            front_suspension: None,
            front_fall: None,
            panel_tension: None,
            outer_front: None,
            neckline_shape: None,
            hem: None,
            binding_width_m: None,
            neck_binding_width_m: None,
            stitch_width_m: None,
            buttons: None,
            waist_slack_m: None,
            facing_depth_m: None,
            torso_ease_m: fit.random_range(0.004..0.022),
            waist_taper: fit.random_range(0.85..1.04),
            neckline_width: rng.random_range(0.058..0.115),
            neckline_depth: rng.random_range(0.008..0.115),
            neckline_roundness: rng.random_range(1.05..3.4),
            drape: rng.random_range(0.18..0.92),
            section_roundness: rng.random_range(1.9..2.2),
            legwear: None,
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
        let stand = match self.collar {
            Some(super::ShirtCollar::Band { height_m }) => height_m * 0.55 * (1. - curve * front),
            _ => 0.,
        };
        p.y - neck + self.neckline_depth * curve * front - stand
    }
}
