//! Continuous cut, fall and grooming controls, independent of phenotype/palette.
use crate::scene::procedural_indoor::layout::stream;
use rand::Rng;
use serde::{Deserialize, Serialize};

/// IDs 0–7 retain the legacy selector mapping. Each selector supplies a topology;
/// length, layers, parting, sweep and curl are sampled within it.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[repr(u8)]
pub enum HairStyle {
    Buzz,
    SidePart,
    Bob,
    Swept,
    TightCurls,
    Bald,
    Bun,
    Ponytail,
    StraightLong,
    WavyLong,
    CurlyLong,
    LayeredLong,
    AsymmetricBob,
    Braid,
    TwinBraids,
    HighPonytail,
    Locs,
    Afro,
    Pixie,
}
impl HairStyle {
    pub const ALL: [Self; 19] = [
        Self::Buzz,
        Self::SidePart,
        Self::Bob,
        Self::Swept,
        Self::TightCurls,
        Self::Bald,
        Self::Bun,
        Self::Ponytail,
        Self::StraightLong,
        Self::WavyLong,
        Self::CurlyLong,
        Self::LayeredLong,
        Self::AsymmetricBob,
        Self::Braid,
        Self::TwinBraids,
        Self::HighPonytail,
        Self::Locs,
        Self::Afro,
        Self::Pixie,
    ];
    pub fn from_id(id: u8) -> Option<Self> {
        Self::ALL.get(id as usize).copied()
    }
    pub fn loose(self) -> bool {
        matches!(
            self,
            Self::Bob
                | Self::StraightLong
                | Self::WavyLong
                | Self::CurlyLong
                | Self::LayeredLong
                | Self::AsymmetricBob
                | Self::Locs
        )
    }
    pub fn falls(self) -> bool {
        self.loose()
            || matches!(
                self,
                Self::Braid | Self::TwinBraids | Self::Ponytail | Self::HighPonytail
            )
    }

    pub(in crate::scene::procedural_indoor::humans) fn tied(self) -> bool {
        matches!(
            self,
            Self::Bun | Self::Ponytail | Self::HighPonytail | Self::Braid | Self::TwinBraids
        )
    }

    pub(super) fn coiled(self) -> bool {
        matches!(self, Self::TightCurls | Self::Afro)
    }
}

/// Placement in head fractions and braid construction in rest-body metres.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HairTie {
    /// Lateral offset of one gather, or the centre of a twin pair, in head widths.
    pub offset: f32,
    /// Each twin root's distance from that centre, in head widths.
    pub twin_half_span: f32,
    /// Small opposing rise in head heights for twin ties.
    pub twin_rise: f32,
    /// Longitudinal distance for a strand to travel to the opposite side.
    pub braid_pitch_m: f32,
}
impl HairTie {
    pub fn sample(seed: u64, style: HairStyle) -> Option<Self> {
        style.tied().then(|| {
            let mut rng = stream(seed, 0x4841495254494553);
            let offset = if style == HairStyle::TwinBraids {
                rng.random_range(-0.025..0.025)
            } else {
                let x: f32 = rng.random_range(-1.0..1.0);
                x * x.abs() * 0.26
            };
            Self {
                offset,
                twin_half_span: rng.random_range(0.235..0.36),
                twin_rise: rng.random_range(-0.025..0.025),
                braid_pitch_m: rng.random_range(0.048..0.104),
            }
        })
    }
    fn valid(self) -> bool {
        (-0.30..=0.30).contains(&self.offset)
            && (0.22..=0.38).contains(&self.twin_half_span)
            && (-0.04..=0.04).contains(&self.twin_rise)
            && (0.042..=0.115).contains(&self.braid_pitch_m)
    }
}

/// Cut of the coiled mass, independently of overall crown length.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoilProfile {
    /// Fraction of outer length taken off at the temples.
    pub temple_taper: f32,
    /// How prominently neighbouring groups of curls resolve at the scalp surface.
    pub definition: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HairProgram {
    /// Direction of the straight fibre nap across the crown (radians).
    /// Saved cuts without this field retain their original texture coordinates.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub comb_angle_rad: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tie: Option<HairTie>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scalp_cut: Option<super::ScalpCut>,
    /// Curved part and crown whorl guide scalp combing; neither adds flyaways.
    pub part_curve: f32,
    pub crown_whorl: f32,
    /// Free hair below the jaw/nape reference, metres at nominal adult stature.
    pub drop_m: f32,
    pub layers: f32,
    /// Left and right temple graduation, from full length to near the cheek.
    pub face_frame: [f32; 2],
    /// Loose groups worn in front of the left and right shoulders, respectively.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub front_sections: Option<[u8; 2]>,
    /// Variation in loc section, bend and crown root relief.
    pub loc_relief: f32,
    /// Number of overlapping combed sections when a fringe is worn.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fringe_groups: Option<u8>,
    /// Crown loft for a rounded, coiled cut, in metres.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coil_loft_m: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coil_profile: Option<CoilProfile>,
    pub spread: f32,
    pub sweep: f32,
    pub wave_length_m: f32,
    pub curl_radius_m: f32,
    pub clump_width_m: f32,
    pub bangs: f32,
    pub tie_height: f32,
    pub flyaways: f32,
}
impl Default for HairProgram {
    fn default() -> Self {
        Self {
            comb_angle_rad: None,
            tie: None,
            scalp_cut: None,
            part_curve: 0.15,
            crown_whorl: 0.25,
            drop_m: 0.32,
            layers: 0.35,
            face_frame: [0.; 2],
            front_sections: None,
            loc_relief: 0.,
            fringe_groups: None,
            coil_loft_m: None,
            coil_profile: None,
            spread: 1.,
            sweep: 0.1,
            wave_length_m: 0.19,
            curl_radius_m: 0.012,
            clump_width_m: 0.013,
            bangs: 0.,
            tie_height: 0.45,
            flyaways: 0.15,
        }
    }
}
impl HairProgram {
    pub fn sample(seed: u64) -> Self {
        let mut rng = stream(seed, 0x4841495243555453);
        let mut guides = stream(seed, 0x4841495247554944);
        let mut framing = stream(seed, 0x484149524652414d);
        let mut drape = stream(seed, u64::from_le_bytes(*b"HairWear"));
        let mut coils = stream(seed, u64::from_le_bytes(*b"CoilTrim"));
        let forward_chance = drape.random_range(0.32..0.85);
        let front_sections = std::array::from_fn(|_| {
            if drape.random_bool(forward_chance) {
                drape.random_range(3..=6)
            } else {
                0
            }
        });
        let length = framing.random_range(0.04..0.85);
        let part = framing.random_range(-0.24..0.24);
        Self {
            comb_angle_rad: Some(
                stream(seed, u64::from_le_bytes(*b"ScalpNap")).random_range(-0.48..0.48),
            ),
            tie: None,
            scalp_cut: Some(super::ScalpCut::sample(seed)),
            part_curve: guides.random_range(-0.65..0.65),
            crown_whorl: guides.random_range(-0.8..0.8),
            drop_m: rng.random_range(0.16..0.56),
            layers: rng.random_range(0.10..0.85),
            front_sections: Some(front_sections),
            face_frame: [length - part, length + part].map(|v: f32| v.clamp(0., 0.95)),
            loc_relief: framing.random_range(0.25..1.0),
            fringe_groups: Some(framing.random_range(6..=11)),
            coil_loft_m: Some(0.020 + 0.098 * framing.random::<f32>().powf(1.6)),
            coil_profile: Some(CoilProfile {
                temple_taper: coils.random_range(0.22..0.90),
                definition: coils.random_range(0.14..0.96),
            }),
            spread: rng.random_range(0.85..1.28),
            sweep: rng.random_range(-0.65..0.65),
            wave_length_m: rng.random_range(0.11..0.29),
            curl_radius_m: rng.random_range(0.006..0.027),
            clump_width_m: rng.random_range(0.009..0.022),
            bangs: if rng.random_bool(0.28) {
                rng.random_range(0.35..0.95)
            } else {
                0.
            },
            tie_height: rng.random_range(0.18..0.78),
            flyaways: rng.random_range(0.05..0.35),
        }
    }
    pub(crate) fn comb_heading(&self, style: HairStyle) -> Option<f32> {
        self.comb_angle_rad
            .filter(|_| !matches!(style, HairStyle::Bald | HairStyle::Locs) && !style.coiled())
            .map(|angle| angle * if style.tied() { 0.28 } else { 1. })
    }

    pub(crate) fn wears_fringe(&self, style: HairStyle) -> bool {
        !matches!(
            style,
            HairStyle::Buzz
                | HairStyle::Bald
                | HairStyle::TightCurls
                | HairStyle::Afro
                | HairStyle::Locs
        ) && (self.bangs > 0.
            || self.comb_angle_rad.is_none()
                && matches!(style, HairStyle::Pixie | HairStyle::Swept))
    }

    pub(crate) fn fit_style(&mut self, seed: u64, style: HairStyle) {
        self.tie = HairTie::sample(seed, style);
        if matches!(style, HairStyle::Pixie | HairStyle::Swept) && self.bangs == 0. {
            let mut cut = stream(seed, u64::from_le_bytes(*b"FringeOn"));
            if cut.random_bool(0.43) {
                self.bangs = cut.random_range(0.20..0.74);
            }
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self
            .comb_angle_rad
            .is_some_and(|v| !(-0.50..=0.50).contains(&v))
        {
            return Err("invalid scalp comb angle".into());
        }
        if self.tie.is_some_and(|tie| !tie.valid()) {
            return Err("invalid scalp gather or braid pitch".into());
        }
        if self.scalp_cut.is_some_and(|cut| !cut.valid()) {
            return Err("invalid fitted scalp cut".into());
        }
        if self
            .front_sections
            .is_some_and(|s| s.iter().any(|&n| n != 0 && !(3..=6).contains(&n)))
            || self.face_frame.iter().any(|v| !(0.0..=1.).contains(v))
            || self.fringe_groups.is_some_and(|n| !(5..=12).contains(&n))
            || self
                .coil_loft_m
                .is_some_and(|v| !(0.015..=0.125).contains(&v))
            || self.coil_profile.is_some_and(|c| {
                !(0.0..=1.).contains(&c.temple_taper) || !(0.0..=1.).contains(&c.definition)
            })
        {
            return Err("invalid face framing, fringe count, or coil loft".into());
        }
        for (v, lo, hi) in [
            (self.part_curve, -1., 1.),
            (self.crown_whorl, -1., 1.),
            (self.drop_m, 0.08, 0.65),
            (self.layers, 0., 1.),
            (self.loc_relief, 0., 1.),
            (self.spread, 0.7, 1.4),
            (self.sweep, -1., 1.),
            (self.wave_length_m, 0.08, 0.40),
            (self.curl_radius_m, 0.002, 0.04),
            (self.clump_width_m, 0.006, 0.03),
            (self.bangs, 0., 1.),
            (self.tie_height, 0., 1.),
            (self.flyaways, 0., 0.5),
        ] {
            if !v.is_finite() || !(lo..=hi).contains(&v) {
                return Err("invalid continuous hair cut or grooming parameter".into());
            }
        }
        Ok(())
    }
}

/// Supported lower hair follows the torso while scalp/temple roots follow the
/// head. Used identically by static construction and GPU/annotation skinning.
pub(crate) fn torso_weight(style: u8, below_head_m: f32, stature: f32) -> f32 {
    if !HairStyle::from_id(style).is_some_and(HairStyle::falls) {
        return 0.;
    }
    let scale = stature / 1.75;
    let t = ((below_head_m / scale - 0.045) / 0.24).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cuts_are_seeded_continuous_and_legacy_ids_stay_stable() {
        let mut lengths = std::collections::HashSet::new();
        for seed in 0..512 {
            let p = HairProgram::sample(seed);
            assert_eq!(p, HairProgram::sample(seed));
            p.validate().unwrap();
            lengths.insert(p.drop_m.to_bits());
        }
        assert!(lengths.len() > 500);
        assert_eq!(HairStyle::from_id(5), Some(HairStyle::Bald));
        assert_eq!(HairStyle::from_id(7), Some(HairStyle::Ponytail));
        assert_eq!(HairStyle::from_id(19), None);
        assert_eq!(torso_weight(8, 0., 1.75), 0.);
        assert_eq!(torso_weight(8, 0.4, 1.75), 1.);
        let invalid = HairProgram {
            drop_m: f32::NAN,
            ..HairProgram::default()
        };
        assert!(invalid.validate().is_err());
    }
}
