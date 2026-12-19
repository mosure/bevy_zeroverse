//! Continuous cut, fall and grooming controls, independent of phenotype/palette.
use crate::scene::procedural_indoor::layout::stream;
mod bun;
pub use bun::{BunPattern, BunShape};
mod locs;
pub use locs::LocCut;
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
    /// Crown combing dimensions. Unrecorded grooms retain the earlier relief.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combing: Option<TieCombing>,
    /// Construction of a worn plait. Older saved ties use their original strands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub braid: Option<BraidPattern>,
    /// Dressing of a wound or folded bun. Missing on earlier saved ties.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bun: Option<BunPattern>,
}

/// The two sides of a divided groom share hair volume. All distances are in
/// the nominal wearer's rest frame, like the length and pitch of the cut.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BraidPattern {
    pub fullness: f32,
    pub left_share: f32,
    pub loose_end_m: f32,
    /// Opposing length adjustment for the left and right plaits.
    pub twin_stagger: f32,
    /// Fractional change in crossing frequency from the middle to the ends.
    pub pitch_gradient: f32,
    pub starting_angle: f32,
    pub reverse: bool,
}

impl BraidPattern {
    fn sample(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"PlaitCut"));
        Self {
            fullness: r.random_range(0.78..1.14),
            left_share: r.random_range(0.42..0.58),
            loose_end_m: r.random_range(0.022..0.075),
            twin_stagger: r.random_range(-0.048..0.048),
            pitch_gradient: r.random_range(-0.13..0.32),
            starting_angle: r.random_range(0.0..std::f32::consts::TAU),
            reverse: r.random(),
        }
    }

    fn valid(self) -> bool {
        (0.75..=1.2).contains(&self.fullness)
            && (0.40..=0.60).contains(&self.left_share)
            && (0.018..=0.080).contains(&self.loose_end_m)
            && (-0.05..=0.05).contains(&self.twin_stagger)
            && (-0.15..=0.35).contains(&self.pitch_gradient)
            && (0.0..=std::f32::consts::TAU).contains(&self.starting_angle)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TieCombing {
    pub sections: u8,
    pub relief_m: f32,
    /// Extent behind the crown in head-depth radii. Zero is an unparted gather.
    pub part_end: f32,
}

impl HairTie {
    pub fn sample(seed: u64, style: HairStyle) -> Option<Self> {
        style.tied().then(|| {
            let mut rng = stream(seed, 0x4841495254494553);
            let mut crown = stream(seed, u64::from_le_bytes(*b"TiedComb"));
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
                braid: matches!(style, HairStyle::Braid | HairStyle::TwinBraids)
                    .then(|| BraidPattern::sample(seed)),
                bun: (style == HairStyle::Bun).then(|| BunPattern::sample(seed)),
                combing: Some(TieCombing {
                    sections: crown.random_range(17..=32),
                    relief_m: crown.random_range(0.0013..0.0048),
                    part_end: if style == HairStyle::TwinBraids {
                        crown.random_range(0.72..0.98)
                    } else if crown.random_bool(0.34) {
                        crown.random_range(0.13..0.60)
                    } else {
                        0.
                    },
                }),
            }
        })
    }
    fn valid(self) -> bool {
        (-0.30..=0.30).contains(&self.offset)
            && (0.22..=0.38).contains(&self.twin_half_span)
            && (-0.04..=0.04).contains(&self.twin_rise)
            && (0.042..=0.115).contains(&self.braid_pitch_m)
            && self.braid.is_none_or(BraidPattern::valid)
            && self.bun.is_none_or(BunPattern::valid)
            && self.combing.is_none_or(|c| {
                (16..=34).contains(&c.sections)
                    && (0.001..=0.006).contains(&c.relief_m)
                    && (0.0..=1.).contains(&c.part_end)
            })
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

/// Curl groups that break the silhouette of a coiled cut. Lengths and density
/// refer to the rest head, so changing the pose or stature retains the groom.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoilGroups {
    /// Nominal radius setting from which group length, width and relief vary.
    pub turn_radius_m: f32,
    pub groups_per_m2: f32,
    /// Redistribute the cut between the crown (positive) and sides (negative).
    pub crown_bias: f32,
    pub side_bias: f32,
}

impl CoilGroups {
    fn sample(seed: u64) -> Self {
        let mut rng = stream(seed, u64::from_le_bytes(*b"CoilForm"));
        Self {
            turn_radius_m: rng.random_range(0.0045..0.0115),
            groups_per_m2: rng.random_range(2200.0..4100.0),
            crown_bias: rng.random_range(-0.34..0.21),
            side_bias: (rng.random::<f32>() - rng.random::<f32>()) * 0.16,
        }
    }

    fn valid(self) -> bool {
        (0.004..=0.012).contains(&self.turn_radius_m)
            && (2000.0..=4200.0).contains(&self.groups_per_m2)
            && (-0.35..=0.22).contains(&self.crown_bias)
            && (-0.16..=0.16).contains(&self.side_bias)
    }
}

/// Lateral travel of the tips as a fraction of head width. A shared sweep
/// combs the whole fringe to one side. An opening separates the two banks.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FringeLay {
    pub sweep: f32,
    pub opening: f32,
}

impl FringeLay {
    fn sample(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"FringePt"));
        let sign = if r.random() { 1. } else { -1. };
        match r.random_range(0..10) {
            0..=3 => Self {
                sweep: sign * r.random_range(0.0..0.065),
                opening: 0.,
            },
            4..=7 => Self {
                sweep: sign * r.random_range(0.13..0.27),
                opening: 0.,
            },
            _ => Self {
                sweep: sign * r.random_range(0.0..0.07),
                opening: r.random_range(0.12..0.21),
            },
        }
    }

    pub(super) fn travel(self, lateral: f32, part: f32) -> f32 {
        let bank = ((lateral - part) * 3.6).clamp(-1., 1.);
        (self.sweep + self.opening * bank) * (1. - 0.76 * lateral.abs().min(1.).powi(2))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HairProgram {
    /// Scale the fitted scalp shell in the same frame as the attached locks.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub scale_with_head: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fringe_lay: Option<FringeLay>,
    /// How far the shorter tip of each combed section can finish above its neighbour.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fringe_graduation: Option<f32>,
    /// Shape of the visible fringe between this wearer's crown and brows.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fringe_hem: Option<super::FringeHem>,
    /// Direction of the straight fibre nap across the crown (radians).
    /// Saved cuts without this field retain their original texture coordinates.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub comb_angle_rad: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tie: Option<HairTie>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scalp_cut: Option<super::ScalpCut>,
    /// Length of the transition from exposed skin to full volume. Earlier
    /// saves close the boundary with vertical faces instead.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub root_fade_m: Option<f32>,
    /// Guard progression around the sides and nape of a close cut.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clipper: Option<super::ClipperTaper>,
    /// Short-cut edge fitted to each ear. Absent in earlier saved grooms.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temple_cut: Option<super::TempleCut>,
    /// Receded frontal hair, a thinning vertex, or both on a short cut.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coverage: Option<super::ScalpCoverage>,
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
    /// Support lengths in front of the shoulders on the fitted clothing.
    /// Older cuts keep their original guide paths and joint weights.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub collar_drape: bool,
    /// Variation in loc section, bend and crown root relief.
    pub loc_relief: f32,
    /// Diameter, worn length and layering of individually rooted locs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loc_cut: Option<LocCut>,
    /// Number of overlapping combed sections when a fringe is worn.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fringe_groups: Option<u8>,
    /// Crown loft for a rounded, coiled cut, in metres.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coil_loft_m: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coil_profile: Option<CoilProfile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coil_groups: Option<CoilGroups>,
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
            scale_with_head: false,
            fringe_lay: None,
            fringe_graduation: None,
            fringe_hem: None,
            comb_angle_rad: None,
            tie: None,
            scalp_cut: None,
            root_fade_m: None,
            clipper: None,
            temple_cut: None,
            coverage: None,
            part_curve: 0.15,
            crown_whorl: 0.25,
            drop_m: 0.32,
            layers: 0.35,
            face_frame: [0.; 2],
            front_sections: None,
            collar_drape: false,
            loc_relief: 0.,
            loc_cut: None,
            fringe_groups: None,
            coil_loft_m: None,
            coil_profile: None,
            coil_groups: None,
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
            scale_with_head: true,
            fringe_lay: Some(FringeLay::sample(seed)),
            fringe_graduation: None,
            fringe_hem: None,
            comb_angle_rad: Some(
                stream(seed, u64::from_le_bytes(*b"ScalpNap")).random_range(-0.48..0.48),
            ),
            tie: None,
            scalp_cut: Some(super::ScalpCut::sample(seed)),
            root_fade_m: Some(
                stream(seed, u64::from_le_bytes(*b"HairRoot")).random_range(0.008..0.018),
            ),
            clipper: None,
            temple_cut: None,
            coverage: None,
            part_curve: guides.random_range(-0.65..0.65),
            crown_whorl: guides.random_range(-0.8..0.8),
            drop_m: rng.random_range(0.16..0.56),
            layers: rng.random_range(0.10..0.85),
            front_sections: Some(front_sections),
            collar_drape: false,
            face_frame: [length - part, length + part].map(|v: f32| v.clamp(0., 0.95)),
            loc_relief: framing.random_range(0.25..1.0),
            loc_cut: None,
            fringe_groups: Some(framing.random_range(6..=11)),
            coil_loft_m: Some(0.020 + 0.098 * framing.random::<f32>().powf(1.6)),
            coil_profile: Some(CoilProfile {
                temple_taper: coils.random_range(0.22..0.90),
                definition: coils.random_range(0.14..0.96),
            }),
            coil_groups: None,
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
        self.collar_drape = style.loose() && self.front_sections.is_some_and(|s| s != [0, 0]);
        self.loc_cut = (style == HairStyle::Locs).then(|| LocCut::sample(seed));
        self.temple_cut = super::TempleCut::sample(seed, style);
        self.tie = HairTie::sample(seed, style);
        self.coil_groups = style.coiled().then(|| CoilGroups::sample(seed));
        if matches!(style, HairStyle::Pixie | HairStyle::Swept) && self.bangs == 0. {
            let mut cut = stream(seed, u64::from_le_bytes(*b"FringeOn"));
            if cut.random_bool(0.43) {
                self.bangs = cut.random_range(0.20..0.74);
            }
        }
        self.fringe_graduation = self
            .wears_fringe(style)
            .then(|| stream(seed, u64::from_le_bytes(*b"TipsGrad")).random_range(0.09..0.39));
        self.fringe_hem = self
            .wears_fringe(style)
            .then(|| super::FringeHem::sample(seed));
        (self.coverage, self.clipper) = if self.wears_fringe(style) {
            (None, None)
        } else {
            (
                super::ScalpCoverage::sample(seed, style),
                super::ClipperTaper::sample(seed, style),
            )
        };
    }

    pub(crate) fn worn_clipper(&self, style: HairStyle) -> Option<super::ClipperTaper> {
        self.clipper.filter(|_| {
            self.scalp_cut.is_some()
                && super::ClipperTaper::supports(style)
                && !self.wears_fringe(style)
        })
    }

    pub(crate) fn worn_temple_cut(&self, style: HairStyle) -> Option<super::TempleCut> {
        self.temple_cut
            .filter(|_| super::TempleCut::supports(style))
    }

    pub(crate) fn worn_coverage(&self, style: HairStyle) -> Option<super::ScalpCoverage> {
        self.coverage
            .filter(|_| super::ScalpCoverage::frequency(style) > 0. && !self.wears_fringe(style))
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.loc_cut.is_some_and(|c| !c.valid()) {
            return Err("invalid loc diameter, worn length, layering or tip taper".into());
        }
        if self.fringe_hem.is_some_and(|hem| !hem.valid()) {
            return Err("invalid fringe fullness, end width, arch or loft".into());
        }
        if self
            .fringe_graduation
            .is_some_and(|v| !(0.0..=0.42).contains(&v))
        {
            return Err("invalid combed fringe graduation".into());
        }
        if self.coil_groups.is_some_and(|c| !c.valid()) {
            return Err("invalid coiled cut shape or curl group size/density".into());
        }
        if self.fringe_lay.is_some_and(|f| {
            f.sweep.abs() > 0.28 || !f.sweep.is_finite() || !(0.0..=0.22).contains(&f.opening)
        }) {
            return Err("invalid fringe sweep or part opening".into());
        }
        if self
            .comb_angle_rad
            .is_some_and(|v| !(-0.50..=0.50).contains(&v))
        {
            return Err("invalid scalp comb angle".into());
        }
        if self.tie.is_some_and(|tie| !tie.valid()) {
            return Err("invalid scalp gather, braid or bun construction".into());
        }
        if self.scalp_cut.is_some_and(|cut| !cut.valid()) {
            return Err("invalid fitted scalp cut".into());
        }
        if self
            .root_fade_m
            .is_some_and(|v| !(0.005..=0.025).contains(&v))
        {
            return Err("invalid hairline root transition".into());
        }
        if self.temple_cut.is_some_and(|cut| !cut.valid()) {
            return Err("invalid sideburn or ear rim cut".into());
        }
        if self
            .clipper
            .is_some_and(|c| !c.valid() || self.scalp_cut.is_none())
        {
            return Err("invalid clipper taper or missing scalp cut".into());
        }
        if self.coverage.is_some_and(|c| !c.valid()) {
            return Err("invalid frontal or crown hair coverage".into());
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
    fn collar_support_is_recorded_only_for_lengths_worn_forward() {
        for style in HairStyle::ALL {
            for sections in [[0, 0], [4, 0], [0, 5], [6, 4]] {
                let mut cut = HairProgram::sample(97);
                cut.front_sections = Some(sections);
                cut.fit_style(97, style);
                let enabled = style.loose() && sections != [0, 0];
                assert_eq!(cut.collar_drape, enabled);
                let mut data = serde_json::to_value(&cut).unwrap();
                assert_eq!(data.get("collar_drape").is_some(), enabled);
                assert_eq!(
                    serde_json::from_value::<HairProgram>(data.clone()).unwrap(),
                    cut
                );
                data.as_object_mut().unwrap().remove("collar_drape");
                cut.collar_drape = false;
                let old: HairProgram = serde_json::from_value(data).unwrap();
                assert_eq!(old, cut);
            }
        }
    }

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
