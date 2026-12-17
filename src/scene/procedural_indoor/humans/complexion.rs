//! Actor-local pigmentation coordinates. Geometry and projection use the same
//! fitted eye landmarks in a standing, seated or motion-rest build.
use super::{finishes::Complexion, stream};
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

pub(crate) mod lines;

/// Shared by the color mip chain and the transient facial slope grid.
pub(crate) const FACE_CHART_SIZE: usize = 128;

/// Independent controls for diffuse pigmentation and the thin lipid film on
/// exposed facial skin. The film uses Bevy's dielectric clearcoat lobe.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SkinFinish {
    pub mottling: f32,
    pub spot_density: f32,
    pub film_strength: f32,
    pub film_roughness: f32,
}

impl SkinFinish {
    fn sample(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"SkinSurf"));
        Self {
            mottling: r.random_range(0.23..1.0),
            spot_density: if r.random_bool(0.46) {
                r.random::<f32>()
            } else {
                0.
            },
            film_strength: if r.random_bool(0.19) {
                0.
            } else {
                r.random_range(0.12..0.52)
            },
            film_roughness: r.random_range(0.27..0.53),
        }
    }
    fn valid(self) -> bool {
        [self.mottling, self.spot_density]
            .into_iter()
            .all(|v| (0.0..=1.).contains(&v))
            && (0.0..=0.55).contains(&self.film_strength)
            && (0.24..=0.58).contains(&self.film_roughness)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LipPigment {
    /// Soft transition at the cutaneous border, in fractions of mouth half-width.
    pub border_softness: f32,
    pub upper_shade: f32,
    pub lower_flush: f32,
    /// Fitted intraoral geometry and tissue colours. Older portraits omit it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oral: Option<super::oral::OralAppearance>,
}

fn smooth_lip(x: f32) -> f32 {
    let t = x.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

impl LipPigment {
    fn sample(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"LipColor"));
        Self {
            border_softness: r.random_range(0.034..0.084),
            upper_shade: r.random_range(0.02..0.19),
            lower_flush: r.random_range(0.04..0.34),
            oral: Some(super::oral::OralAppearance::sample(seed)),
        }
    }

    /// Pigment coverage from signed distance in mouth half-widths to the Cupid's bow and the lower arc.
    /// The outer geometric region includes extra quads around both curves.
    pub(crate) fn coverage(self, p: Vec2) -> f32 {
        let x = p.x.abs();
        let bow = (1. - ((x - 0.265) / 0.26).powi(2)).max(0.).powi(2);
        let taper = (1. - x * x).max(0.);
        let upper = (0.190 + 0.072 * bow) * taper;
        let lower = 0.166 * taper;
        smooth_lip((upper - p.y).min(p.y + lower) / self.border_softness)
            * smooth_lip((0.945 - x) / 0.11)
    }

    fn valid(self) -> bool {
        (0.03..=0.09).contains(&self.border_softness)
            && (0.0..=0.20).contains(&self.upper_shade)
            && (0.0..=0.35).contains(&self.lower_flush)
            && self.oral.is_none_or(super::oral::OralAppearance::valid)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FacePigment {
    /// Pigmented lash-root coverage on the upper and lower mobile margins.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lid_margins: Option<[f32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lips: Option<LipPigment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish: Option<SkinFinish>,
    pub cheek_flush: f32,
    pub nose_flush: f32,
    pub under_eye: f32,
    /// Share of the maximum number of individually placed marks.
    pub freckles: f32,
    pub brow_density: f32,
    pub cheek_height_m: f32,
}

impl FacePigment {
    pub(super) fn sample(seed: u64) -> Self {
        let mut rng = stream(seed, u64::from_le_bytes(*b"FaceTone"));
        let mut lashes = stream(seed, u64::from_le_bytes(*b"LidRoots"));
        Self {
            lid_margins: Some([
                lashes.random_range(0.20..0.79),
                lashes.random_range(0.025..0.37),
            ]),
            lips: Some(LipPigment::sample(seed)),
            finish: Some(SkinFinish::sample(seed)),
            cheek_flush: rng.random_range(0.13..0.93),
            nose_flush: rng.random_range(0.06..0.79),
            under_eye: rng.random_range(0.12..0.88),
            freckles: if rng.random_bool(0.43) {
                rng.random::<f32>().powf(1.3)
            } else {
                0.
            },
            brow_density: rng.random_range(0.36..0.94),
            cheek_height_m: rng.random_range(-0.035..-0.021),
        }
    }
    pub(super) fn valid(self) -> bool {
        [
            self.cheek_flush,
            self.nose_flush,
            self.under_eye,
            self.freckles,
            self.brow_density,
        ]
        .into_iter()
        .all(|v| (0.0..=1.).contains(&v))
            && (-0.040..=-0.015).contains(&self.cheek_height_m)
            && self.finish.is_none_or(SkinFinish::valid)
            && self.lips.is_none_or(LipPigment::valid)
            && self
                .lid_margins
                .is_none_or(|p| p.iter().all(|v| (0.0..=1.).contains(v)))
    }
}

/// UV row where the opaque hair shell emerges from facial skin.
pub(crate) const ROOT_V: f32 = 0.035;

/// The front of a head occupies the upper portion of the chart. The last
/// column is neutral skin along its full height. The brow strip is inset.
pub(crate) fn face_uv(angle: f32, height: f32) -> Vec2 {
    Vec2::new(
        0.5 + angle / 3.20,
        (0.34 - 3.45 * height).clamp(0.015, 0.765),
    )
}

/// Skin pigment clamps to its neutral top edge here. The ambient-occlusion
/// sampler repeats V into a dedicated strip below the facial chart. Keep both
/// source UV axes to preserve a tangent frame even on the flat cavity floor.
pub(crate) fn nasal_uv(source: Vec2, visibility: f32) -> Vec2 {
    Vec2::new(
        0.17 + 0.62 * (1. - visibility) + 0.004 * (source.x - 0.5),
        -0.12 + 0.025 * (source.y - 0.5),
    )
}

// The color sampler clamps to the last row. The independent AO sampler
// repeats V into ordinary exposed skin. Keep both source axes for tangents.
pub(crate) fn lid_margin_uv(source: Vec2, coverage: f32) -> Vec2 {
    Vec2::new(
        0.06 + 0.22 * coverage + 0.001 * (source.x - 0.5),
        1.52 + 0.012 * source.y,
    )
}

pub(crate) fn brow_uv(outward: f32, across: f32) -> Vec2 {
    Vec2::new(0.04 + 0.92 * outward, 0.80 + 0.17 * across)
}

// Leave the left gutter for the shadowed, inward-facing oral lining. Both
// tissues use the existing lip draw and have enough separation for filtering.
pub(crate) fn lip_uv(point: Vec2) -> Vec2 {
    Vec2::new(0.56 + 0.41 * point.x, 0.50 + point.y / 0.80)
}

pub(crate) fn lip_point(uv: Vec2) -> Vec2 {
    Vec2::new((uv.x - 0.56) / 0.41, (uv.y - 0.50) * 0.80)
}

/// Inset independent fibre strips. Their neutral gutters protect minification.
pub(crate) fn paired_brow_uv(side: usize, outward: f32, across: f32, fitted: bool) -> Vec2 {
    // Give the bottom row at least a texel of separation at 32x32.
    let y = if fitted {
        0.777 + 0.095 * side as f32
    } else {
        0.785 + 0.118 * side as f32
    };
    Vec2::new(0.04 + 0.92 * outward, y + 0.079 * across)
}

pub(crate) const NAIL_ROOT: f32 = 0.47;
pub(crate) const NAIL_SPAN: f32 = 0.34;

pub(super) fn nail_uv(along: f32, across: f32) -> Vec2 {
    let curve = 0.035 * (1. - 2. * along) * across.abs();
    Vec2::new(
        NAIL_ROOT + NAIL_SPAN * (along + curve),
        1.56 + 0.057 * across,
    )
}

#[derive(Clone, Copy)]
pub(super) struct SkinMapping {
    eyes: Vec3,
    inv_scale: f32,
    parted: bool,
    repeat: f32,
    phase: Vec2,
}
impl SkinMapping {
    pub(super) fn new(eyes: [Vec3; 2], tone: &Complexion, h: &super::IndoorHuman) -> Self {
        // The cut determines which scalp is visible. Fading its roots may
        // slide the V coordinate but must not move the underlying chart.
        let parted = h.has_parted_crown();
        Self {
            eyes: (eyes[0] + eyes[1]) * 0.5,
            inv_scale: 0.064 / eyes[0].distance(eyes[1]),
            parted,
            repeat: tone.pore_repeat,
            phase: Vec2::from_array(tone.pore_phase),
        }
    }

    pub(super) fn facial(self, p: Vec3) -> bool {
        let d = (p - self.eyes) * self.inv_scale;
        // The nape must not mirror a frontal face. All transitions fall
        // outside the compact pigment fields in the atlas.
        d.x.abs() < 0.12
            && ((-0.122..0.102).contains(&d.y) && d.z < 0.078
                || self.parted && (0.055..0.17).contains(&d.y) && d.z < 0.19)
    }

    pub(super) fn uv(self, rest: Vec3, original: Vec2, facial: bool) -> Vec2 {
        if facial {
            let q = (rest - self.eyes) * self.inv_scale;
            let mut uv = face_uv(q.x.atan2(0.072 - q.z), q.y);
            if self.parted && q.y > 0.040 {
                // Avoid polar wrapping behind the top of the skull.
                // V is fitted to the hairline in map_roots. Let U run
                // diagonally along the part, including on a centre part.
                let crown_u = (0.5 + 2.85 * q.x + 1.12 * (q.z - 0.070)).clamp(0.08, 0.92);
                let w = super::eyes::smoothstep(0.040, 0.063, q.y);
                uv.x += w * (crown_u - uv.x);
            }
            uv
        } else {
            // Albedo clamps to the neutral border. The independent pore
            // normal and roughness samplers repeat at their original scale.
            original * self.repeat + self.phase + Vec2::new(32., 0.)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampled_pigment_and_film_can_vary_independently_and_replay() {
        let mut groups = [0; 4];
        let mut strengths = Vec::new();
        for seed in 0..2048 {
            let pigment = FacePigment::sample(seed);
            assert_eq!(pigment, FacePigment::sample(seed));
            assert!(pigment.valid());
            let finish = pigment.finish.unwrap();
            groups[usize::from(finish.spot_density > 0.)
                + 2 * usize::from(finish.film_strength > 0.)] += 1;
            strengths.push(finish.film_strength);
        }
        assert!(groups.iter().all(|&count| count > 100), "{groups:?}");
        strengths.sort_by(f32::total_cmp);
        assert_eq!(strengths[102], 0.);
        assert!(strengths[1024] > 0.20 && strengths[1945] > 0.45);
        println!("skin finish groups in 2048 actors [dry, dry with spots, film, film with spots] {groups:?}");

        let mut pigment = FacePigment::sample(12);
        pigment.finish.as_mut().unwrap().mottling = f32::NAN;
        assert!(!pigment.valid());
        pigment.finish = None;
        let legacy = serde_json::to_value(pigment).unwrap();
        assert!(legacy.get("finish").is_none());
        assert_eq!(
            serde_json::from_value::<FacePigment>(legacy).unwrap(),
            pigment
        );
    }
}
