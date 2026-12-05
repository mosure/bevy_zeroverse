//! Per-camera selection and bounded inverse-CDF controls for RGB acquisition.
use super::SensorArtifactSettings;
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SamplingCurve {
    /// -1 favors the low end, +1 the high end of the original distribution.
    pub bias: f32,
    /// Zero fixes the median. One allows the full range.
    pub spread: f32,
}

impl Default for SamplingCurve {
    fn default() -> Self {
        Self {
            bias: 0.,
            spread: 1.,
        }
    }
}

impl SamplingCurve {
    pub fn quantile(self, q: f32) -> f32 {
        crate::camera::lens::unit_quantile(q, self.bias, self.spread)
    }

    pub(super) fn validate(self, name: &str) -> Result<(), String> {
        if (-1.0..=1.).contains(&self.bias) && (0.0..=1.).contains(&self.spread) {
            Ok(())
        } else {
            Err(format!(
                "{name} requires bias in [-1,1] and spread in [0,1]"
            ))
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EffectSampling {
    /// Conditional on the camera being eligible for this effect.
    pub probability: f32,
    pub strength: SamplingCurve,
}
impl Default for EffectSampling {
    fn default() -> Self {
        Self {
            probability: 1.,
            strength: SamplingCurve::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SensorSampling {
    pub blur: EffectSampling,
    pub smudge: EffectSampling,
    pub flare: EffectSampling,
    pub noise: EffectSampling,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SensorEffect {
    Blur,
    Smudge,
    Flare,
    Noise,
}

impl SensorEffect {
    pub const ALL: [Self; 4] = [Self::Blur, Self::Smudge, Self::Flare, Self::Noise];

    pub(crate) fn key(self) -> &'static str {
        match self {
            Self::Blur => "blur",
            Self::Smudge => "smudge",
            Self::Flare => "flare",
            Self::Noise => "noise",
        }
    }

    fn settings(self, s: &SensorArtifactSettings) -> (f32, EffectSampling) {
        match self {
            Self::Blur => (s.blur, s.sampling.blur),
            Self::Smudge => (s.smudge, s.sampling.smudge),
            Self::Flare => (s.flare, s.sampling.flare),
            Self::Noise => (s.noise, s.sampling.noise),
        }
    }

    pub(super) fn validate(self, s: &SensorArtifactSettings) -> Result<(), String> {
        let (_, effect) = self.settings(s);
        if !(0.0..=1.).contains(&effect.probability) {
            return Err(format!(
                "sensor.sampling.{}.probability must be in [0,1]",
                self.key()
            ));
        }
        effect.strength.validate(self.key())
    }

    pub(crate) fn probability(self, s: &SensorArtifactSettings) -> f32 {
        let (limit, effect) = self.settings(s);
        if limit > 0. {
            effect.probability
        } else {
            0.
        }
    }

    pub(super) fn selected(self, s: &SensorArtifactSettings, seed: u64, camera: usize) -> bool {
        let p = self.probability(s);
        if p == 0. || p == 1. {
            return p == 1.;
        }
        // Separate streams keep interventions on one artifact from moving the others.
        let domain = match self {
            Self::Blur => 0x5342_4c52,
            Self::Smudge => 0x5353_4d47,
            Self::Flare => 0x5346_4c52,
            Self::Noise => 0x534e_4f49,
        };
        crate::scene::procedural_indoor::layout::stream(seed, (domain << 32) | camera as u64)
            .random::<f32>()
            < p
    }

    /// Conditional quantile in the renderer's units: major radius (px at 512),
    /// smudge mix, flare gain, or signal-dependent noise coefficient.
    pub fn strength_quantile(self, s: &SensorArtifactSettings, q: f32) -> f32 {
        let (limit, effect) = self.settings(s);
        let u = effect.strength.quantile(q).powi(2);
        limit
            * match self {
                Self::Blur => 0.18 + 2.7 * u,
                Self::Smudge => 0.10 + 0.58 * u,
                Self::Flare => 0.012 + 0.15 * u,
                Self::Noise => 0.007 + 0.041 * u,
            }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_effect_frequencies_and_strength_draws_replay() {
        let base = SensorArtifactSettings {
            probability: 1.,
            depth_of_field: super::super::DepthOfFieldSettings {
                probability: 0.,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut custom = base;
        custom.sampling.smudge.probability = 0.37;
        custom.sampling.noise.probability = 0.6;
        let mut counts = [0; 4];
        for seed in 0..8192 {
            let p = custom.profile(seed, 3).unwrap();
            let mut original = base.profile(seed, 3).unwrap();
            let m = p.smudge_mix > 0.;
            let n = p.shot_std > 0.;
            counts[2 * usize::from(m) + usize::from(n)] += 1;
            if !m {
                original.smudge_mix = 0.;
            }
            if !n {
                original.read_std = 0.;
                original.shot_std = 0.;
            }
            assert_eq!(p, original);
        }
        for (count, expected) in
            counts
                .into_iter()
                .zip([0.63 * 0.4, 0.63 * 0.6, 0.37 * 0.4, 0.37 * 0.6])
        {
            assert!((count as f32 / 8192. - expected).abs() < 0.02);
        }
        let mut only = base;
        only.blur = 0.;
        only.smudge = 0.;
        only.noise = 0.;
        only.sampling.flare.probability = 0.;
        assert!(only.profile(5, 0).is_none());
    }

    #[test]
    fn fixed_and_biased_curves_reach_physical_profile_fields() {
        let mut s = SensorArtifactSettings {
            probability: 1.,
            ..Default::default()
        };
        s.depth_of_field.probability = 1.;
        s.depth_of_field.combine_with_uniform_blur = true;
        let curve = SamplingCurve {
            bias: 0.65,
            spread: 0.,
        };
        let fixed = EffectSampling {
            strength: curve,
            ..Default::default()
        };
        s.sampling = SensorSampling {
            blur: fixed,
            smudge: fixed,
            flare: fixed,
            noise: fixed,
        };
        s.depth_of_field.focus_curve = curve;
        s.depth_of_field.aperture_curve = curve;
        for seed in 0..48 {
            let p = s.profile(seed, 0).unwrap();
            let lens = p.depth_of_field.unwrap();
            assert_eq!(
                lens.focus_distance_m,
                s.depth_of_field.focus_quantile(0.5, false, false)
            );
            assert_eq!(lens.f_number, s.depth_of_field.aperture_quantile(0.5));
            for (e, actual) in SensorEffect::ALL.into_iter().zip([
                p.blur_axes_px512[0],
                p.smudge_mix,
                p.flare_gain,
                p.shot_std,
            ]) {
                assert_eq!(actual, e.strength_quantile(&s, 0.5));
            }
        }
        for e in SensorEffect::ALL {
            assert!(
                e.strength_quantile(&s, 0.)
                    > e.strength_quantile(&SensorArtifactSettings::default(), 0.5)
            );
        }
        s.sampling.flare.probability = 1.1;
        assert!(s.validate().is_err());
        s.sampling.flare.probability = 0.5;
        s.sampling.blur.strength.bias = f32::NAN;
        assert!(s.validate().is_err());
        s.sampling.blur.strength.bias = 0.;
        s.depth_of_field.aperture_curve.spread = -0.1;
        assert!(s.validate().is_err());
    }
}
