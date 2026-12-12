//! Room-wide photographic highlight response for automatic SDR output. Estimate
//! the headroom needed to image sunlit ground at the installed indoor exposure.
use super::*;
use bevy::{camera::Exposure, render::view::ColorGrading};

impl IndoorManifest {
    pub(crate) fn daylight_highlight_gamma(
        &self,
        quality: crate::scene::procedural_indoor::IndoorQuality,
    ) -> f32 {
        if self.generator_version
            < crate::scene::procedural_indoor::materials::exterior::ground::VERSION
        {
            return 1.;
        }
        let Some(p) = self.domain().map(|d| &d.photometry) else {
            return 1.;
        };
        if p.meter
            .is_none_or(|m| m.direct_daylight_lux + m.diffuse_daylight_lux <= 0.)
        {
            return 1.;
        }
        // Portable omits the raster sun. E/π converts horizontal illuminance
        // to the luminance of a Lambertian surface with unit diffuse albedo.
        let sun = if quality.shadows() {
            p.sun_lux * self.sun_elevation.sin().max(0.)
        } else {
            0.
        };
        let gray = (sun + p.diffuse_sky_lux())
            * (0.18 / std::f32::consts::PI)
            * Exposure {
                ev100: self.ev100(),
            }
            .exposure();
        1. + (0.42 * gray.max(1.).log2()).min(1.65)
    }
}

/// Begin the high branch at exposed white. Only two sections
/// are needed. Put the unused shadow transition below black so it cannot mix
/// highlight parameters into the shadow-to-midtone crossover.
pub(crate) fn auto_daylight_grading(gamma: f32) -> ColorGrading {
    let mut grade = ColorGrading::default();
    if gamma > 1. {
        // Bevy blends over ±0.1 around the upper threshold. All neutral
        // values at or below one therefore pass through at unit gain.
        grade.global.midtones_range = -1.0..1.1;
        grade.highlights.gamma = gamma;
    }
    grade
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{layout::IndoorLayout, IndoorQuality};

    #[test]
    fn daylight_shoulder_preserves_gray_order_and_shadows_across_the_meter_range() {
        for j in 0..=33 {
            let gamma = 1. + j as f32 * 0.05;
            let grade = auto_daylight_grading(gamma);
            if j == 0 {
                assert_eq!(grade, ColorGrading::default());
                continue;
            }
            assert!(grade.global.midtones_range.start < -0.1);
            let knee = grade.global.midtones_range.end;
            let mut prev = -1.;
            for i in 0..3000 {
                let x = i as f32 * 0.001;
                // Bevy blends the ASC CDL fields over 0.1 either side of the boundary.
                let w = ((x - knee) / 0.2 + 0.5).clamp(0., 1.);
                let value =
                    (x * 1_f32.lerp(grade.highlights.gain, w)).powf(1. / 1_f32.lerp(gamma, w));
                assert!(
                    value > prev && value <= x + f32::EPSILON,
                    "gamma {gamma} input {x}, output {value}, previous {prev}"
                );
                if x < knee - 0.1 {
                    assert_eq!(value, x);
                }
                prev = value;
            }
        }
    }

    #[test]
    fn metering_uses_the_room_light_and_existing_exposure_independently_of_rig() {
        for seed in [491, 618, 803] {
            let mut room =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Lounge, 0.65, 0, 0.)
                    .unwrap();
            let gamma = room.daylight_highlight_gamma(IndoorQuality::Auto);
            assert!((1. ..=2.65).contains(&gamma));
            assert!(room.daylight_highlight_gamma(IndoorQuality::Portable) <= gamma);
            if seed == 618 {
                assert_eq!(gamma, 1.);
            } else {
                assert!(gamma > 2.);
            }
            let version = room.generator_version;
            room.generator_version = 414;
            assert_eq!(room.daylight_highlight_gamma(IndoorQuality::Auto), 1.);
            room.generator_version = version;
            let m = room
                .program
                .as_mut()
                .unwrap()
                .domain
                .as_mut()
                .unwrap()
                .photometry
                .meter
                .as_mut()
                .unwrap();
            m.diffuse_daylight_lux = 0.;
            m.direct_daylight_lux = 0.;
            assert_eq!(room.daylight_highlight_gamma(IndoorQuality::Auto), 1.);
        }
    }
}
