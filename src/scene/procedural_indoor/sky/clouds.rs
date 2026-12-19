//! Distant weather layers, evaluated once while baking the room sky.
//! The folded direction map is also the input to reflections and GI.
use super::{stream, OpenSimplex, SkyDistribution};
use bevy::prelude::*;
use noise::NoiseFn;
use rand::Rng;
use std::f32::consts::TAU;

mod cumulus;
mod high;
use cumulus::Cumulus;
use high::HighCirrus;

pub(crate) const FIRST_VERSION: u32 = 328;
pub(crate) const LAYERED_VERSION: u32 = 417;

pub(crate) struct Weather {
    pub(crate) lower: CloudLayer,
    pub(crate) upper: Option<HighCirrus>,
    pub(crate) size: usize,
}

impl Weather {
    pub(crate) fn for_scene(sky: SkyDistribution, scene: &super::IndoorManifest) -> Self {
        let mut weather = Self::sample(sky, scene.generator_version);
        if scene.generator_version >= super::FILTERED_VERSION
            && scene
                .envelope
                .as_ref()
                .is_some_and(|e| e.courtyard.is_some())
        {
            // Keep the solar fit and physical cloud field identical. Only
            // change the density of the quadrature used for the final bake.
            weather.size = match weather.lower.form {
                CloudForm::Clear if weather.upper.is_none() => super::BASE_SIZE,
                CloudForm::Stratus if weather.upper.is_none() => super::DETAILED_SIZE,
                _ => super::OPEN_SKY_SIZE,
            };
        }
        weather
    }

    pub(crate) fn sample(sky: SkyDistribution, version: u32) -> Self {
        let mut lower = CloudLayer::sample(sky);
        let mut upper = None;
        let mut size = super::BASE_SIZE;
        if version >= LAYERED_VERSION {
            upper = HighCirrus::sample(sky, &lower);
            if lower.form == CloudForm::Cumulus {
                lower.cumulus = Some(Cumulus::sample(sky, lower.cover));
            }
            if upper.is_some() || matches!(lower.form, CloudForm::Cirrus | CloudForm::Cumulus) {
                size = super::DETAILED_SIZE;
                lower.horizon_filter =
                    CloudLayer::horizon_bandwidth(lower.projection_scale, lower.curvature, size);
            }
        }
        Self { lower, upper, size }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CloudForm {
    Clear,
    Cirrus,
    Cumulus,
    Stratus,
}

#[derive(Debug)]
pub(crate) struct CloudLayer {
    pub(crate) form: CloudForm,
    /// Fractional cover prior. Realized cover depends on the sampled noise field.
    pub(crate) cover: f32,
    pub(crate) stretch: f32,
    wind: Vec2,
    projection_scale: f32,
    softness: f32,
    curvature: f32,
    horizon_filter: f32,
    cumulus: Option<Cumulus>,
    offset: Vec2,
}

impl CloudLayer {
    pub(crate) fn sample(sky: SkyDistribution) -> Self {
        let mut rng = stream(sky.cloud_seed.into(), u64::from_le_bytes(*b"SkyLayer"));
        let t = sky.beam_transmission;
        let clear = 0.70 * ((t - 0.4) / 0.6).clamp(0., 1.).powi(2);
        let cirrus = 0.39 * t * t;
        let cumulus = 0.18 + 0.12 * t + 1.25 * t * (1. - t);
        let stratus = 0.98 * (1. - t).powi(2);
        let draw = rng.random::<f32>() * (clear + cirrus + cumulus + stratus);
        let (form, cover, stretch, softness) = if draw < clear {
            (CloudForm::Clear, 0., 1., 1.)
        } else if draw < clear + cirrus {
            (
                CloudForm::Cirrus,
                0.12 + 0.40 * (1. - t) + rng.random_range(0.0..0.23),
                rng.random_range(2.8..6.5),
                rng.random_range(0.13..0.25),
            )
        } else if draw < clear + cirrus + cumulus {
            (
                CloudForm::Cumulus,
                (0.14 + 0.69 * (1. - t) + rng.random_range(-0.08..0.20)).clamp(0.08, 0.96),
                rng.random_range(1.0..1.9),
                rng.random_range(0.065..0.16),
            )
        } else {
            (
                CloudForm::Stratus,
                (0.45 + 0.46 * (1. - t) + rng.random_range(-0.10..0.11)).clamp(0.40, 0.99),
                rng.random_range(1.2..3.8),
                rng.random_range(0.16..0.29),
            )
        };
        let wind = Vec2::from_angle(rng.random_range(0.0..TAU));
        let frequency = sky.cloud_frequency * rng.random_range(0.64..1.06);
        let curvature: f32 = rng.random_range(0.15..0.48);
        let projection_scale = frequency * (1. + (1. + curvature).sqrt());
        // At the horizon |d(projected distance)/d(elevation)| = scale / curvature.
        // Broaden the density transition where a sky texel spans fine cloud edges.
        let horizon_filter = Self::horizon_bandwidth(projection_scale, curvature, super::BASE_SIZE);
        Self {
            form,
            cover,
            stretch,
            wind,
            projection_scale,
            softness,
            curvature,
            horizon_filter,
            cumulus: None,
            offset: Vec2::new(rng.random_range(-64.0..64.), rng.random_range(-64.0..64.)),
        }
    }

    fn horizon_bandwidth(projection_scale: f32, curvature: f32, size: usize) -> f32 {
        (projection_scale / ((size - 1) as f32 * curvature)).clamp(0.06, 0.6)
    }

    fn wind_frame(&self, v: Vec2) -> Vec2 {
        Vec2::new(v.dot(self.wind) / self.stretch, self.wind.perp_dot(v))
    }

    fn project(&self, d: Vec3) -> Vec2 {
        // Ray intersection with a concentric spherical layer, normalized by its
        // zenith distance. Unlike a flat plane this stays finite at zero elevation.
        let h = d.y.max(0.);
        self.wind_frame(d.xz()) * (self.projection_scale / (h + (h * h + self.curvature).sqrt()))
    }

    fn density(&self, p: Vec2, height: f32, noise: &OpenSimplex) -> (f32, f32) {
        let sample = |v: Vec2| noise.get(v.as_dvec2().to_array()) as f32;
        let mut p = p + self.offset;
        if self.form == CloudForm::Cirrus {
            p.y += 0.85 * sample(p * 0.46 + Vec2::new(2.8, 5.3));
        }
        let bulk = sample(p);
        // Offset and turn the finer field so cell edges do not repeat along the wind.
        let detail = sample(
            Vec2::new(1.88 * p.x - 1.09 * p.y, 1.09 * p.x + 1.88 * p.y) + Vec2::new(9.47, -4.21),
        );
        let mut density = 0.74 * bulk + 0.26 * detail;
        if let Some(cumulus) = &self.cumulus {
            density += cumulus.lobes(p, noise, density - self.edge(), height);
        }
        (density, bulk)
    }

    fn edge(&self) -> f32 {
        (0.5 - self.cover) * 0.98
    }

    fn opacity(&self, density: f32, height: f32) -> f32 {
        let edge = self.edge();
        // Distant edges occupy fewer texels near the horizon.
        let width = self.softness + self.horizon_filter * (1. - height).powi(3);
        let x = ((density - edge) / (2. * width) + 0.5).clamp(0., 1.);
        let alpha = x * x * (3. - 2. * x);
        if self.form == CloudForm::Cirrus {
            alpha * (0.38 + 0.36 * self.cover)
        } else {
            alpha
        }
    }
}

pub(super) struct Daylight {
    pub(super) size: usize,
    layer: CloudLayer,
    upper: Option<HighCirrus>,
    veil: f32,
    horizon_gain: f32,
    zenith: Vec3,
    sun_color: Vec3,
    transmission: f32,
    sun: Vec3,
    toward_sun: Vec2,
    warmth: f32,
}

impl Daylight {
    pub(super) fn new(
        sky: SkyDistribution,
        weather: Weather,
        sun: Vec3,
        noise: &OpenSimplex,
    ) -> Self {
        let Weather {
            lower: mut layer,
            mut upper,
            size,
        } = weather;
        let target = 1. - sky.beam_transmission;
        let high_opacity = upper
            .as_mut()
            .map_or(0., |high| high.fit_sun(sun, noise, target));
        if layer.form != CloudForm::Clear {
            // Select a phase of the same weather field consistent with the direct
            // solar beam. No camera-conditioned sampling or painted hole at the sun.
            let solar = layer.project(sun);
            let origin = layer.offset;
            let mut best = origin;
            let mut error = f32::INFINITY;
            for shift in [
                Vec2::ZERO,
                Vec2::new(7.3, -4.8),
                Vec2::new(-9.4, 8.1),
                Vec2::new(3.7, 13.2),
                Vec2::new(-17.1, -2.1),
            ] {
                layer.offset = origin + shift;
                let optical = layer.opacity(layer.density(solar, sun.y, noise).0, sun.y);
                let obscuration = optical + (1. - optical) * high_opacity;
                let delta = (obscuration - target).abs();
                if delta < error {
                    best = layer.offset;
                    error = delta;
                    if error < 0.035 {
                        break;
                    }
                }
            }
            layer.offset = best;
        }
        let warmth = ((0.56 - sun.y) / 0.51).clamp(0., 1.).powi(2);
        let veil = sky.haze * sky.haze;
        Self {
            toward_sun: layer.wind_frame(sun.xz()) * 0.26,
            warmth,
            zenith: Vec3::new(0.18, 0.39, 0.95) + Vec3::new(0.28, 0.25, 0.13) * veil,
            sun_color: Vec3::new(1.08, 0.99, 0.83) + Vec3::new(0.69, 0.02, -0.41) * warmth,
            horizon_gain: 0.56 + 0.86 * sky.haze,
            layer,
            upper,
            size,
            sun,
            veil,
            transmission: sky.beam_transmission,
        }
    }

    pub(super) fn relative(&self, d: Vec3, noise: &OpenSimplex) -> Vec3 {
        let h = d.y;
        let alignment = d.dot(self.sun).max(0.);
        let horizon = (1. - h).powi(3);
        let warm = self.warmth * (0.22 + 0.78 * alignment);
        let horizon_color = Vec3::new(1.03, 0.94, 0.76) + Vec3::new(0.83, 0.13, -0.35) * warm;
        let lobe = alignment.powi(8);
        let glow = lobe * (self.veil + (1. - self.veil) * lobe);
        let clear = self.zenith
            + horizon_color * (horizon * self.horizon_gain)
            + self.sun_color * (glow * (1.1 + 1.45 * self.veil));
        // A foreground cloud attenuates both the blue sky and the high ice.
        // Completely opaque rays do not need the upper noise field.
        let behind = |foreground_opacity| {
            if foreground_opacity == 1. {
                return clear;
            }
            self.upper.as_ref().map_or(clear, |ice| {
                let color =
                    self.sun_color * (1.25 + 1.18 * alignment.powi(3)) + Vec3::splat(0.24 * h);
                clear.lerp(color, ice.opacity(d, noise))
            })
        };
        if self.layer.form == CloudForm::Clear {
            return behind(0.);
        }
        let p = self.layer.project(d);
        let (density, bulk) = self.layer.density(p, h, noise);
        let alpha = self.layer.opacity(density, h);
        let background = behind(alpha);
        if alpha == 0. {
            return background;
        }
        let overcast = Vec3::new(0.95, 0.98, 1.04) * ((1. + 2. * h) * 0.64);
        match self.layer.form {
            CloudForm::Clear => background,
            CloudForm::Cirrus => {
                let ice =
                    self.sun_color * (1.32 + 1.20 * alignment.powi(3)) + Vec3::splat(0.20 * h);
                background.lerp(ice, alpha)
            }
            CloudForm::Cumulus => {
                // The cloud's sunward shoulder is brighter than its interior.
                let upstream = noise.get(
                    (p + self.layer.offset + self.toward_sun)
                        .as_dvec2()
                        .to_array(),
                ) as f32;
                let shoulder = (0.42 + (bulk - upstream) * 2.5 - density * 0.42).clamp(0., 1.);
                let cloud = match &self.layer.cumulus {
                    Some(cumulus) => cumulus.radiance(
                        density - self.layer.edge(),
                        upstream - self.layer.edge(),
                        shoulder,
                        overcast,
                        self.sun_color * (0.24 + 0.76 * self.transmission),
                        alignment,
                    ),
                    None => {
                        overcast * (0.83 + 0.22 * density)
                            + self.sun_color * (self.transmission * (0.44 + 1.90 * shoulder))
                    }
                };
                background.lerp(cloud, alpha)
            }
            CloudForm::Stratus => {
                let deck = overcast * (0.97 + 0.45 * density)
                    + self.sun_color * (alignment.powi(4) * (0.13 + 0.57 * self.transmission));
                background.lerp(deck, alpha)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_ice_varies_over_clear_and_broken_skies_and_disappears_behind_opaque_cloud() {
        use crate::scene::procedural_indoor::domain::SceneDomain;
        let sun = Vec3::new(0.71, 0.40, 0.57).normalize();
        let mut combinations = [[0_usize; 2]; 4];
        let mut opaque = 0;
        let mut visible = 0;
        for seed in 0..512 {
            let sky = SceneDomain::sample(seed)
                .photometry
                .sky_distribution
                .unwrap();
            let weather = Weather::sample(sky, LAYERED_VERSION);
            let has_ice = weather.upper.is_some();
            combinations[weather.lower.form as usize][usize::from(has_ice)] += 1;
            assert!(
                !(matches!(weather.lower.form, CloudForm::Stratus)
                    && weather.lower.cover >= 0.68
                    && has_ice)
            );
            if !has_ice || weather.lower.form != CloudForm::Cumulus {
                continue;
            }
            let noise = OpenSimplex::new(sky.cloud_seed);
            let mut field = Daylight::new(sky, weather, sun, &noise);
            for i in 0..24 {
                let y = (i as f32 + 0.5) / 24.;
                let az = Vec2::from_angle(i as f32 * 2.3999631) * (1. - y * y).sqrt();
                let ray = Vec3::new(az.x, y, az.y);
                let alpha = field.layer.opacity(
                    field.layer.density(field.layer.project(ray), y, &noise).0,
                    y,
                );
                let both = field.relative(ray, &noise);
                let high = field.upper.take();
                let lower = field.relative(ray, &noise);
                field.upper = high;
                let change = (both - lower).abs().max_element();
                if alpha == 1. {
                    assert_eq!(both, lower);
                    opaque += 1;
                } else if alpha < 0.1 && change > 0.05 {
                    visible += 1;
                }
            }
        }
        assert!(
            combinations[..3].iter().all(|row| row[0] > 10),
            "{combinations:?}"
        );
        assert!(
            combinations[CloudForm::Clear as usize][1] > 10
                && combinations[CloudForm::Cumulus as usize][1] > 25
        );
        assert!(
            opaque > 100 && visible > 100,
            "opaque {opaque}, visible {visible}"
        );
        eprintln!("512 natural weather seeds, counts [single, layered] for clear/cirrus/cumulus/stratus: {combinations:?}");
    }

    #[test]
    fn fine_cloud_edges_are_filtered_as_the_layer_recedes_toward_the_horizon() {
        let mut compared = 0;
        for seed in 0..32 {
            let sky = SkyDistribution::sample(seed, 0.36);
            let layer = |cloud_frequency| {
                CloudLayer::sample(SkyDistribution {
                    cloud_frequency,
                    ..sky
                })
            };
            let coarse = layer(1.5);
            let fine = layer(5.2);
            if coarse.form == CloudForm::Clear {
                continue;
            }
            let density = (0.5 - coarse.cover) * 0.98 + 0.05;
            assert_eq!(coarse.form, fine.form);
            assert!(fine.opacity(density, 0.) < coarse.opacity(density, 0.));
            assert_eq!(fine.opacity(density, 1.), coarse.opacity(density, 1.));
            compared += 1;
        }
        assert!(compared > 0);
    }

    #[test]
    fn the_solar_direction_and_wind_change_the_realized_cloud_field() {
        let sun = Vec3::new(0.78, 0.34, -0.40).normalize();
        let mut opacity = [0.; 2];
        let mut along = 0.;
        let mut across = 0.;
        let mut wisps = 0;
        for seed in 0..128 {
            for (i, transmission) in [0.05, 0.95].into_iter().enumerate() {
                let distribution = SkyDistribution::sample(seed, transmission);
                let noise = OpenSimplex::new(distribution.cloud_seed);
                let sky = Daylight::new(
                    distribution,
                    Weather::sample(distribution, LAYERED_VERSION),
                    sun,
                    &noise,
                );
                let layer = &sky.layer;
                let low = if layer.form == CloudForm::Clear {
                    0.
                } else {
                    layer.opacity(layer.density(layer.project(sun), sun.y, &noise).0, sun.y)
                };
                let high = sky
                    .upper
                    .as_ref()
                    .map_or(0., |ice| ice.opacity(sun, &noise));
                opacity[i] += low + (1. - low) * high;
                if layer.form == CloudForm::Cirrus {
                    wisps += 1;
                    // Equal world-space angular separations on either side of the zenith.
                    // A streak must extend along the wind in the realized density field.
                    for j in 0..24 {
                        let center = Vec2::from_angle(j as f32 * 2.3999631) * 0.55;
                        let density = |xz: Vec2| {
                            let ray = Vec3::new(xz.x, 1., xz.y).normalize();
                            layer.density(layer.project(ray), ray.y, &noise).0
                        };
                        let start = density(center);
                        along += (density(center + layer.wind * 0.08) - start).abs();
                        across += (density(center + layer.wind.perp() * 0.08) - start).abs();
                    }
                }
            }
        }
        assert!(
            opacity[0] / 128. > 0.78 && opacity[1] / 128. < 0.15,
            "{opacity:?}"
        );
        assert!(
            wisps > 12 && across > along * 1.7,
            "{wisps} {across} {along}"
        );
    }
}
