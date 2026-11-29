//! A single distant cloud layer, evaluated only while baking the room's sky.
//! The folded direction map is also the input to reflections and GI.
use super::{stream, OpenSimplex, SkyDistribution};
use bevy::prelude::*;
use noise::NoiseFn;
use rand::Rng;
use std::f32::consts::TAU;

pub(crate) const FIRST_VERSION: u32 = 328;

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
        let horizon_filter =
            (projection_scale / ((super::SIZE - 1) as f32 * curvature)).clamp(0.06, 0.6);
        Self {
            form,
            cover,
            stretch,
            wind,
            projection_scale,
            softness,
            curvature,
            horizon_filter,
            offset: Vec2::new(rng.random_range(-64.0..64.), rng.random_range(-64.0..64.)),
        }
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

    fn density(&self, p: Vec2, noise: &OpenSimplex) -> (f32, f32) {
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
        (0.74 * bulk + 0.26 * detail, bulk)
    }

    fn opacity(&self, density: f32, height: f32) -> f32 {
        let edge = (0.5 - self.cover) * 0.98;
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
    layer: CloudLayer,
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
    pub(super) fn new(sky: SkyDistribution, sun: Vec3, noise: &OpenSimplex) -> Self {
        let mut layer = CloudLayer::sample(sky);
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
                let optical = layer.opacity(layer.density(solar, noise).0, sun.y);
                let delta = (optical - (1. - sky.beam_transmission)).abs();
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
        if self.layer.form == CloudForm::Clear {
            return clear;
        }
        let p = self.layer.project(d);
        let (density, bulk) = self.layer.density(p, noise);
        let alpha = self.layer.opacity(density, h);
        if alpha == 0. {
            return clear;
        }
        let overcast = Vec3::new(0.95, 0.98, 1.04) * ((1. + 2. * h) * 0.64);
        match self.layer.form {
            CloudForm::Clear => clear,
            CloudForm::Cirrus => {
                let ice =
                    self.sun_color * (1.32 + 1.20 * alignment.powi(3)) + Vec3::splat(0.20 * h);
                clear.lerp(ice, alpha)
            }
            CloudForm::Cumulus => {
                // The cloud's sunward shoulder is brighter than its interior.
                let upstream = noise.get(
                    (p + self.layer.offset + self.toward_sun)
                        .as_dvec2()
                        .to_array(),
                ) as f32;
                let shoulder = (0.42 + (bulk - upstream) * 2.5 - density * 0.42).clamp(0., 1.);
                let cloud = overcast * (0.83 + 0.22 * density)
                    + self.sun_color * (self.transmission * (0.44 + 1.90 * shoulder));
                clear.lerp(cloud, alpha)
            }
            CloudForm::Stratus => {
                let deck = overcast * (0.97 + 0.45 * density)
                    + self.sun_color * (alignment.powi(4) * (0.13 + 0.57 * self.transmission));
                clear.lerp(deck, alpha)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
                let sky = Daylight::new(distribution, sun, &noise);
                let layer = &sky.layer;
                if layer.form == CloudForm::Clear {
                    continue;
                }
                opacity[i] += layer.opacity(layer.density(layer.project(sun), &noise).0, sun.y);
                if layer.form == CloudForm::Cirrus {
                    wisps += 1;
                    // Equal world-space angular separations on either side of the zenith.
                    // A streak must extend along the wind in the realized density field.
                    for j in 0..24 {
                        let center = Vec2::from_angle(j as f32 * 2.3999631) * 0.55;
                        let density = |xz: Vec2| {
                            let ray = Vec3::new(xz.x, 1., xz.y).normalize();
                            layer.density(layer.project(ray), &noise).0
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
