//! A single mipmapped color chart per actor, shared by both eyes and every
//! timestep. Pigment is below the wet interface; highlights come from scene lights.
use super::super::{mip_image, ImageAddressMode, ImageSampler, MapType};
use crate::scene::procedural_indoor::{
    humans::{
        appearance::{PortraitDetail, PortraitFit},
        eyes::{smoothstep, CHART_EXTENT},
    },
    layout::{stream, IndoorManifest},
    preparation::AssetStore,
};
use bevy::prelude::*;
use rand::Rng;
use std::collections::BTreeMap;

const SIZE: u32 = 64;

struct PigmentChart {
    iris: Vec3,
    sclera: Vec3,
    periphery: Vec3,
    pupil: f32,
    limbus: f32,
    fibres: [f32; 64],
    detail: Option<PortraitDetail>,
}

impl PigmentChart {
    fn new(seed: u64, iris: [f32; 3], pupil: f32, fit: Option<PortraitFit>) -> Self {
        let mut rng = stream(seed, u64::from_le_bytes(*b"IrisDye1"));
        let value = rng.random_range(0.67..0.81);
        let warmth = rng.random_range(0.012..0.050);
        let sclera = Vec3::new(value, value - warmth, value - warmth * 1.30);
        let periphery = if fit.is_some() {
            let mut r = stream(seed, u64::from_le_bytes(*b"Sclera01"));
            let falloff = r.random_range(0.07..0.19);
            let warmth = r.random_range(0.015..0.078);
            sclera * (1. - falloff) - Vec3::new(0., warmth, warmth * 1.12)
        } else {
            sclera
        };
        Self {
            iris: Vec3::from_array(iris),
            sclera,
            periphery,
            pupil,
            limbus: rng.random_range(0.075..0.175),
            fibres: std::array::from_fn(|_| rng.random_range(-1.0..1.0)),
            detail: fit.and_then(|p| p.detail),
        }
    }

    fn angular_noise(&self, turn: f32, stations: usize) -> f32 {
        let at = turn.rem_euclid(1.) * stations as f32;
        let index = at.floor() as usize % stations;
        let t = at.fract();
        self.fibres[index]
            + t * t * (3. - 2. * t) * (self.fibres[(index + 1) % stations] - self.fibres[index])
    }

    fn color(&self, point: Vec2) -> Vec3 {
        let pupil_color = Vec3::new(0.040, 0.034, 0.030);
        let r = point.length();
        if let Some(detail) = self.detail {
            return self.fitted_color(detail, point, r, pupil_color);
        }
        if r >= 1.035 {
            if self.periphery == self.sclera {
                return self.sclera;
            }
            // A thin warmer band towards the conjunctiva. The falloff ends
            // inside the chart so the outer border still clamps uniformly.
            return self.sclera.lerp(self.periphery, smoothstep(1.035, 1.56, r));
        }
        if r < self.pupil - 0.025 {
            return pupil_color;
        }
        let turn = point.y.atan2(point.x) / std::f32::consts::TAU;
        let broad = self.angular_noise(turn, 13);
        let fibre = self.angular_noise(turn + 0.017 * (1. - r) * broad, 64);
        let collarette = self.pupil + (1. - self.pupil) * (0.34 + broad * 0.09);
        let inner = 1. - smoothstep(collarette - 0.07, collarette + 0.06, r);
        let stroma = self.iris
            * (1.0 + 0.21 * fibre)
            * Vec3::new(1. + 0.15 * inner, 1. - 0.02 * inner, 1. - 0.15 * inner);
        let rim = smoothstep(1. - self.limbus, 0.986, r);
        let iris = stroma * (1. - 0.46 * rim);
        pupil_color
            .lerp(iris, smoothstep(self.pupil - 0.025, self.pupil + 0.025, r))
            .lerp(self.sclera, smoothstep(0.986, 1.035, r))
    }

    fn fitted_color(&self, detail: PortraitDetail, point: Vec2, r: f32, pupil: Vec3) -> Vec3 {
        // Leave a constant gutter on all four sides. Glances can take the
        // chart past the edge of the globe, including on the posterior cap.
        let edge = self.periphery
            * Vec3::new(
                0.95,
                0.94 - 0.045 * detail.sclera_flush,
                0.94 - 0.034 * detail.sclera_flush,
            );
        if r >= 1.56 {
            return edge;
        }
        if r < self.pupil - 0.030 {
            return pupil;
        }
        let turn = point.y.atan2(point.x) / std::f32::consts::TAU;
        let broad = self.angular_noise(turn, 13);
        // The white of the eye is translucent towards the limbus. Keep the
        // tissue softly coloured there, with a clean iris-facing edge. No
        // baked light or shadow moves with the pupil when gaze changes.
        let outside = smoothstep(1.08, 1.56, r);
        let warm = (0.018 + 0.054 * detail.sclera_flush) * (0.72 + 0.28 * broad);
        let white =
            (self.sclera * Vec3::new(0.955, 0.955 - warm, 0.955 - 0.6 * warm)).lerp(edge, outside);
        let limbus = 1. + 0.012 * broad;
        if r > limbus + 0.134 {
            return white;
        }
        let twist = turn + 0.023 * (1. - r) * broad;
        let ray = self.angular_noise(twist, 64);
        let collarette = self.pupil + (1. - self.pupil) * (0.34 + broad * 0.083 + 0.064 * ray);
        let inner = 1. - smoothstep(collarette - 0.06, collarette + 0.08, r);
        let fold = 1. - smoothstep(0., 0.094, (r - collarette).abs());
        let contrast = 0.12 + 0.16 * detail.iris_contrast;
        let stroma = self.iris
            * (1. + contrast * (ray + 0.44 * broad + 0.36 * fold))
            * Vec3::new(1. + 0.14 * inner, 1. - 0.04 * inner, 1. - 0.21 * inner);
        // Compress bright fibres smoothly before they can read as part of
        // the sclera. Keep the dark ring *inside* the translucent transition.
        let ceiling = edge.min_element();
        let excess = (stroma.max_element() / ceiling - 0.7).max(0.);
        let brightness = (0.7 + 0.3 * excess / (0.3 + excess)) / (0.7 + excess);
        let rim = smoothstep(limbus - self.limbus, limbus - 0.026, r);
        let iris = stroma * (brightness * (1. - 0.52 * rim));
        pupil
            .lerp(iris, smoothstep(self.pupil - 0.030, self.pupil + 0.034, r))
            .lerp(white, smoothstep(limbus - 0.002, limbus + 0.134, r))
    }

    fn image(&self) -> Image {
        let mut bytes = Vec::with_capacity((SIZE * SIZE * 4) as usize);
        for y in 0..SIZE {
            for x in 0..SIZE {
                let uv = (Vec2::new(x as f32, y as f32) + 0.5) / SIZE as f32;
                let color = self.color((uv - 0.5) * (2. * CHART_EXTENT));
                bytes.extend(
                    color
                        .to_array()
                        .map(|c| (255. * c.clamp(0., 1.)).round() as u8),
                );
                bytes.push(255);
            }
        }
        let mut image = mip_image(bytes, SIZE, MapType::Color);
        if let ImageSampler::Descriptor(sampler) = &mut image.sampler {
            sampler.address_mode_u = ImageAddressMode::ClampToEdge;
            sampler.address_mode_v = ImageAddressMode::ClampToEdge;
        }
        image
    }
}

pub(in crate::scene::procedural_indoor::materials) fn install(
    scene: &IndoorManifest,
    images: &mut impl AssetStore<Image>,
) -> BTreeMap<usize, Handle<Image>> {
    let illuminance = scene
        .domain()
        .and_then(|d| d.photometry.meter)
        .map_or(scene.target_lux, |meter| meter.incident_lux());
    scene
        .humans
        .iter()
        .filter_map(|person| {
            let face = &person.appearance.as_ref()?.face;
            let pupil = face.optics?.adapted_pupil(illuminance);
            let chart = PigmentChart::new(person.seed, face.iris, pupil, face.portrait);
            Some((person.id, images.add(chart.image())))
        })
        .collect()
}

#[cfg(test)]
mod tests;
