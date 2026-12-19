//! Room-local, distant skylight shared by photography, reflections and transport.
//! A square unfolded upper hemisphere avoids an azimuth seam and pole singularity.
use super::{
    architecture,
    layout::{stream, IndoorManifest},
};
use bevy::{
    asset::RenderAssetUsages,
    image::ImageSampler,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};
use noise::{NoiseFn, OpenSimplex};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, OnceLock};
pub(super) mod clouds;
#[cfg(test)]
mod tests;

const BASE_SIZE: usize = 64;
pub(super) const DETAILED_SIZE: usize = 128;
// A courtyard can expose a contiguous sky spanning the whole sensor.
// Preserve fine cloud edges there, without charging window-only rooms.
const OPEN_SKY_SIZE: usize = 192;
const FILTERED_VERSION: u32 = 498;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SkyDistribution {
    /// Direct beam survival, shared with the solar and diffuse illuminance sampler.
    pub beam_transmission: f32,
    /// Relative atmospheric haze in the visible sky.
    pub haze: f32,
    /// Spatial frequency of the seeded cloud field.
    pub cloud_frequency: f32,
    /// Seeds cloud form, wind, coverage and phase independently of the camera rig.
    pub cloud_seed: u32,
}

impl SkyDistribution {
    pub(super) fn sample(seed: u64, beam_transmission: f32) -> Self {
        let mut rng = stream(seed, u64::from_le_bytes(*b"SkyField"));
        Self {
            beam_transmission,
            haze: rng.random_range(0.08..0.95),
            cloud_frequency: rng.random_range(1.5..5.2),
            cloud_seed: rng.random(),
        }
    }

    pub(super) fn valid(self) -> bool {
        (0.0..=1.).contains(&self.beam_transmission)
            && (0.0..=1.).contains(&self.haze)
            && (0.5..=10.).contains(&self.cloud_frequency)
    }

    // Archived directional skies retain their original distribution and texels.
    fn legacy_relative(self, direction: Vec3, sun: Vec3, weather: &OpenSimplex) -> Vec3 {
        let h = direction.y;
        let horizon = (1. - h).powi(3);
        // Scattered light around the solar direction. The direct disk remains
        // the directional light's responsibility.
        let aureole = direction.dot(sun).max(0.).powi(12);
        let clear = Vec3::new(0.27, 0.54, 1.09)
            + Vec3::new(1.13, 0.89, 0.52) * (horizon * (0.56 + self.haze))
            + Vec3::new(2.70, 2.11, 1.26) * (aureole * (0.65 + self.haze));
        let coord = direction.as_dvec3() * self.cloud_frequency as f64;
        let density = (0.5
            + 0.75 * weather.get(coord.to_array()) as f32
            + 0.25 * weather.get((coord * 2.43 + bevy::math::DVec3::splat(5.7)).to_array()) as f32)
            .clamp(0., 1.);
        let cover = 1. - self.beam_transmission;
        let broken =
            (0.10 + 2.65 * cover * (1. - cover)) * (density * density * (3. - 2. * density));
        // The standard overcast luminance varies as 1 + 2 sin(altitude).
        // Broken cloud has a cooler shaded base and broad sunlit shoulders.
        let cloud = Vec3::new(1.0, 1.015, 1.04) * ((1. + 2. * h) * (0.59 + 0.26 * density));
        clear.lerp(cloud, cover + (1. - cover) * broken)
    }
}

/// Node directions and the cosine-weighted solid-angle Jacobian on the folded square.
struct Quadrature {
    nodes: Vec<(Vec3, f32)>,
    weight: f32,
}

fn quadrature(size: usize) -> &'static Quadrature {
    static BASE: OnceLock<Quadrature> = OnceLock::new();
    static DETAILED: OnceLock<Quadrature> = OnceLock::new();
    static OPEN: OnceLock<Quadrature> = OnceLock::new();
    let cache = match size {
        BASE_SIZE => &BASE,
        DETAILED_SIZE => &DETAILED,
        OPEN_SKY_SIZE => &OPEN,
        _ => unreachable!("unsupported sky map size {size}"),
    };
    cache.get_or_init(|| {
        let nodes: Vec<_> = (0..size * size)
            .map(|i| {
                let uv =
                    Vec2::new((i % size) as f32, (i / size) as f32) * (2. / (size - 1) as f32) - 1.;
                let xz = Vec2::new(uv.x + uv.y, uv.x - uv.y) * 0.5;
                let p = Vec3::new(xz.x, (1. - xz.abs().element_sum()).max(0.), xz.y);
                let inv = p.length_recip();
                let d = p * inv;
                (d, d.y * inv.powi(3))
            })
            .collect();
        let weight = nodes.iter().map(|n| n.1).sum();
        Quadrature { nodes, weight }
    })
}

fn srgb_decode_table() -> &'static [f32; 256] {
    static LINEAR: OnceLock<[f32; 256]> = OnceLock::new();
    LINEAR.get_or_init(|| std::array::from_fn(|v| Color::srgb_u8(v as u8, 0, 0).to_linear().red))
}

/// Empty for archived isotropic skies. Realized texels contain decoded linear
/// radiance in the same units and row order as the RGB emissive texture.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct SkyField {
    pub(super) texels: Arc<[Vec3]>,
    /// Zero for isotropic illumination. Otherwise both axes have this many samples.
    pub(super) size: usize,
}

pub(super) struct SkyMap {
    pub field: SkyField,
    pub texture: Image,
    pub emission: Vec3,
}

pub(super) fn bake(scene: &IndoorManifest) -> Option<SkyMap> {
    let p = &scene.domain()?.photometry;
    let distribution = p.sky_distribution?;
    let sun = architecture::sun_direction(scene);
    let noise = OpenSimplex::new(distribution.cloud_seed);
    let daylight = (scene.generator_version >= clouds::FIRST_VERSION).then(|| {
        let weather = clouds::Weather::for_scene(distribution, scene);
        clouds::Daylight::new(distribution, weather, sun, &noise)
    });
    let size = daylight.as_ref().map_or(BASE_SIZE, |d| d.size);
    Some(bake_field(
        size,
        p.sky_radiance,
        scene.generator_version >= FILTERED_VERSION,
        |d| match &daylight {
            Some(daylight) => daylight.relative(d, &noise),
            None => distribution.legacy_relative(d, sun, &noise),
        },
    ))
}

/// Approximate each texel's average linear radiance. A narrow cloud rim
/// sampled only at the centre of a texel can leave a conspicuous square
/// on the sky. The separable [1,14,1] / 16 kernel attenuates those peaks
/// without another evaluation of the weather, or extra texture fetches.
fn filter_texels(values: &mut [Vec3], size: usize) {
    for stride in [1, size] {
        for i in 0..size {
            let start = if stride == 1 { i * size } else { i };
            let mut previous = values[start];
            for j in 0..size {
                let k = start + j * stride;
                let current = values[k];
                // The boundary is the horizon, not a wrapping texture.
                let next = if j + 1 < size {
                    values[k + stride]
                } else {
                    current
                };
                values[k] = current + ((previous - current) + (next - current)) * 0.0625;
                previous = current;
            }
        }
    }
}

fn bake_field(size: usize, mean: Vec3, filtered: bool, relative: impl Fn(Vec3) -> Vec3) -> SkyMap {
    let quadrature = quadrature(size);
    let nodes = &quadrature.nodes;
    let mut values: Vec<_> = nodes.iter().map(|&(d, _)| relative(d)).collect();
    if filtered {
        filter_texels(&mut values, size);
    }
    // Meter the field after filtering. GI, reflections and the visible
    // sky then all receive the same calibrated, quantized field.
    let mut integral = Vec3::ZERO;
    let mut peak = Vec3::ZERO;
    for (&v, &(_, weight)) in values.iter().zip(nodes) {
        integral += v * weight;
        peak = peak.max(v);
    }
    let emission = mean * (peak * quadrature.weight / integral);
    // The transport field must use the exact decoded bytes seen by the GPU.
    let decode = srgb_decode_table();
    let mut pixels = Vec::with_capacity(values.len() * 4);
    for v in &mut values {
        let rgb = *v / peak;
        let encoded = Color::linear_rgb(rgb.x, rgb.y, rgb.z)
            .to_srgba()
            .to_u8_array();
        pixels.extend(encoded);
        *v = emission
            * Vec3::new(
                decode[encoded[0] as usize],
                decode[encoded[1] as usize],
                decode[encoded[2] as usize],
            );
    }
    let mut texture = Image::new(
        Extent3d {
            width: size as u32,
            height: size as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        pixels,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    texture.sampler = ImageSampler::linear();
    SkyMap {
        field: SkyField {
            texels: values.into(),
            size,
        },
        texture,
        emission,
    }
}

impl SkyField {
    /// Called only for escaping upper-hemisphere transport rays. Below the
    /// geometric horizon RGB continues the horizon until rendered grade takes over.
    pub(crate) fn radiance(&self, direction: Vec3, uniform: Vec3) -> Vec3 {
        if self.size == 0 {
            return uniform;
        }
        let d = direction / (direction.x.abs() + direction.y.max(0.) + direction.z.abs()).max(1e-8);
        let uv = Vec2::new(d.x + d.z, d.x - d.z) * 0.5 + 0.5;
        let grid = uv.clamp(Vec2::ZERO, Vec2::ONE) * (self.size - 1) as f32;
        let lo = grid.floor().as_uvec2();
        let hi = (lo + 1).min(UVec2::splat((self.size - 1) as u32));
        let frac = grid - lo.as_vec2();
        let at = |x, y| self.texels[y as usize * self.size + x as usize];
        at(lo.x, lo.y)
            .lerp(at(hi.x, lo.y), frac.x)
            .lerp(at(lo.x, hi.y).lerp(at(hi.x, hi.y), frac.x), frac.y)
    }
}
