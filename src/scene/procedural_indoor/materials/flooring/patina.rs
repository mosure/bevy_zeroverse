//! Variation acquired *after* installation. Keep the stock's exact cut geometry,
//! joints, yarn and tangent-space normals. Map the larger-scale finish just once
//! across the room, including slab cuts and continuous adjoining floors.
use super::{hash, laying, stream, MaterialRecipe};
use crate::scene::procedural_indoor::{
    layout::{AdjoiningFloor, IndoorManifest},
    materials::{mipmaps, Surface},
    preparation::AssetStore,
};
use bevy::{
    image::{ImageAddressMode, ImageSampler},
    math::Affine2,
    mesh::{MeshTag, UvChannel},
    prelude::*,
};
use rand::Rng;

#[cfg(test)]
mod tests;
mod traffic;

const VERSION: u32 = 560;
// A raster-only companion to the floor stock. Diffuse transport and
// annotation surfaces retain the unmodified stock key.
pub(in crate::scene::procedural_indoor::materials) const FINISH: (Surface, usize) =
    (Surface::Floor, 0);
// ZVF and the side of the square chart in metres. The same transform applies
// before and after scene rotation, independently of every camera and exposure.
pub(in crate::scene::procedural_indoor) const TAG: u32 = 0x5a56_4600;

pub(in crate::scene::procedural_indoor::materials) struct InstalledFloor {
    pub material: Handle<StandardMaterial>,
    pub tag: MeshTag,
}

pub(in crate::scene::procedural_indoor::materials) fn install(
    scene: &IndoorManifest,
    stock: &StandardMaterial,
    images: &mut impl AssetStore<Image>,
    materials: &mut impl AssetStore<StandardMaterial>,
) -> Option<InstalledFloor> {
    let chart = Chart::new(scene)?;
    let mut material = stock.clone();
    // The stock's red occlusion channel is already fetched with roughness.
    // Reuse the second lookup, just for this installation. The shader keys on
    // both UV-B and the mesh tag, leaving unrelated UV-B materials alone.
    material.occlusion_channel = UvChannel::Uv1;
    material.occlusion_texture = Some(images.add(chart.bake(scene)));
    Some(InstalledFloor {
        material: materials.add(material),
        tag: MeshTag::new(TAG | chart.span),
    })
}

struct Chart {
    frame: Affine2,
    span: u32,
    side: usize,
}

impl Chart {
    fn new(scene: &IndoorManifest) -> Option<Self> {
        if scene.generator_version < VERSION
            || scene
                .program
                .as_ref()?
                .materials
                .get(Surface::Floor as usize)?
                .detail_scale
                == Some(0.)
        {
            return None;
        }
        let frame = laying::mapping(scene)?;
        let reach = |p: &Vec2| {
            frame
                .transform_point2(Vec2::new(p.x, -p.y))
                .abs()
                .max_element()
        };
        let mut radius = scene
            .envelope
            .as_ref()?
            .footprint
            .iter()
            .map(reach)
            .fold(0., f32::max);
        let next = scene.adjoining_space();
        if next.floor == AdjoiningFloor::Continuous {
            radius = next
                .footprint(scene.room_size)
                .iter()
                .map(reach)
                .fold(radius, f32::max);
        }
        // Leave a gutter beyond the last whole texel. Never fold an oversized
        // imported room onto itself or overlap another mesh tag.
        let span = (radius * 2. + 1.).ceil() as u32;
        (1..=255).contains(&span).then_some(Self {
            frame,
            span,
            side: if span <= 28 { 128 } else { 256 },
        })
    }

    fn bake(&self, scene: &IndoorManifest) -> Image {
        let recipe = &scene.program.as_ref().unwrap().materials[Surface::Floor as usize];
        let side = self.side;
        let pitch = self.span as f32 / side as f32;
        let finish = Finish::sample(recipe, scene.floor_style, pitch);
        let traffic = traffic::field(scene, self, recipe.seed);
        let mut bytes = Vec::with_capacity(side * side * 4 + mipmaps::mip_bytes(side));
        for (i, load) in traffic.into_iter().enumerate() {
            let metric = (Vec2::new((i % side) as f32, (i / side) as f32)
                - Vec2::splat((side - 1) as f32 * 0.5))
                * pitch;
            bytes.extend_from_slice(&finish.sample_at(metric, load));
        }
        // Data maps normally have constant alpha. Here it carries the change
        // in roughness; keep all three signals linear down to the last mip.
        let mut image =
            mipmaps::filter_blocks(bytes, side as u32, mipmaps::MapType::Data, |a, b| {
                std::array::from_fn(|i| {
                    let sum = a[i] as u16 + a[i + 4] as u16 + b[i] as u16 + b[i + 4] as u16;
                    ((sum + 2) / 4) as u8
                })
            });
        if let ImageSampler::Descriptor(s) = &mut image.sampler {
            s.address_mode_u = ImageAddressMode::ClampToEdge;
            s.address_mode_v = ImageAddressMode::ClampToEdge;
        }
        image
    }
}

/// The three responses are linear gain, warm/cool pigment and a change in
/// perceptual roughness. Nap can lighten *or* darken when brushed. Hard floors
/// can develop a polished track or a slightly more matte, scuffed finish.
struct Finish {
    seed: u64,
    wash: Vec2,
    detail: Vec2,
    sweep: Vec2,
    direction: Vec2,
    wander: f32,
    variation: Vec3,
    pass: Vec3,
    worn: Vec3,
}

impl Finish {
    fn sample(recipe: &MaterialRecipe, style: u32, pitch: f32) -> Self {
        let mut r = stream(recipe.seed, u64::from_le_bytes(*b"FloorUse"));
        let fresh = r.random_bool(0.16);
        let strength = recipe.detail_scale.unwrap_or(1.)
            * if fresh {
                r.random_range(0.24..0.52)
            } else {
                r.random_range(0.68..1.20)
            };
        let polish = if r.random_bool(0.62) { -1. } else { 1. };
        let lift = if r.random_bool(0.5) { -1. } else { 1. };
        let along = recipe
            .layers
            .as_ref()
            .is_some_and(|l| l.quarter_turn % 2 == 1);
        let (width, length, angle, variation, pass, worn) = match style {
            0 => (
                r.random_range(0.16..0.44),
                r.random_range(1.2..4.6),
                if along {
                    std::f32::consts::FRAC_PI_2
                } else {
                    0.
                },
                Vec3::new(0.15, 0.052, 0.057),
                Vec3::new(0.122, 0.052, 0.039),
                Vec3::new(0.135 * lift, -0.035, 0.122 * polish),
            ),
            1 => (
                r.random_range(0.34..1.05),
                r.random_range(1.3..4.4),
                r.random_range(0.0..std::f32::consts::PI),
                Vec3::new(0.235, 0.073, 0.032),
                Vec3::new(0.18, 0.012, -0.042),
                Vec3::new(0.21 * lift, 0.065, -0.052),
            ),
            _ => (
                r.random_range(0.43..1.58),
                r.random_range(0.75..3.4),
                r.random_range(0.0..std::f32::consts::PI),
                Vec3::new(0.17, 0.043, 0.062),
                Vec3::new(0.063, 0.014, 0.065),
                Vec3::new(0.107 * lift, 0.035, 0.153 * polish),
            ),
        };
        let spread = Vec2::new(r.random_range(1.1..3.45), r.random_range(1.1..3.45));
        // Keep the smallest feature resolved even in long halls.
        let frequency = |spacing: Vec2| spacing.max(Vec2::splat(pitch * 1.6)).recip();
        Self {
            seed: r.random(),
            wash: frequency(spread),
            detail: frequency(Vec2::new(
                r.random_range(0.18..0.49),
                r.random_range(0.18..0.49),
            )),
            sweep: frequency(Vec2::new(width, length)),
            direction: Vec2::from_angle(angle),
            wander: if style == 0 {
                0.
            } else {
                r.random_range(0.08..0.83)
            },
            variation: variation * strength,
            pass: pass * (strength * r.random_range(0.24..1.38)),
            worn: worn * (strength * r.random_range(0.55..1.25)),
        }
    }

    fn sample_at(&self, p: Vec2, load: f32) -> [u8; 4] {
        let body = cloud(p * self.wash, self.seed);
        let fleck = cloud(p * self.detail, self.seed ^ 0x6f31);
        let lane = p.rotate(self.direction) * self.sweep + Vec2::X * (body * self.wander);
        let sweep = cloud(lane, self.seed ^ 0xfe19);
        let shade = cloud(p * self.wash.yx() * 1.63, self.seed ^ 0xe64b);
        let field = Vec3::new(
            0.76 * body + 0.40 * fleck,
            shade + 0.26 * fleck,
            0.68 * shade - 0.38 * body + 0.42 * fleck,
        );
        let response = self.variation * field
            + self.pass * sweep
            + self.worn * (load * (0.87 + 0.23 * fleck - 0.12 * shade));
        // Green, blue and alpha decode at 1/256, 1/1024 and 1/512
        // respectively. Red is neutral for a stock occlusion-only reader.
        let q = response * Vec3::new(256., 1024., 512.) + Vec3::splat(128.5);
        [255, q.x as u8, q.y as u8, q.z as u8]
    }
}

/// Aperiodic value noise. Signed lattice coordinates remain distinct on both
/// sides of the origin; using abs() here would mirror the room.
fn cloud(p: Vec2, seed: u64) -> f32 {
    let lo = p.floor();
    let d = p - lo;
    let s = d * d * (Vec2::splat(3.) - d * 2.);
    // The XOR in the stock hash can alias (x,y) with (-x,-y) at
    // symmetric lattice points. Move its origin outside the chart.
    let [x, y] = (lo.as_ivec2() + IVec2::new(1277, 2551))
        .as_uvec2()
        .to_array();
    let row = |j| {
        let a = hash(x, j, seed);
        a + s.x * (hash(x.wrapping_add(1), j, seed) - a)
    };
    let a = row(y);
    (a + (row(y.wrapping_add(1)) - a) * s.y) * 2. - 1.
}
