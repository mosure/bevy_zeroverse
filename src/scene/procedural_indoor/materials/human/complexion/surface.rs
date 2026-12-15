//! Reflectance and pigmentation on the actor-local face chart. The pigment
//! has no light direction. The facial film responds to the scene lights.
use super::{face_uv, lobe, mark, rgb, stream, SIZE};
use crate::scene::procedural_indoor::{
    humans::complexion::SkinFinish,
    materials::{field::PreparedPeriodic, mip_image, MapType},
};
use bevy::{
    image::{ImageAddressMode, ImageSampler},
    prelude::*,
};
use rand::Rng;

fn fade(x: f32) -> f32 {
    let t = x.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

pub(super) fn pigment(pixels: &mut [[u8; 4]], seed: u64, finish: SkinFinish) {
    // A field for broad vascular patches, and two scales of melanin mottling.
    // Different spatial scales keep flushing from becoming a brown noise mask.
    let mut budget = 8 * 1024;
    let fields = [([6, 7], 0x9861), ([10, 9], 0x56df), ([29, 31], 0x9fea)]
        .map(|(cells, salt)| PreparedPeriodic::new(cells, seed ^ salt, &mut budget));
    let rasters = fields.each_ref().map(|field| field.raster::<SIZE>());
    let lateral: [f32; SIZE] = std::array::from_fn(|x| {
        let angle = ((x as f32 + 0.5) / SIZE as f32 - 0.5) * 3.20;
        fade((1.51 - angle.abs()) / 0.22)
    });
    for y in 0..SIZE * 3 / 4 {
        let v = (y as f32 + 0.5) / SIZE as f32;
        let height = (0.34 - v) / 3.45;
        let vertical = fade((0.097 - height) / 0.018) * fade((height + 0.116) / 0.024);
        let [blood, broad, fine] = rasters.each_ref().map(|raster| raster.row(y));
        for x in 2..SIZE - 2 {
            let extent = vertical * lateral[x];
            let melanin = 0.64 * broad[x] + 0.36 * fine[x] - 0.5;
            let vascular = blood[x] - 0.5;
            let shift = Vec3::new(-0.13, -0.19, -0.23) * melanin
                + Vec3::new(0.10, -0.072, -0.05) * vascular;
            let px = &mut pixels[y * SIZE + x];
            let c = Vec3::new(px[0] as f32, px[1] as f32, px[2] as f32) / 255.;
            *px = rgb(c * (Vec3::ONE + shift * (finish.mottling * extent)));
        }
    }
    // Isolated lentigines differ from the small central band of freckles.
    // Vary side and placement independently on the forehead, temple and cheek.
    let mut r = stream(seed, u64::from_le_bytes(*b"SkinMark"));
    for _ in 0..(finish.spot_density * 15.).round() as usize {
        let side = if r.random() { 1. } else { -1. };
        let (angle, height) = if r.random_bool(0.38) {
            (r.random_range(0.05..1.14), r.random_range(0.032..0.074))
        } else {
            (r.random_range(0.51..1.24), r.random_range(-0.078..-0.019))
        };
        let center = face_uv(angle * side, height) * SIZE as f32;
        let radius = r.random_range(0.82..1.9);
        let depth = r.random_range(0.10..0.32);
        mark(
            center,
            Vec2::new(radius, radius * r.random_range(0.71..1.21)),
            |i, w| {
                let p = pixels[i];
                let c = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32) / 255.;
                pixels[i] = rgb(c * (Vec3::ONE - Vec3::new(0.72, 0.92, 1.) * (w * depth)));
            },
        );
    }
}

/// Smooth optical zoning shared by all wearers. The fitted eye landmarks
/// locate the strip, so camera direction or scene dimensions never enter it.
pub(super) fn film_mask() -> Image {
    const N: usize = 64;
    let mut rgba = Vec::with_capacity(N * N * 4);
    for y in 0..N {
        let h = (0.34 - (y as f32 + 0.5) / N as f32) / 3.45;
        for x in 0..N {
            let angle = ((x as f32 + 0.5) / N as f32 - 0.5) * 3.20;
            let nose = lobe(angle / 0.36, (h + 0.018) / 0.052);
            let forehead = 0.83 * lobe(angle / 0.97, (h - 0.045) / 0.043);
            let chin = 0.49 * lobe(angle / 0.54, (h + 0.088) / 0.026);
            let cheek = 0.22 * lobe((angle.abs() - 0.72) / 0.47, (h + 0.037) / 0.041);
            let amount = 1. - (1. - nose) * (1. - forehead) * (1. - chin) * (1. - cheek);
            rgba.extend([(amount * 255.).round() as u8, 0, 0, 255]);
        }
    }
    let mut image = mip_image(rgba, N as u32, MapType::Data);
    if let ImageSampler::Descriptor(s) = &mut image.sampler {
        s.address_mode_u = ImageAddressMode::ClampToEdge;
        s.address_mode_v = ImageAddressMode::ClampToEdge;
    }
    super::body_border(&mut image, N, [0, 0, 0, 255]);
    image
}
