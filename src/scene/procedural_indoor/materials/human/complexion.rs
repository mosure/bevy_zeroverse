//! One opaque, prefiltered colour atlas serves the existing skin and brow
//! draws. Pigment is bound to the actor's fitted head, independently of view.
use super::super::{mip_image, ImageAddressMode, ImageSampler, MapType};
use crate::scene::procedural_indoor::{
    humans::{
        complexion::{brow_uv, face_uv, FacePigment},
        HumanSurface, IndoorHuman,
    },
    layout::{stream, IndoorManifest},
    preparation::AssetStore,
};
use bevy::prelude::*;
use rand::Rng;
use std::collections::BTreeMap;

const SIZE: usize = 128;

fn lobe(x: f32, y: f32) -> f32 {
    (1. - x * x - y * y).max(0.).powi(2)
}

fn rgb(v: Vec3) -> [u8; 4] {
    let [r, g, b] = (v.clamp(Vec3::ZERO, Vec3::ONE) * 255.).round().to_array();
    [r as u8, g as u8, b as u8, 255]
}

fn tint(skin: Vec3, p: FacePigment, angle: f32, height: f32) -> Vec3 {
    let a = angle.abs();
    let cheek = p.cheek_flush * lobe((a - 0.65) / 0.49, (height - p.cheek_height_m) / 0.031);
    let nose = p.nose_flush * lobe(a / 0.25, (height + 0.030) / 0.024);
    let orbit = p.under_eye * lobe((a - 0.42) / 0.33, (height + 0.008) / 0.012);
    skin * (Vec3::ONE
        + Vec3::new(0.055, -0.092, -0.063) * (cheek + nose)
        + Vec3::new(-0.072, -0.119, -0.052) * orbit)
}

/// Stamp a soft elliptical mark in continuous pixel coordinates. Small
/// follicles and freckles contribute partial coverage instead of single dots.
fn mark(center: Vec2, radius: Vec2, mut paint: impl FnMut(usize, f32)) {
    let lo = (center - radius - 0.5).floor().max(Vec2::ZERO).as_uvec2();
    let hi = (center + radius + 0.5)
        .ceil()
        .min(Vec2::splat(SIZE as f32 - 1.))
        .as_uvec2();
    for y in lo.y..=hi.y {
        for x in lo.x..=hi.x {
            let q = (Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - center) / radius;
            let weight = (1. - q.length()).clamp(0., 1.);
            if weight > 0. {
                paint(y as usize * SIZE + x as usize, weight);
            }
        }
    }
}

fn chart(person: &IndoorHuman, pigment: FacePigment) -> Image {
    let srgb = |surface| {
        let c = person.material_color(surface).to_srgba();
        Vec3::new(c.red, c.green, c.blue)
    };
    let skin = srgb(HumanSurface::Skin) * 0.985;
    let brow = srgb(HumanSurface::Brow);
    let neutral = rgb(skin);
    let mut pixels = vec![neutral; SIZE * SIZE];
    // The lobes have compact support. Most of the chart, including the
    // entire neck and nape transition, has exactly the body pigment.
    for y in 0..SIZE * 3 / 4 {
        let height = (0.34 - (y as f32 + 0.5) / SIZE as f32) / 3.45;
        if !(-0.075..0.008).contains(&height) {
            continue;
        }
        for x in 2..SIZE - 2 {
            let angle = ((x as f32 + 0.5) / SIZE as f32 - 0.5) * 3.20;
            pixels[y * SIZE + x] = rgb(tint(skin, pigment, angle, height));
        }
    }
    let mut rng = stream(person.seed, u64::from_le_bytes(*b"Freckles"));
    for _ in 0..(pigment.freckles * 155.).round() as u32 {
        let side = if rng.random() { -1. } else { 1. };
        let angle = (rng.random::<f32>() + rng.random::<f32>()) * 0.52 * side;
        let y = -0.021 - 0.012 * angle.abs() + (rng.random::<f32>() - rng.random::<f32>()) * 0.018;
        let center = face_uv(angle, y) * SIZE as f32;
        let width = rng.random_range(0.48..1.20);
        let radius = Vec2::new(width, width * rng.random_range(0.70..1.28));
        let strength = rng.random_range(0.13..0.37);
        mark(center, radius, |i, w| {
            let p = pixels[i];
            let old = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32) / 255.;
            pixels[i] = rgb(old * (Vec3::ONE - Vec3::new(0.74, 0.91, 1.) * (strength * w)));
        });
    }

    // Inner hairs grow upwards. Along the outer brow they flatten and sweep
    // toward the temple. Independent roots break up the silhouette of the
    // existing fitted strip without transparent cards.
    let brow_at = |x, y| brow_uv(x, y) * SIZE as f32;
    let mut rng = stream(person.seed, u64::from_le_bytes(*b"BrowHair"));
    let mut coverage = vec![0.0_f32; SIZE * (SIZE / 4)];
    let row_start = SIZE * (SIZE * 3 / 4);
    for _ in 0..(160. + 210. * pigment.brow_density) as usize {
        let u = rng.random_range(0.005..0.958);
        let v = rng.random_range(0.015..0.76);
        let start = brow_at(u, v);
        let end = brow_at(
            u + (0.012 + 0.073 * u) * rng.random_range(0.6..1.2),
            (v + rng.random_range(0.18..0.63) * (1. - 0.58 * u)).min(0.992),
        );
        for j in 0..7 {
            let t = j as f32 / 6.;
            let center = start.lerp(end, t);
            let radius = Vec2::splat(0.76 + 0.50 * (1. - t));
            mark(center, radius, |i, w| {
                let a = &mut coverage[i - row_start];
                *a += (1. - *a) * w * 0.83;
            });
        }
    }
    let a = Color::srgb(skin.x, skin.y, skin.z).to_linear();
    let b = Color::srgb(brow.x, brow.y, brow.z).to_linear();
    let ramp: [[u8; 4]; 256] = std::array::from_fn(|i| {
        let t = i as f32 / 255.;
        let c = Srgba::from(a.mix(&b, t));
        rgb(Vec3::new(c.red, c.green, c.blue))
    });
    for (i, hair) in coverage.into_iter().enumerate() {
        let u = (((i % SIZE) as f32 + 0.5) / SIZE as f32 - 0.04) / 0.92;
        let v = (((i / SIZE + 3 * SIZE / 4) as f32 + 0.5) / SIZE as f32 - 0.80) / 0.17;
        let outline = (u * 14.)
            .min((1. - u) * 13.)
            .min(v * 5.)
            .min((1. - v) * 5.)
            .clamp(0., 1.);
        let base = outline * (0.27 + 0.51 * pigment.brow_density);
        pixels[row_start + i] = ramp[((base + (1. - base) * hair) * 255.).round() as usize];
    }

    let mut image = mip_image(
        bytemuck::allocation::cast_vec(pixels),
        SIZE as u32,
        MapType::Color,
    );
    if let ImageSampler::Descriptor(sampler) = &mut image.sampler {
        sampler.address_mode_u = ImageAddressMode::ClampToEdge;
        sampler.address_mode_v = ImageAddressMode::ClampToEdge;
    }
    // Body UVs address the far-right border. Keep that border neutral under
    // minification, including the last texel of the mip chain.
    let data = image.data.as_mut().unwrap();
    let mut offset = 0;
    let mut size = SIZE;
    while size > 0 {
        for y in 0..size {
            let i = offset + 4 * ((y + 1) * size - 1);
            data[i..i + 4].copy_from_slice(&neutral);
        }
        offset += size * size * 4;
        size /= 2;
    }
    image
}

pub(in crate::scene::procedural_indoor::materials) fn install(
    scene: &IndoorManifest,
    images: &mut impl AssetStore<Image>,
) -> BTreeMap<usize, Handle<Image>> {
    scene
        .humans
        .iter()
        .filter_map(|p| {
            let pigment = p.face_pigment()?;
            Some((p.id, images.add(chart(p, pigment))))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::layout::IndoorLayout;

    #[test]
    fn fitted_face_pigment_replays_and_keeps_body_neutral_at_every_mip() {
        let room = IndoorManifest::generate_with_humans(543, IndoorLayout::Coworking, 0.52, 0, 1.)
            .unwrap();
        let actor = &room.humans[0];
        let natural = actor.face_pigment().unwrap();
        let neutral = FacePigment {
            cheek_flush: 0.,
            nose_flush: 0.,
            under_eye: 0.,
            freckles: 0.,
            ..natural
        };
        let flushed = FacePigment {
            cheek_flush: 1.,
            nose_flush: 1.,
            under_eye: 1.,
            ..neutral
        };
        let plain = chart(actor, neutral);
        let warm = chart(actor, flushed);
        let spotted = chart(
            actor,
            FacePigment {
                freckles: 1.,
                ..flushed
            },
        );
        assert_eq!(warm.data, chart(actor, flushed).data);
        let ImageSampler::Descriptor(sampler) = &warm.sampler else {
            panic!("face uses explicit clamp sampler");
        };
        assert_eq!(sampler.address_mode_u, ImageAddressMode::ClampToEdge);
        assert_eq!(sampler.address_mode_v, ImageAddressMode::ClampToEdge);
        let [a, b, c] = [&plain, &warm, &spotted].map(|image| image.data.as_deref().unwrap());
        assert_eq!(b.len(), 87_380);
        let difference = |x: &[u8], y: &[u8]| {
            x[..SIZE * SIZE * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .zip(y.as_chunks::<4>().0)
                .filter(|(p, q)| p != q)
                .count()
        };
        assert!((300..3500).contains(&difference(a, b)));
        assert!((40..600).contains(&difference(b, c)));
        let cheek = (face_uv(0.65, natural.cheek_height_m) * SIZE as f32).as_uvec2();
        let pos = (cheek.y as usize * SIZE + cheek.x as usize) * 4;
        assert!(b[pos] >= a[pos] && b[pos + 1] < a[pos + 1]);
        assert!(c.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
        let body = &a[..4];
        let mut offset = 0;
        let mut size = SIZE;
        while size > 0 {
            for row in 0..size {
                let end = offset + 4 * (row + 1) * size;
                assert_eq!(&c[end - 4..end], body);
            }
            offset += size * size * 4;
            size /= 2;
        }
        let brow = &a[SIZE * SIZE * 3..SIZE * SIZE * 4];
        let shades = brow
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| p[0])
            .collect::<std::collections::BTreeSet<_>>();
        assert!(shades.len() > 18);
    }

    #[test]
    #[ignore = "measures CPU face atlas preparation separately from the fitted mesh"]
    fn benchmark_actor_face_charts() {
        let room = IndoorManifest::generate_with_humans(543, IndoorLayout::Coworking, 0.52, 0, 1.)
            .unwrap();
        let make = |p: &IndoorHuman| std::hint::black_box(chart(p, p.face_pigment().unwrap()));
        drop(make(&room.humans[0]));
        let mut times = Vec::new();
        for p in room.humans.iter().cycle().take(32) {
            let start = std::time::Instant::now();
            drop(make(p));
            times.push(start.elapsed().as_secs_f64() * 1000.);
        }
        times.sort_by(f64::total_cmp);
        println!(
            "face chart, 32 actors: median {:.3} ms, p95 {:.3} ms, 87380 bytes each",
            (times[15] + times[16]) * 0.5,
            times[30]
        );
    }
}
