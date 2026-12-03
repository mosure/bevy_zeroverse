//! One opaque, prefiltered colour atlas serves the existing skin and brow
//! draws. Pigment is bound to the actor's fitted head, independently of view.
use super::super::{mip_image, ImageAddressMode, ImageSampler, MapType};
use crate::scene::procedural_indoor::{
    humans::{
        complexion::{brow_uv, face_uv, paired_brow_uv, FacePigment},
        HumanSurface, IndoorHuman,
    },
    layout::{stream, IndoorManifest},
    preparation::AssetStore,
};
use bevy::prelude::*;
use rand::Rng;
use std::collections::BTreeMap;

mod occlusion;
mod surface;

pub(crate) struct SkinMaps {
    pub color: Handle<Image>,
    pub occlusion: Option<Handle<Image>>,
}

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
    if let Some(finish) = pigment.finish {
        surface::pigment(&mut pixels, person.seed, finish);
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
    let paired = pigment.finish.is_some();
    let brow_at = |side, x, y| {
        if paired {
            paired_brow_uv(side, x, y)
        } else {
            brow_uv(x, y)
        }
    };
    let mut coverage = vec![0.0_f32; SIZE * (SIZE / 4)];
    let row_start = SIZE * (SIZE * 3 / 4);
    for side in 0..if paired { 2 } else { 1 } {
        let salt = if side == 0 {
            *b"BrowHair"
        } else {
            *b"BrowRght"
        };
        let mut rng = stream(person.seed, u64::from_le_bytes(salt));
        for _ in 0..(160. + 210. * pigment.brow_density) as usize {
            let u = rng.random_range(0.005..0.958);
            let v = rng.random_range(0.015..0.76);
            let start = brow_at(side, u, v) * SIZE as f32;
            let end = brow_at(
                side,
                u + (0.012 + 0.073 * u) * rng.random_range(0.6..1.2),
                (v + rng.random_range(0.18..0.63) * (1. - 0.58 * u)).min(0.992),
            ) * SIZE as f32;
            for j in 0..7 {
                let t = j as f32 / 6.;
                let center = start.lerp(end, t);
                let r = 0.76 + 0.50 * (1. - t);
                let radius = if paired {
                    Vec2::new(r, r * 0.60)
                } else {
                    Vec2::splat(r)
                };
                mark(center, radius, |i, w| {
                    let a = &mut coverage[i - row_start];
                    *a += (1. - *a) * w * 0.83;
                });
            }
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
        let y = ((i / SIZE + 3 * SIZE / 4) as f32 + 0.5) / SIZE as f32;
        let v = if paired {
            let side = usize::from(y > 0.883);
            (y - paired_brow_uv(side, 0., 0.).y) / 0.079
        } else {
            (y - 0.80) / 0.17
        };
        let outline = (u * 14.)
            .min((1. - u) * 13.)
            .min(v * 5.)
            .min((1. - v) * 5.)
            .clamp(0., 1.);
        // Leave room for individual fibres and visible skin within the brow.
        let undercoat = if paired {
            0.10 + 0.36 * pigment.brow_density
        } else {
            0.27 + 0.51 * pigment.brow_density
        };
        let base = outline * undercoat;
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
    if pigment.lid_margins.is_some() {
        image.texture_descriptor.label = Some("Indoor facial pigment with lid margins");
        paint_lid_ramp(&mut image, skin, brow);
    }
    // Body UVs address the far-right border. Keep that border neutral under
    // minification, including the last texel of the mip chain.
    body_border(&mut image, SIZE, neutral);
    image
}

fn paint_lid_ramp(image: &mut Image, skin: Vec3, brow: Vec3) {
    // The brow and frontal skin stop before the last row. Author a small
    // coverage ramp at its useful mip levels so a subpixel lid margin
    // filters smoothly. The coarser levels keep the neutral skin color.
    let tint = brow.min(skin * 0.71) * 0.79;
    let root = Color::srgb(tint.x, tint.y, tint.z).to_linear();
    let base = Color::srgb(skin.x, skin.y, skin.z).to_linear();
    let data = image.data.as_mut().unwrap();
    let mut offset = 0;
    let mut size = SIZE;
    while size >= 8 {
        for x in 0..size {
            let u = (x as f32 + 0.5) / size as f32;
            if !(0.0..0.39).contains(&u) {
                continue;
            }
            let filtered = ((size as f32 - 4.) / 12.).clamp(0., 1.);
            let t =
                ((u - 0.06) / 0.22).clamp(0., 1.) * ((0.39 - u) / 0.09).clamp(0., 1.) * filtered;
            let c = Srgba::from(base.mix(&root, t));
            let i = offset + ((size - 1) * size + x) * 4;
            data[i..i + 4].copy_from_slice(&rgb(Vec3::new(c.red, c.green, c.blue)));
        }
        offset += size * size * 4;
        size /= 2;
    }
}

fn body_border(image: &mut Image, mut size: usize, neutral: [u8; 4]) {
    let data = image.data.as_mut().unwrap();
    let mut offset = 0;
    while size > 0 {
        for y in 0..size {
            let i = offset + 4 * ((y + 1) * size - 1);
            data[i..i + 4].copy_from_slice(&neutral);
        }
        offset += size * size * 4;
        size /= 2;
    }
}

pub(in crate::scene::procedural_indoor::materials) fn shared_film(
    scene: &IndoorManifest,
    images: &mut impl AssetStore<Image>,
) -> Option<Handle<Image>> {
    static MASK: std::sync::OnceLock<Image> = std::sync::OnceLock::new();
    scene
        .humans
        .iter()
        .any(|p| {
            p.face_pigment()
                .and_then(|p| p.finish)
                .is_some_and(|f| f.film_strength > 0.)
        })
        .then(|| images.add(MASK.get_or_init(surface::film_mask).clone()))
}

pub(in crate::scene::procedural_indoor::materials) fn install(
    scene: &IndoorManifest,
    images: &mut impl AssetStore<Image>,
) -> BTreeMap<usize, SkinMaps> {
    let mut shared = None;
    scene
        .humans
        .iter()
        .filter_map(|p| {
            let pigment = p.face_pigment()?;
            let color = images.add(chart(p, pigment));
            let occlusion = p
                .appearance
                .as_ref()
                .and_then(|a| a.form?.profile)
                .map(|_| {
                    shared
                        .get_or_insert_with(|| images.add(occlusion::shared().clone()))
                        .clone()
                });
            Some((p.id, SkinMaps { color, occlusion }))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::layout::IndoorLayout;

    #[test]
    fn lid_pigment_stays_in_its_filtered_color_strip() {
        let room = IndoorManifest::generate_with_humans(543, IndoorLayout::Coworking, 0.52, 0, 1.)
            .unwrap();
        let actor = &room.humans[0];
        let pigment = actor.face_pigment().unwrap();
        let shaded = chart(actor, pigment).data.unwrap();
        let old = chart(
            actor,
            FacePigment {
                lid_margins: None,
                ..pigment
            },
        )
        .data
        .unwrap();
        assert_eq!(shaded.len(), old.len());
        let (mut size, mut offset) = (SIZE, 0);
        while size > 0 {
            for i in 0..size * size {
                let j = offset + 4 * i;
                if shaded[j..j + 4] != old[j..j + 4] {
                    assert!(
                        size >= 8
                            && i / size == size - 1
                            && (i % size) as f32 / (size as f32) < 0.39
                    );
                    assert_eq!(shaded[j + 3], 255);
                }
            }
            if size >= 8 {
                // The previous last row includes filtered hairs from the brow
                // above it. Compare the two ends of the actual lid ramp.
                let red =
                    |u: f32| shaded[offset + ((size - 1) * size + (u * size as f32) as usize) * 4];
                assert!(red(0.28) < red(0.06), "lid pigment at mip {size}");
            }
            offset += size * size * 4;
            size /= 2;
        }
        assert_eq!(offset, shaded.len());
    }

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
    fn pigment_varies_over_the_face_and_brows_have_independent_fibres() {
        let room = IndoorManifest::generate_with_humans(543, IndoorLayout::Coworking, 0.52, 0, 1.)
            .unwrap();
        let person = &room.humans[0];
        let mut program = person.face_pigment().unwrap();
        let finish = program.finish.as_mut().unwrap();
        finish.mottling = 0.;
        finish.spot_density = 0.;
        let plain = chart(person, program);
        program.finish.as_mut().unwrap().mottling = 0.9;
        let mottled = chart(person, program);
        program.finish.as_mut().unwrap().spot_density = 1.;
        let spotted = chart(person, program);
        let texels = |image: &Image| image.data.as_ref().unwrap()[..SIZE * SIZE * 3].to_vec();
        let [plain, mottled, spotted] = [&plain, &mottled, &spotted].map(texels);
        let changed = |a: &[u8], b: &[u8]| {
            a.as_chunks::<4>()
                .0
                .iter()
                .zip(b.as_chunks::<4>().0)
                .filter(|(p, q)| p != q)
                .count()
        };
        assert!(changed(&plain, &mottled) > SIZE * SIZE / 3);
        assert!((20..250).contains(&changed(&mottled, &spotted)));

        let modern = chart(person, program);
        program.finish = None;
        let legacy = chart(person, program);
        let bytes = modern.data.as_ref().unwrap();
        let at = |uv: Vec2| {
            let p = (uv * SIZE as f32).as_uvec2();
            bytes[4 * (p.y as usize * SIZE + p.x as usize)]
        };
        let mut differences = 0;
        for x in 8..90 {
            for y in 2..8 {
                let pair =
                    [0, 1].map(|side| at(paired_brow_uv(side, x as f32 / 100., y as f32 / 10.)));
                differences += usize::from(pair[0].abs_diff(pair[1]) > 3);
            }
        }
        assert!(differences > 180, "distinct brow samples {differences}/492");
        assert_eq!(
            &bytes[SIZE * SIZE * 4 - 4..SIZE * SIZE * 4],
            &legacy.data.unwrap()[..4]
        );
    }

    #[test]
    fn facial_film_is_linear_local_and_allocated_only_for_wearers() {
        use bevy::render::render_resource::TextureFormat;
        let mut room =
            IndoorManifest::generate_with_humans(543, IndoorLayout::Coworking, 0.52, 0, 1.)
                .unwrap();
        let mut images = Assets::<Image>::default();
        let strength = |h: &mut IndoorHuman, value| {
            h.appearance
                .as_mut()
                .unwrap()
                .face
                .complexion
                .as_mut()
                .unwrap()
                .pigment
                .as_mut()
                .unwrap()
                .finish
                .as_mut()
                .unwrap()
                .film_strength = value;
        };
        for person in &mut room.humans {
            strength(person, 0.);
        }
        assert!(shared_film(&room, &mut images).is_none());
        assert!(images.is_empty());
        for person in &mut room.humans[..2] {
            strength(person, 0.32);
        }
        let handle = shared_film(&room, &mut images).unwrap();
        assert_eq!(images.len(), 1);
        let image = images.get(&handle).unwrap();
        assert_eq!(image.texture_descriptor.format, TextureFormat::Rgba8Unorm);
        let data = image.data.as_ref().unwrap();
        assert_eq!(data.len(), 21_844);
        let n = image.width() as usize;
        let at = |angle, height| {
            let p = (face_uv(angle, height) * n as f32).as_uvec2();
            data[4 * (p.y as usize * n + p.x as usize)]
        };
        assert!(at(0., -0.018) > 240 && at(0., 0.045) > 195);
        assert!((38..68).contains(&at(0.72, -0.037)));
        assert_eq!(at(1.52, -0.037), 0);
        let mut offset = 0;
        for level in 0..image.texture_descriptor.mip_level_count {
            let size = n >> level;
            for y in 0..size {
                assert_eq!(data[offset + 4 * ((y + 1) * size - 1)], 0);
            }
            offset += size * size * 4;
        }
        assert_eq!(offset, data.len());
    }

    #[test]
    #[ignore = "measures CPU face atlas preparation separately from the fitted mesh"]
    fn benchmark_actor_face_charts() {
        let room = IndoorManifest::generate_with_humans(543, IndoorLayout::Coworking, 0.52, 0, 1.)
            .unwrap();
        let mut times = [Vec::new(), Vec::new()];
        for (i, p) in room.humans.iter().cycle().take(33).enumerate() {
            for k in [i % 2, 1 - i % 2] {
                let mut pigment = p.face_pigment().unwrap();
                if k == 0 {
                    pigment.finish = None;
                }
                let start = std::time::Instant::now();
                drop(std::hint::black_box(chart(p, pigment)));
                if i > 0 {
                    times[k].push(start.elapsed().as_secs_f64() * 1000.);
                }
            }
        }
        for (name, mut times) in ["legacy", "regional"].into_iter().zip(times) {
            times.sort_by(f64::total_cmp);
            println!(
                "{name} face chart, 32 builds: median {:.3} ms, p95 {:.3} ms, 87380 bytes each",
                (times[15] + times[16]) * 0.5,
                times[30]
            );
        }
    }
}
