//! Joint normal / GGX roughness filtering. Subpixel relief becomes a broader
//! specular lobe instead of vanishing when unit normals are averaged into mips.
use super::{mip_chain_image, mip_image, mipmaps::mip_bytes, MapType, TextureMaps};
use bevy::prelude::*;

fn roughness_moments() -> &'static [f32; 256] {
    static VALUES: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    VALUES.get_or_init(|| std::array::from_fn(|r| (r as f32 / 255.).powi(4)))
}

/// Planar cover glass/enamel: reduce GGX moments without allocating a normal map.
pub(super) fn flat_roughness(mut data: Vec<u8>, size: u32) -> Image {
    let mut n = size as usize;
    data.reserve(mip_bytes(n));
    let mut moments = Vec::with_capacity((n / 2).pow(2));
    let table = roughness_moments();
    while n > 1 {
        let m = n / 2;
        for y in 0..m {
            for x in 0..m {
                let i = y * 2 * n + x * 2;
                let indices = [i, i + 1, i + n, i + n + 1];
                let [a, b, c, d] = if n == size as usize {
                    indices.map(|j| table[data[j * 4 + 1] as usize])
                } else {
                    indices.map(|j| moments[j])
                };
                let moment = (a + b + c + d) * 0.25;
                if n == size as usize {
                    moments.push(moment);
                } else {
                    moments[y * m + x] = moment;
                }
                data.extend([255, (moment.sqrt().sqrt() * 255.).round() as u8, 0, 255]);
            }
        }
        moments.truncate(m * m);
        n = m;
    }
    let mut image = mip_chain_image(data, size, MapType::Data);
    image.sampler = bevy::image::ImageSampler::linear();
    image
}

pub(super) fn images((color, normal, data): TextureMaps, size: u32) -> [Image; 3] {
    let [normal, data] = relief_images(normal, data, size);
    [mip_image(color, size, MapType::Color), normal, data]
}

pub(super) fn relief_images(normal: Vec<u8>, data: Vec<u8>, size: u32) -> [Image; 2] {
    let (normal, data) = filter(normal, data, size as usize);
    [
        mip_chain_image(normal, size, MapType::Normal),
        mip_chain_image(data, size, MapType::Data),
    ]
}

#[derive(Clone, Copy, Default)]
struct Moment {
    normal: Vec3,
    roughness4: f32,
}

fn filter(mut normals: Vec<u8>, mut data: Vec<u8>, mut size: usize) -> (Vec<u8>, Vec<u8>) {
    let mip_bytes = mip_bytes(size);
    normals.reserve(mip_bytes);
    data.reserve(mip_bytes);
    // Decode each base texel directly into its 2x2 reduction. Only the
    // first reduced level needs persistent floating-point moments.
    let table = roughness_moments();
    let mut moments: Vec<Moment> = Vec::with_capacity((size / 2).pow(2));
    let mut offset = 0;
    while size > 1 {
        let next_size = size / 2;
        for y in 0..next_size {
            for x in 0..next_size {
                let mut m = Moment::default();
                let mut channels = [0_u32; 2];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let i = (y * 2 + dy) * size + x * 2 + dx;
                    let texel = if offset == 0 {
                        Moment {
                            normal: decode(&normals.as_chunks::<4>().0[i]).normalize_or(Vec3::Z),
                            // Bevy's perceptual roughness r gives GGX alpha² = r⁴.
                            roughness4: table[data[i * 4 + 1] as usize],
                        }
                    } else {
                        moments[i]
                    };
                    m.normal += texel.normal * 0.25;
                    m.roughness4 += texel.roughness4 * 0.25;
                    channels[0] += data[offset + i * 4] as u32;
                    channels[1] += data[offset + i * 4 + 2] as u32;
                }
                // Carry the UNNORMALIZED first moment to every subsequent mip.
                // Renormalizing it in the reduction would erase fine variance.
                let length = m.normal.length().clamp(0.0001, 1.);
                let variance = (1. - length) / length;
                let roughness = (m.roughness4 + variance).min(1.).sqrt().sqrt();
                normals.extend(encode(m.normal / length));
                data.extend([
                    (channels[0] / 4) as u8,
                    (roughness * 255.).round() as u8,
                    (channels[1] / 4) as u8,
                    255,
                ]);
                // A row-major 2x2 reduction has consumed every source at or
                // before this destination. Reuse the prefix without changing
                // the unnormalized moment or floating-point reduction order.
                if offset == 0 {
                    moments.push(m);
                } else {
                    moments[y * next_size + x] = m;
                }
            }
        }
        offset += size * size * 4;
        size = next_size;
        moments.truncate(next_size * next_size);
    }
    (normals, data)
}

fn decode(p: &[u8; 4]) -> Vec3 {
    Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32) / 127.5 - Vec3::ONE
}

pub(super) fn encode(n: Vec3) -> [u8; 4] {
    let p = (n * 0.5 + Vec3::splat(0.5)) * 255.;
    [p.x.round() as u8, p.y.round() as u8, p.z.round() as u8, 255]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unresolved_relief_survives_all_mips_as_roughness_not_a_false_normal() {
        let mut normals = Vec::new();
        for y in 0..8 {
            for x in 0..8 {
                normals.extend(encode(
                    Vec3::new(if (x + y) % 2 == 0 { 0.3 } else { -0.3 }, 0., 1.).normalize(),
                ));
            }
        }
        let data = [255, 51, 255, 255].repeat(64);
        let (normals, data) = filter(normals, data, 8);
        assert_eq!(normals.len(), (64 + 16 + 4 + 1) * 4);
        for n in normals[64 * 4..].as_chunks::<4>().0 {
            let n = decode(n);
            assert!(n.x.abs() < 0.005 && n.y.abs() < 0.005 && n.z > 0.99);
        }
        for r in data[64 * 4..].as_chunks::<4>().0 {
            assert!(
                r[1] > 100 && r[1] < 150,
                "lost or accumulated variance: {r:?}"
            );
            assert_eq!([r[0], r[2], r[3]], [255; 3]);
        }
    }

    #[test]
    fn a_smooth_uniform_surface_keeps_its_roughness_and_metalness() {
        let (_, data) = filter(encode(Vec3::Z).repeat(64), [255, 90, 0, 255].repeat(64), 8);
        for r in data.as_chunks::<4>().0 {
            assert!((r[1] as i32 - 90).abs() <= 1);
            assert_eq!(r[2], 0);
        }
    }
}

#[cfg(test)]
mod replay_tests;
