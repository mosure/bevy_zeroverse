//! Face-chart ambient occlusion. The skin keeps its own albedo under direct light.
use super::super::super::mipmaps::{mip_bytes, mip_chain_image};
use super::*;

fn mask() -> Image {
    // Only the lining samples V near 0.88. Normal facial UVs end at 0.765
    // and the rest of the body samples the far-right, clamped border.
    const SIDE: usize = 32;
    let mut image = mip_chain_image(
        vec![255; SIDE * SIDE * 4 + mip_bytes(SIDE)],
        SIDE as u32,
        MapType::Data,
    );
    image.texture_descriptor.label = Some("Indoor nasal lining ambient occlusion");
    let bytes = image.data.as_mut().unwrap();
    let mut offset = 0;
    let mut size = SIDE;
    while size >= 8 {
        for y in 1..size - 1 {
            let v = (y as f32 + 0.5) / size as f32;
            if !(0.83..0.96).contains(&v) {
                continue;
            }
            for x in 1..size - 1 {
                let u = (x as f32 + 0.5) / size as f32;
                let loss = ((u - 0.17) / 0.62).clamp(0., 1.) * ((0.99 - u) / 0.14).clamp(0., 1.);
                bytes[offset + 4 * (y * size + x)] = ((1. - loss) * 255.).round() as u8;
            }
        }
        offset += size * size * 4;
        size /= 2;
    }
    if let ImageSampler::Descriptor(s) = &mut image.sampler {
        s.address_mode_u = ImageAddressMode::ClampToEdge;
        s.address_mode_v = ImageAddressMode::Repeat;
        s.anisotropy_clamp = 1;
    }
    image
}

pub(super) fn shared() -> &'static Image {
    static MASK: std::sync::OnceLock<Image> = std::sync::OnceLock::new();
    MASK.get_or_init(mask)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::humans::complexion::{lid_margin_uv, nasal_uv};

    #[test]
    fn only_the_nasal_lining_reads_occlusion_in_the_filtered_skin_atlas() {
        let im = mask();
        let mut size = im.width() as usize;
        let bytes = im.data.unwrap();
        let mut offset = 0;
        while size > 0 {
            let sample = |uv: Vec2| {
                let coord = Vec2::new(uv.x.clamp(0., 1.), uv.y.rem_euclid(1.)) * size as f32 - 0.5;
                let ix = coord.floor().as_ivec2();
                let f = coord - coord.floor();
                let pixel = |dx: i32, dy: i32| {
                    let x = (ix.x + dx).clamp(0, size as i32 - 1) as usize;
                    let y = (ix.y + dy).rem_euclid(size as i32) as usize;
                    f32::from(bytes[offset + 4 * (y * size + x)]) / 255.
                };
                pixel(0, 0)
                    .lerp(pixel(1, 0), f.x)
                    .lerp(pixel(0, 1).lerp(pixel(1, 1), f.x), f.y)
            };
            for x in 0..=32 {
                for y in 0..=32 {
                    let u = x as f32 / 32.;
                    let v = y as f32 / 32.;
                    assert_eq!(
                        sample(Vec2::new(u, v * 0.750 + 0.015)),
                        1.,
                        "face mip {size}"
                    );
                    assert_eq!(sample(Vec2::new(32. + u, v)), 1., "body mip {size}");
                    assert_eq!(
                        sample(lid_margin_uv(Vec2::new(u, v), u)),
                        1.,
                        "lid mip {size}"
                    );
                }
            }
            if size >= 32 {
                for v in [0.2, 0.4, 0.6, 0.8, 1.] {
                    for source in [Vec2::ZERO, Vec2::ONE] {
                        assert!((sample(nasal_uv(source, v)) - v).abs() < 0.021);
                    }
                }
            }
            offset += 4 * size * size;
            size /= 2;
        }
        assert_eq!(offset, bytes.len());
    }
}
