//! One filtered glass-and-cell laminate shared by the installed modules.
//! The aluminium rim is wide enough to survive the first few mip levels.
use super::*;

pub(crate) const LABEL: &str = "other_structure#finish231";
pub(super) const KEY: (Surface, usize) = (Surface::Metal, 231);

pub(super) fn laminate(seed: u64, images: &mut impl AssetStore<Image>) -> StandardMaterial {
    let mut rng = stream(seed, u64::from_le_bytes(*b"PVModule"));
    let base = Vec3::new(0.061, 0.075, 0.098).lerp(Vec3::new(0.082, 0.142, 0.258), rng.random());
    let tint: [f32; 60] = std::array::from_fn(|_| rng.random_range(0.84..1.13));
    let silver = Vec3::splat(rng.random_range(0.36..0.68));
    const N: u32 = 64;
    let mut rgba = Vec::with_capacity((4 * N * N) as usize);
    for y in 0..N {
        for x in 0..N {
            // 60 texels between the two rails and 60 between end caps.
            let rgb = if (2..62).contains(&x) && (2..62).contains(&y) {
                let (u, v) = (x - 2, y - 2);
                let active = base * tint[(u / 10 + 6 * (v / 6)) as usize];
                if u % 10 == 0 || v % 6 == 0 {
                    active.lerp(silver, 0.22)
                } else {
                    active
                }
            } else {
                silver
            };
            rgba.extend(rgb.to_array().map(|c| (c * 255.).round() as u8));
            rgba.push(255);
        }
    }
    StandardMaterial {
        base_color_texture: Some(images.add(mip_image(rgba, N, MapType::Color))),
        perceptual_roughness: rng.random_range(0.21..0.39),
        reflectance: 0.38,
        ..default()
    }
}
