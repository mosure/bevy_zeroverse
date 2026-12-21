//! One opaque, mipmapped print sheet serves all suite plaques in a corridor.
use super::*;
use crate::scene::procedural_indoor::{
    layout::IndoorLayout,
    program::{
        room_signs::{print_rect, SLOT},
        IndoorProgram,
    },
};
use std::collections::BTreeMap;

mod typeset;
const PRINT_VERSION: u32 = 532;

pub(crate) fn supports(s: Surface, slot: usize) -> bool {
    s == Surface::PrintedPaper && slot == SLOT
}

fn destination(p: &IndoorProgram, zone: usize) -> &'static str {
    match p.zones.get(zone).map(|z| z.activity) {
        Some(IndoorLayout::OpenOffice) => "OFFICE",
        Some(IndoorLayout::Lounge) => "LOUNGE",
        _ => "SUITE",
    }
}

fn print(p: &IndoorProgram, seed: u64, version: u32) -> Vec<u8> {
    if version >= PRINT_VERSION {
        return typeset::print(p, seed);
    }
    // Preserve the appearance of already recorded corridors.
    let mut r = stream(seed, u64::from_le_bytes(*b"SuiteInk"));
    let (paper, ink, accent) = [
        ([235, 231, 216], [43, 48, 48], [121, 76, 43]),
        ([37, 56, 64], [239, 234, 221], [123, 188, 181]),
        ([227, 233, 229], [41, 61, 74], [49, 107, 139]),
        ([57, 62, 58], [248, 237, 214], [209, 160, 91]),
        ([245, 242, 235], [54, 46, 44], [158, 76, 67]),
    ][r.random_range(0..5)];
    let heading = r.random_bool(0.69);
    let stripe = r.random_bool(0.53);
    let margin = r.random_range(7..15) as f32;
    let mut c = Canvas::new(paper);
    for (i, sign) in p.room_signs.iter().enumerate() {
        let [x, y, w, h] = print_rect(i).map(|n| n as i32);
        // The chart occupies a rectangle within a square atlas. Lettering expects
        // physical metres per pixel in X relative to Y.
        let aspect = (sign.size.x / sign.size.y) / (w as f32 / h as f32);
        c.clipped([x, y, w, h], |c| {
            if stripe {
                c.rect(x + 2, y + 3, 3, h - 6, accent);
            }
            let start = x as f32 + margin;
            let line = |c: &mut Canvas, text: &str, at: f32, height: f32, stroke| {
                lettering::Type::on_sheet(text, w as f32 - margin - 7., height, aspect, stroke)
                    .draw(c, text, Vec2::new(start, y as f32 + at), false, ink);
            };
            if heading {
                let name = destination(p, sign.zone);
                line(c, name, 5., 9., 1);
            }
            let (top, height) = if heading { (20., 25.) } else { (9., 33.) };
            line(c, &sign.number.to_string(), top, height, 2);
        });
    }
    c.0
}

pub(crate) fn install(
    scene: &IndoorManifest,
    images: &mut impl AssetStore<Image>,
    materials: &mut impl AssetStore<StandardMaterial>,
    selection: Option<&MaterialSelection>,
    variants: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    let key = (Surface::PrintedPaper, SLOT);
    let Some(p) = scene.program.as_ref().filter(|p| !p.room_signs.is_empty()) else {
        return;
    };
    if selection.is_some_and(|s| !s.finishes.contains(&key)) {
        return;
    }
    variants.insert(
        key,
        materials.add(StandardMaterial {
            base_color_texture: Some(images.add(texture(
                print(p, scene.material_seed(), scene.generator_version),
                256,
                MapType::Color,
            ))),
            perceptual_roughness: 0.62,
            ..default()
        }),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corridor() -> IndoorManifest {
        (0..64)
            .map(|seed| {
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Hallway, 0.65, 0, 0.)
                    .unwrap()
            })
            .find(|s| s.program.as_ref().unwrap().room_signs.len() >= 3)
            .unwrap()
    }

    #[test]
    fn only_demanded_signs_install_one_filtered_opaque_atlas() {
        let mut scene = corridor();
        let mut sel = MaterialSelection {
            surfaces: Default::default(),
            finishes: Default::default(),
            direct_surfaces: Default::default(),
        };
        let bake = |scene: &IndoorManifest, sel: Option<&MaterialSelection>| {
            let mut images = Assets::default();
            let mut mats = Assets::default();
            let mut variants = BTreeMap::new();
            install(scene, &mut images, &mut mats, sel, &mut variants);
            assert_eq!((images.len(), mats.len()), (variants.len(), variants.len()));
            let mat = mats.get(variants.get(&(Surface::PrintedPaper, SLOT))?)?;
            assert_eq!(mat.alpha_mode, AlphaMode::Opaque);
            let image = images
                .get(mat.base_color_texture.as_ref().unwrap())
                .unwrap();
            assert_eq!(
                image.texture_descriptor.format,
                TextureFormat::Rgba8UnormSrgb
            );
            assert_eq!(image.texture_descriptor.mip_level_count, 9);
            let bytes = image.data.as_ref().unwrap();
            assert_eq!(bytes.len(), 349524);
            assert!(bytes.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
            Some(bytes.clone())
        };
        assert!(bake(&scene, Some(&sel)).is_none());
        sel.select_finish(Surface::PrintedPaper, SLOT);
        let image = bake(&scene, Some(&sel)).unwrap();
        assert_eq!(Some(image), bake(&scene, None));
        scene.program.as_mut().unwrap().room_signs.clear();
        assert!(bake(&scene, Some(&sel)).is_none());
    }

    #[test]
    fn changing_one_room_number_only_changes_ink_on_its_own_plaque() {
        let scene = corridor();
        let seed = scene.material_seed();
        let mut p = scene.program.unwrap();
        let old = print(&p, seed, PRINT_VERSION);
        p.room_signs[1].number = 999;
        let new = print(&p, seed, PRINT_VERSION);
        let [x, y, w, h] = print_rect(1);
        let mut changed = 0;
        for (i, (a, b)) in old
            .as_chunks::<4>()
            .0
            .iter()
            .zip(new.as_chunks::<4>().0)
            .enumerate()
        {
            if a != b {
                assert!(
                    (x..x + w).contains(&(i as u32 % 256))
                        && (y..y + h).contains(&(i as u32 / 256))
                );
                changed += 1;
            }
        }
        assert!(changed > 35);
    }

    fn sheet(p: &IndoorProgram, seed: u64, version: u32) -> Vec<u8> {
        texture(print(p, seed, version), 256, MapType::Color)
            .data
            .unwrap()
    }

    #[test]
    fn room_numbers_remain_distinct_in_a_quarter_size_print() {
        // The two names differ only in the final digit, with the same advance.
        // Measure through the actual sRGB mip filter, excluding edges and labels
        // via a matched change of number on an otherwise identical sheet.
        let mut a = corridor().program.unwrap();
        for s in &mut a.room_signs {
            s.number = 310;
        }
        let mut b = a.clone();
        for s in &mut b.room_signs {
            s.number = 318;
        }
        let mut energy = [0u64; 2];
        let mut better = 0;
        let offset = (256 * 256 + 128 * 128) * 4;
        for seed in 0..32 {
            let mut delta = [0; 2];
            for (i, v) in [PRINT_VERSION - 1, PRINT_VERSION].into_iter().enumerate() {
                let left = sheet(&a, seed, v);
                let right = sheet(&b, seed, v);
                delta[i] = left[offset..][..64 * 64 * 4]
                    .iter()
                    .zip(&right[offset..])
                    .map(|(&x, &y)| u64::from(x.abs_diff(y)).pow(2))
                    .sum::<u64>();
                assert!(delta[i] > 0);
                energy[i] += delta[i];
            }
            better += usize::from(delta[1] > delta[0]);
        }
        eprintln!("Quarter-size 310 vs 318 ink difference, {better}/32 stronger, squared sRGB distances {energy:?}");
        assert!(better >= 20 && energy[1] > energy[0]);
    }

    #[test]
    #[ignore = "optional side-by-side room sign artwork review"]
    fn room_sign_print_sheet() {
        let mut p = corridor().program.unwrap();
        let mut review = image::RgbaImage::new(256 * 4, 64 * 12);
        for seed in 0..48 {
            p.room_signs[0].number =
                [305, 178, 412, 296, 559, 601, 838, 73, 240, 967, 345, 504][(seed as usize) / 4];
            for (column, v) in [PRINT_VERSION - 1, PRINT_VERSION].into_iter().enumerate() {
                let atlas = image::RgbaImage::from_raw(256, 256, print(&p, seed, v)).unwrap();
                let label = image::imageops::crop_imm(&atlas, 0, 0, 128, 64).to_image();
                image::imageops::replace(
                    &mut review,
                    &label,
                    256 * (seed % 4) as i64 + column as i64 * 128,
                    64 * (seed / 4) as i64,
                );
            }
        }
        if let Some(path) = std::env::var_os("ZV_SIGN_ARTWORK") {
            review.save(path).unwrap();
        }
    }

    #[test]
    #[ignore = "measure localized CPU printing including the full mip chain"]
    fn measure_room_sign_print() {
        let scene = corridor();
        let p = scene.program.as_ref().unwrap();
        let mut ms = Vec::new();
        for seed in 0..64 {
            let t = std::time::Instant::now();
            std::hint::black_box(texture(print(p, seed, PRINT_VERSION), 256, MapType::Color));
            ms.push(t.elapsed().as_secs_f64() * 1000.);
        }
        ms.sort_by(f64::total_cmp);
        eprintln!(
            "64 print styles, {} plaques per atlas, print_with_mips_ms median={:.3} p95={:.3}",
            p.room_signs.len(),
            ms[32],
            ms[60]
        );
    }
}
