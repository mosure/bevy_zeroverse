//! Filtered vermilion and oral tissue on the actor's existing mouth triangles.
use super::super::{mip_image, ImageAddressMode, ImageSampler, MapType};
use crate::scene::procedural_indoor::{
    humans::{
        complexion::{lip_point, LipPigment},
        oral::{OralAppearance, Tissue},
        HumanSurface, IndoorHuman,
    },
    layout::{stream, IndoorManifest},
    preparation::AssetStore,
};
use bevy::prelude::*;
use rand::Rng;
use std::collections::BTreeMap;

pub(crate) struct MouthMaps {
    pub color: Handle<Image>,
    pub roughness: Handle<Image>,
}

fn smooth(x: f32) -> f32 {
    let t = x.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

struct OralPalette {
    enamel: Vec3,
    gum: Vec3,
    tongue: Vec3,
    lining: Vec3,
}
impl OralPalette {
    fn new(p: OralAppearance, lip: Vec3) -> Self {
        let gum = Vec3::new(0.64, 0.33, 0.36).lerp(Vec3::new(0.34, 0.17, 0.21), p.gum_pigment);
        Self {
            enamel: p.enamel * Vec3::new(1.0, 0.97 - 0.04 * p.warmth, 0.91 - 0.11 * p.warmth),
            gum: gum.lerp(lip, 0.12),
            tongue: Vec3::new(0.61, 0.32, 0.36).lerp(gum, 0.30),
            lining: gum * Vec3::new(0.76, 0.63, 0.65),
        }
    }
    fn color(&self, tissue: Tissue, q: Vec2) -> Vec3 {
        match tissue {
            // Ivory towards the edge, slightly warmer dentine near the neck.
            Tissue::Enamel => {
                self.enamel
                    * Vec3::new(1. - 0.045 * q.y, 1. - 0.071 * q.y, 1. - 0.115 * q.y)
                    * (0.96 + 0.065 * q.x)
            }
            Tissue::Gum => self.gum * (0.94 + 0.09 * q.y),
            Tissue::Lining => self.lining * (1. - 0.48 * smooth(q.y)),
            Tissue::Tongue => {
                let midline = smooth(1. - (q.x - 0.5).abs() / 0.10);
                self.tongue * (1.02 - 0.22 * q.y - 0.075 * midline)
            }
        }
    }
}

fn image<const SIDE: usize>(kind: MapType, mut pixel: impl FnMut(Vec2) -> [u8; 4]) -> Image {
    let mut bytes = Vec::with_capacity(SIDE * SIDE * 4);
    for y in 0..SIDE {
        for x in 0..SIDE {
            bytes.extend(pixel((Vec2::new(x as f32, y as f32) + 0.5) / SIDE as f32));
        }
    }
    let mut image = mip_image(bytes, SIDE as u32, kind);
    if let ImageSampler::Descriptor(s) = &mut image.sampler {
        s.address_mode_u = ImageAddressMode::ClampToEdge;
        s.address_mode_v = ImageAddressMode::ClampToEdge;
    }
    image
}

fn charts(person: &IndoorHuman, pigment: LipPigment, moisture: f32) -> [Image; 2] {
    let srgb = |s| {
        let c = person.material_color(s).to_srgba();
        Vec3::new(c.red, c.green, c.blue)
    };
    let skin = srgb(HumanSurface::Skin) * 0.985;
    let detail = person.portrait_detail();
    let mut lip = srgb(HumanSurface::Lip);
    if let Some(fit) = detail {
        // Vary the blood colour independently of luminance. A lightly
        // pigmented mouth keeps a trace of the surrounding complexion.
        let muted = skin.lerp(lip, 0.62);
        let flushed = lip * Vec3::new(1.043, 0.855, 1.027) + Vec3::new(0.043, 0.008, 0.048);
        lip = muted.lerp(flushed, fit.lip_chroma);
    }
    let upper = lip * (1. - pigment.upper_shade * Vec3::new(0.56, 0.81, 0.75));
    let lower = lip * (1. + pigment.lower_flush * Vec3::new(0.32, 0.14, 0.20))
        + pigment.lower_flush * Vec3::new(0.023, 0.011, 0.014);
    let oral = lip * Vec3::new(0.41, 0.28, 0.33);
    let palette = pigment.oral.map(|p| OralPalette::new(p, lip));
    let mut rng = stream(person.seed, u64::from_le_bytes(*b"LipFolds"));
    let folds: [(f32, f32); 11] = std::array::from_fn(|i| {
        (
            (i as f32 - 5.) * 0.14 + rng.random_range(-0.048..0.048),
            rng.random_range(-0.46..0.46),
        )
    });
    let color = image::<64>(MapType::Color, |uv| {
        let p = lip_point(uv);
        let w = pigment.coverage(p);
        let c = if let Some((palette, (t, q))) = palette.as_ref().zip(Tissue::chart(uv)) {
            palette.color(t, q)
        } else if uv.x < 0.105 {
            oral
        } else if w > 0. {
            let across = smooth(0.5 + p.y / 0.077);
            let i = ((p.x / 0.14).round() as i32 + 5).clamp(0, 10) as usize;
            let (center, tilt) = folds[i];
            let groove = smooth(1. - (p.x - center - tilt * p.y).abs() / 0.032);
            let mut colour = lower.lerp(upper, across) * (1. - 0.037 * groove);
            if detail.is_some() {
                // The lips meet at the wet inner edge. Soften the return
                // towards each corner without drawing a straight dark line
                // across an open mouth.
                let corner = smooth((p.x.abs() - 0.46) / 0.43);
                let seam = smooth(1. - p.y.abs() / 0.056);
                colour *= 1. - 0.13 * seam - 0.11 * corner;
            }
            skin.lerp(colour, w)
        } else {
            skin
        };
        let [r, g, b] = (c.clamp(Vec3::ZERO, Vec3::ONE) * 255.).round().to_array();
        [r as u8, g as u8, b as u8, 255]
    });
    // Use the same chart and sampler as before. A fitted mouth includes
    // the wearer's skin multiplier here, leaving room for the folded inner
    // lips to be rougher than exposed skin. Otherwise a bright window can
    // reflect as a continuous blue stripe through the closed crease.
    let scale = detail
        .and(person.appearance.as_ref())
        .map_or(1., |a| a.skin_roughness);
    let roughness = image::<32>(MapType::Data, |uv| {
        if let Some((_, (t, q))) = palette.as_ref().zip(Tissue::chart(uv)) {
            let r = match t {
                Tissue::Enamel => scale * (0.49 + 0.12 * q.y),
                Tissue::Gum => scale * (0.64 - 0.08 * moisture),
                Tissue::Tongue => scale * (0.72 - 0.16 * moisture),
                Tissue::Lining if detail.is_some() => 0.83 + 0.10 * q.y - 0.06 * moisture,
                Tissue::Lining => 0.62 - 0.12 * moisture,
            };
            return [255, (r * 255.).round() as u8, 0, 255];
        }
        let p = lip_point(uv);
        let wet = if uv.x < 0.105 {
            1.
        } else {
            let centre = if detail.is_some() {
                1. - 0.48 * smooth(p.x.abs())
            } else {
                1.
            };
            centre * pigment.coverage(p) * (0.70 + 0.30 * smooth(0.55 - p.y / 0.16))
        };
        let mut r = scale * (0.95 - wet * (0.055 + 0.28 * moisture));
        if detail.is_some() {
            let fold = smooth(1. - p.y.abs() / 0.063) * pigment.coverage(p);
            r += (0.79 - r) * fold;
        }
        [255, (r * 255.).round() as u8, 0, 255]
    });
    [color, roughness]
}

pub(in crate::scene::procedural_indoor::materials) fn install(
    scene: &IndoorManifest,
    images: &mut impl AssetStore<Image>,
) -> BTreeMap<usize, MouthMaps> {
    scene
        .humans
        .iter()
        .filter_map(|person| {
            let c = person.appearance.as_ref()?.face.complexion.as_ref()?;
            let [color, roughness] = charts(person, c.pigment?.lips?, c.lip_moisture);
            Some((
                person.id,
                MouthMaps {
                    color: images.add(color),
                    roughness: images.add(roughness),
                },
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{humans::complexion::lip_uv, layout::IndoorLayout};
    use bevy::render::render_resource::TextureFormat;

    fn texel(im: &Image, uv: Vec2, mip: u32) -> [u8; 4] {
        let base = (0..mip).map(|i| 4 * (im.width() >> i).pow(2)).sum::<u32>();
        let n = im.width() >> mip;
        let p = (uv * n as f32).as_uvec2().min(UVec2::splat(n - 1));
        let offset = (base + 4 * (p.x + p.y * n)) as usize;
        im.data.as_ref().unwrap()[offset..offset + 4]
            .try_into()
            .unwrap()
    }

    #[test]
    fn filtered_mouth_atlas_preserves_ivory_and_distinguishes_oral_tissues() {
        let room = IndoorManifest::generate_with_humans(543, IndoorLayout::Coworking, 0.52, 0, 1.)
            .unwrap();
        let mut shades = std::collections::BTreeSet::new();
        for person in room.humans.iter().take(6) {
            let lip = person.face_pigment().unwrap().lips.unwrap();
            let [color, rough] = charts(person, lip, 0.85);
            let [archived_color, archived_rough] =
                charts(person, LipPigment { oral: None, ..lip }, 0.85);
            for level in 0..=2 {
                let sample = |t: Tissue, y| texel(&color, t.uv(0.35, y), level);
                let enamel = sample(Tissue::Enamel, 0.15);
                let neck = sample(Tissue::Enamel, 0.92);
                let tongue = sample(Tissue::Tongue, 0.28);
                let gum = sample(Tissue::Gum, 0.48);
                let lining = sample(Tissue::Lining, 0.9);
                assert!(enamel[0] > enamel[1] && enamel[1] > enamel[2]);
                assert!(enamel[2] >= neck[2] + 5 && enamel[1] >= neck[1] + 2);
                assert!(enamel[1] > tongue[1] + 35 && enamel[1] > gum[1] + 35);
                assert!(tongue[0] > tongue[1] + 30 && gum[0] > gum[1] + 20);
                assert!(lining[0] + 23 < tongue[0] && lining[0] + 16 < gum[0]);
                assert_ne!(tongue, gum);
                shades.insert(enamel);
                for (image, old) in [(&color, &archived_color), (&rough, &archived_rough)] {
                    let n = image.width() >> level;
                    for y in n / 4..n {
                        for x in 0..n {
                            let uv = (Vec2::new(x as f32, y as f32) + 0.5) / n as f32;
                            assert_eq!(texel(image, uv, level), texel(old, uv, level));
                        }
                    }
                }
                let gloss = |t: Tissue| texel(&rough, t.uv(0.35, 0.14), level)[1];
                assert!(gloss(Tissue::Enamel) < gloss(Tissue::Tongue));
            }
        }
        assert!(shades.len() >= 4);
    }

    #[test]
    fn worn_lips_replay_pigment_and_keep_a_drier_skin_border_and_wetter_lower_lip() {
        let scene = IndoorManifest::generate_with_humans(543, IndoorLayout::Coworking, 0.52, 0, 1.)
            .unwrap();
        let pixel = |im: &Image, uv| texel(im, uv, 0);
        let mut distinct = std::collections::BTreeSet::new();
        for p in scene.humans.iter().take(5) {
            let pigment = p.face_pigment().unwrap().lips.unwrap();
            let [c, r] = charts(p, pigment, 0.85);
            let [again, dry] = charts(p, pigment, 0.);
            assert_eq!(c.data, again.data);
            assert_eq!(c.texture_descriptor.format, TextureFormat::Rgba8UnormSrgb);
            assert_eq!(r.texture_descriptor.format, TextureFormat::Rgba8Unorm);
            assert_eq!(
                c.data.as_ref().unwrap().len() + r.data.as_ref().unwrap().len(),
                27_304
            );
            let edge = lip_uv(Vec2::new(0., 0.30));
            let top = lip_uv(Vec2::new(-0.22, 0.095));
            let low = lip_uv(Vec2::new(0.10, -0.084));
            let fold = lip_uv(Vec2::ZERO);
            assert!(pixel(&r, fold)[1] > pixel(&r, edge)[1]);
            assert!(pixel(&r, Tissue::Lining.uv(0.5, 0.1))[1] > 190);
            let at_skin = p.appearance.as_ref().unwrap().skin_roughness * 0.95;
            assert!((f32::from(pixel(&r, edge)[1]) / 255. - at_skin).abs() < 0.002);
            let [base, upper, lower, oral] =
                [edge, top, low, Vec2::new(0.035, 0.50)].map(|uv| pixel(&c, uv));
            distinct.insert(base);
            let skin = p.material_color(HumanSurface::Skin).to_srgba();
            let neutral =
                [skin.red, skin.green, skin.blue].map(|v| (v * 0.985 * 255.).round() as u8);
            assert_eq!(base[..3], neutral);
            assert!(oral[0] < upper[0] && lower[0] > upper[0] && lower[1] > upper[1]);
            assert_eq!(pixel(&r, edge), pixel(&dry, edge));
            assert!(pixel(&r, low)[1] + 20 < pixel(&dry, low)[1]);
            assert!(
                pixel(&r, low)[1] < pixel(&r, top)[1] && pixel(&r, top)[1] < pixel(&r, edge)[1]
            );
            for image in [&c, &r] {
                assert!(image
                    .data
                    .as_ref()
                    .unwrap()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|p| p[3] == 255));
            }
            let saved = p.face_pigment().unwrap();
            let mut json = serde_json::to_value(saved).unwrap();
            json.as_object_mut().unwrap().remove("lips");
            let archived: crate::scene::procedural_indoor::humans::complexion::FacePigment =
                serde_json::from_value(json).unwrap();
            assert_eq!(archived.lips, None);
        }
        assert!(distinct.len() >= 4);
    }

    #[test]
    fn only_instances_with_a_mouth_program_allocate_maps() {
        let mut room =
            IndoorManifest::generate_with_humans(543, IndoorLayout::Coworking, 0.52, 0, 1.)
                .unwrap();
        let wearer = room.humans[0].id;
        for p in room.humans.iter_mut().skip(1) {
            p.appearance
                .as_mut()
                .unwrap()
                .face
                .complexion
                .as_mut()
                .unwrap()
                .pigment
                .as_mut()
                .unwrap()
                .lips = None;
        }
        let mut images = Assets::<Image>::default();
        let maps = install(&room, &mut images);
        assert_eq!(maps.keys().copied().collect::<Vec<_>>(), [wearer]);
        assert_eq!(images.len(), 2);
        room.humans.clear();
        assert!(install(&room, &mut images).is_empty());
        assert_eq!(images.len(), 2);
    }
}

#[cfg(test)]
#[test]
#[ignore = "measures actor-local mouth map preparation"]
fn benchmark_actor_mouth_maps() {
    use crate::scene::procedural_indoor::layout::IndoorLayout;
    let scene =
        IndoorManifest::generate_with_humans(543, IndoorLayout::Coworking, 0.52, 0, 1.).unwrap();
    let mut times = Vec::new();
    for (i, p) in scene.humans.iter().cycle().take(33).enumerate() {
        let c = p
            .appearance
            .as_ref()
            .unwrap()
            .face
            .complexion
            .as_ref()
            .unwrap();
        let start = std::time::Instant::now();
        drop(std::hint::black_box(charts(
            p,
            c.pigment.unwrap().lips.unwrap(),
            c.lip_moisture,
        )));
        if i > 0 {
            times.push(start.elapsed().as_secs_f64() * 1000.);
        }
    }
    times.sort_by(f64::total_cmp);
    println!(
        "32 mouth map pairs, median {:.3} ms, p95 {:.3} ms, 27304 bytes including mips",
        0.5 * (times[15] + times[16]),
        times[30]
    );
}
