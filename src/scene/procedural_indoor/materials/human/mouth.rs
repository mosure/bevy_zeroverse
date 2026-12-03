//! Filtered vermilion and oral tissue on the actor's existing mouth triangles.
use super::super::{mip_image, ImageAddressMode, ImageSampler, MapType};
use crate::scene::procedural_indoor::{
    humans::{
        complexion::{lip_point, LipPigment},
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
    let lip = srgb(HumanSurface::Lip);
    let upper = lip * (1. - pigment.upper_shade * Vec3::new(0.56, 0.81, 0.75));
    let lower = lip * (1. + pigment.lower_flush * Vec3::new(0.32, 0.14, 0.20))
        + pigment.lower_flush * Vec3::new(0.023, 0.011, 0.014);
    let oral = lip * Vec3::new(0.41, 0.28, 0.33);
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
        let c = if uv.x < 0.105 {
            oral
        } else if w > 0. {
            let across = smooth(0.5 + p.y / 0.077);
            let i = ((p.x / 0.14).round() as i32 + 5).clamp(0, 10) as usize;
            let (center, tilt) = folds[i];
            let groove = smooth(1. - (p.x - center - tilt * p.y).abs() / 0.032);
            skin.lerp(lower.lerp(upper, across) * (1. - 0.037 * groove), w)
        } else {
            skin
        };
        let [r, g, b] = (c.clamp(Vec3::ZERO, Vec3::ONE) * 255.).round().to_array();
        [r as u8, g as u8, b as u8, 255]
    });
    let roughness = image::<32>(MapType::Data, |uv| {
        let p = lip_point(uv);
        let wet = if uv.x < 0.105 {
            1.
        } else {
            pigment.coverage(p) * (0.70 + 0.30 * smooth(0.55 - p.y / 0.16))
        };
        [
            255,
            ((0.95 - wet * (0.055 + 0.28 * moisture)) * 255.).round() as u8,
            0,
            255,
        ]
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

    #[test]
    fn worn_lips_replay_pigment_and_keep_a_drier_skin_border_and_wetter_lower_lip() {
        let scene = IndoorManifest::generate_with_humans(543, IndoorLayout::Coworking, 0.52, 0, 1.)
            .unwrap();
        let pixel = |im: &Image, uv: Vec2| -> [u8; 4] {
            let n = im.width();
            let p = (uv * n as f32).as_uvec2().min(UVec2::splat(n - 1));
            let offset = 4 * (p.x + p.y * n) as usize;
            im.data.as_ref().unwrap()[offset..offset + 4]
                .try_into()
                .unwrap()
        };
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
