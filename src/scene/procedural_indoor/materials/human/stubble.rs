//! A fitted opaque pigment chart for each short groom. The follicle mask is shared
//! across the session and pigment mipmaps average in linear light.
use super::super::{mip_image, ImageAddressMode, ImageSampler, MapType};
use crate::scene::procedural_indoor::humans::{
    grooming::{CutEdge, FacialGroom, FacialHairStyle, GroomLines},
    HumanSurface,
};
use crate::scene::procedural_indoor::{
    layout::{stream, IndoorManifest},
    preparation::AssetStore,
};
use bevy::prelude::*;
use rand::Rng;
use std::collections::BTreeMap;
use std::sync::OnceLock;

mod seam;
const SIZE: i32 = 128;
fn follicles() -> &'static [u8] {
    static IMAGE: OnceLock<Vec<u8>> = OnceLock::new();
    IMAGE.get_or_init(|| {
        let mut rng = stream(0x464f4c4c49434c45, 0x42454152444d4150);
        let mut pixels = vec![0; (SIZE * SIZE) as usize];
        for _ in 0..720 {
            let root = Vec2::new(
                rng.random_range(0.0..SIZE as f32),
                rng.random_range(0.0..SIZE as f32),
            );
            let strand = Vec2::new(rng.random_range(-1.8..1.8), rng.random_range(1.0..4.3));
            let radius = rng.random_range(0.38..0.92);
            let pigment = rng.random_range(42.0..121.0);
            let lo = (root.min(root + strand) - Vec2::splat(1.5))
                .floor()
                .as_ivec2();
            let hi = (root.max(root + strand) + Vec2::splat(1.5))
                .ceil()
                .as_ivec2();
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let offset = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - root;
                    let t = (offset.dot(strand) / strand.length_squared()).clamp(0., 1.);
                    let coverage = (0.50 + radius * (1. - 0.65 * t)
                        - (offset - t * strand).length())
                    .clamp(0., 1.);
                    let i = (y.rem_euclid(SIZE) * SIZE + x.rem_euclid(SIZE)) as usize;
                    pixels[i] = pixels[i].max((coverage * pigment * 2.1).round() as u8);
                }
            }
        }
        pixels
    })
}
fn smooth(x: f32) -> f32 {
    let t = x.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

/// The jaw is denser than the lateral cheek. Let the tips thin out
/// before the fitted sideburn ends and leave two lighter patches below
/// the lower lip. A goatee keeps its narrow tuft between those patches.
fn growth(p: Vec2, taper: f32, tuft: f32, fullness: f32) -> f32 {
    let x = p.x.abs();
    let side = smooth((0.072 - x) / taper);
    let cheek = smooth((x - 0.026) / 0.033) * smooth((p.y + 0.028) / 0.034);
    let dip = (1. - ((x - 0.014) / tuft).powi(2) - ((p.y + 0.019) / 0.010).powi(2)).max(0.);
    side * (1. - 0.76 * dip * dip) * (1. - fullness * cheek)
}

pub(crate) struct GroomMaps {
    pub(crate) color: Handle<Image>,
    pub(crate) roughness: Option<Handle<Image>>,
}

fn chart(
    seed: u64,
    groom: FacialGroom,
    skin: Color,
    pigment: Color,
    finish: Option<(f32, f32)>,
    contour: Option<(&Image, &[CutEdge])>,
) -> (Image, Option<Image>) {
    let skin = skin.to_linear();
    let pigment = pigment.to_linear();
    let colours: [[u8; 3]; 256] = std::array::from_fn(|i| {
        let c = Color::from(skin.mix(&pigment, i as f32 / 255.)).to_srgba();
        [c.red, c.green, c.blue].map(|c| (c * 0.985 * 255.).round() as u8)
    });
    let roots = follicles();
    let mut rng = stream(seed, 0x464f4c4c49434c45);
    let phase = IVec2::new(rng.random_range(0..SIZE), rng.random_range(0..SIZE));
    let taper = rng.random_range(0.012..0.022);
    let tuft = rng.random_range(0.008..0.014);
    let thinning = rng.random_range(0.14..0.52);
    let (fade, density) = match (groom.feather, groom.style) {
        (Some(f), FacialHairStyle::Stubble) => (0.005 + 0.004 * f, 0.17 + 0.09 * (1. - f)),
        (Some(f), _) => (0.0012 + 0.0017 * f, 0.34 + 0.18 * (1. - f)),
        (None, FacialHairStyle::Stubble) => (0.010, 0.38),
        (None, _) => (0.0045, 0.78),
    };
    let mut pixels = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    // Accumulate four pigment samples per roughness texel in the same pass.
    // At the cut line use the mean of the portrait pore map. A uniform beard
    // finish would show a sharp highlight boundary even where pigment fades.
    const SIDE: i32 = SIZE / 2;
    let mut finish = finish.map(|(skin_roughness, stubble)| {
        let bare = (0.95 * skin_roughness * 255.).round() as u8;
        let gain = (0.84 - skin_roughness) * stubble * (0.95 * 255. / 4.);
        (vec![[255, bare, 0, 255]; (SIDE * SIDE) as usize], gain)
    });
    for y in 0..SIZE {
        for x in 0..SIZE {
            let point = FacialGroom::chart_point(
                (Vec2::new(x as f32, y as f32) + Vec2::splat(0.5)) / SIZE as f32,
            );
            let depth = -groom.field(point);
            if depth <= 0. {
                pixels.extend(colours[0]);
                pixels.push(255);
                continue;
            }
            // Vary whisker direction from the centre of the chin toward the cheeks.
            let row = y + phase.y;
            let col = x + (y as f32 * (point.x / 0.035).clamp(-1., 1.) * 0.32) as i32 + phase.x;
            let fibre =
                roots[(row.rem_euclid(SIZE) * SIZE + col.rem_euclid(SIZE)) as usize] as f32 / 255.;
            let coverage = if let Some((map, gain)) = &mut finish {
                // Shorter strands between clumps break up isolated dark spots.
                // Use the session's follicle tile at a second scale. Both
                // scales are integrated into the same opaque colour mip chain.
                let i = (row * 2 + phase.x).rem_euclid(SIZE) * SIZE
                    + (col * 2 + phase.y).rem_euclid(SIZE);
                let fine = roots[i as usize] as f32 / 255.;
                let strands = 0.51 * fibre + 0.49 * fine;
                let outer = smooth((point.x.abs() - 0.026) / 0.015);
                let feather = fade + outer * (0.0025 + 0.003 * (1. - fine));
                let strength = growth(point, taper, tuft, thinning);
                let amount =
                    smooth(depth / feather) * strength * (density + (1. - density) * strands);
                let g = &mut map[((y / 2) * SIDE + x / 2) as usize][1];
                *g = g.saturating_add((*gain * (1.5 * amount).min(1.)).round() as u8);
                amount
            } else {
                smooth(depth / fade) * (density + (1. - density) * fibre)
            };
            pixels.extend(colours[(coverage * 255.).round() as usize]);
            pixels.push(255);
        }
    }
    if let Some((skin, line)) = contour {
        seam::feather(
            &mut pixels,
            skin,
            line,
            groom.style == FacialHairStyle::Stubble,
        );
    }
    let pigment = clamped(pixels, SIZE as u32, MapType::Color);
    let roughness = finish.map(|(map, _)| {
        clamped(
            bytemuck::allocation::cast_vec(map),
            SIDE as u32,
            MapType::Data,
        )
    });
    (pigment, roughness)
}

fn clamped(bytes: Vec<u8>, side: u32, kind: MapType) -> Image {
    let mut image = mip_image(bytes, side, kind);
    if let ImageSampler::Descriptor(s) = &mut image.sampler {
        s.address_mode_u = ImageAddressMode::ClampToEdge;
        s.address_mode_v = ImageAddressMode::ClampToEdge;
    }
    image
}
pub(in crate::scene::procedural_indoor::materials) fn install(
    scene: &IndoorManifest,
    images: &mut impl AssetStore<Image>,
    skin: &BTreeMap<usize, super::complexion::SkinMaps>,
    lines: &GroomLines,
) -> BTreeMap<usize, GroomMaps> {
    scene
        .humans
        .iter()
        .filter_map(|h| {
            let a = h.appearance.as_ref()?;
            let g = a.face.groom.filter(|_| a.face.stubble > 0.)?;
            let contour = lines
                .beards
                .get(&h.id)
                .and_then(|edge| Some((images.get(&skin.get(&h.id)?.color)?, edge.as_ref())));
            let (color, roughness) = chart(
                h.seed,
                g,
                h.material_color(HumanSurface::Skin),
                h.material_color(HumanSurface::FacialHair),
                h.portrait().map(|_| (a.skin_roughness, a.face.stubble)),
                contour,
            );
            Some((
                h.id,
                GroomMaps {
                    color: images.add(color),
                    roughness: roughness.map(|map| images.add(map)),
                },
            ))
        })
        .collect()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shared_follicles_make_an_opaque_prefiltered_chart_with_a_skin_toned_border() {
        let roots = follicles();
        assert!(std::ptr::eq(roots, follicles()) && roots.iter().any(|&v| v > 160));
        use crate::scene::procedural_indoor::humans::appearance::Appearance;
        let (seed, a) = (0..200)
            .map(|seed| (seed, Appearance::sample(seed)))
            .find(|(_, a)| {
                a.face
                    .groom
                    .is_some_and(|g| g.style == FacialHairStyle::Stubble)
            })
            .unwrap();
        let skin_color = a.color(HumanSurface::Skin).unwrap();
        let (image, roughness) = chart(
            seed,
            a.face.groom.unwrap(),
            skin_color,
            a.color(HumanSurface::FacialHair).unwrap(),
            Some((a.skin_roughness, a.face.stubble)),
            None,
        );
        let roughness = roughness.unwrap();
        assert_eq!(roughness.texture_descriptor.mip_level_count, 7);
        let finish = roughness.data.as_ref().unwrap();
        assert_eq!(finish.len(), 21_844);
        let bare = (a.skin_roughness * 0.95 * 255.).round() as u8;
        assert_eq!(finish[..4], [255, bare, 0, 255]);
        assert!(finish.as_chunks::<4>().0.iter().any(|p| p[1] > bare + 3));
        assert!(chart(
            seed,
            a.face.groom.unwrap(),
            skin_color,
            a.color(HumanSurface::FacialHair).unwrap(),
            None,
            None
        )
        .1
        .is_none());
        assert_eq!(image.texture_descriptor.mip_level_count, 8);
        let pixels = image.data.as_ref().unwrap();
        let skin = skin_color.to_srgba();
        let edge = [skin.red, skin.green, skin.blue].map(|c| (255. * c * 0.985).round() as u8);
        assert_eq!(pixels[..3], edge);
        assert!(pixels.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
        let texels = &pixels[..(SIZE * SIZE * 4) as usize];
        let distinct = texels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| &p[..3])
            .collect::<std::collections::BTreeSet<_>>();
        assert!(distinct.len() > 12);
    }

    #[test]
    #[ignore = "matched uncached human pigment map timing"]
    fn benchmark_fitted_pigment_maps() {
        use crate::scene::procedural_indoor::humans::appearance::Appearance;
        let set: Vec<_> = (0..200)
            .map(|seed| (seed, Appearance::sample(seed)))
            .filter(|(_, a)| a.face.groom.is_some())
            .take(24)
            .collect();
        let mut rates = Vec::new();
        let mut bytes = 0;
        for rep in 0..8 {
            let start = std::time::Instant::now();
            for (seed, a) in &set {
                let (img, roughness) = chart(
                    *seed,
                    a.face.groom.unwrap(),
                    a.color(HumanSurface::Skin).unwrap(),
                    a.color(HumanSurface::FacialHair).unwrap(),
                    Some((a.skin_roughness, a.face.stubble)),
                    None,
                );
                bytes = std::hint::black_box(img).data.unwrap().len()
                    + std::hint::black_box(roughness).unwrap().data.unwrap().len();
            }
            if rep > 0 {
                rates.push(start.elapsed().as_secs_f64() * 1000. / set.len() as f64);
            }
        }
        rates.sort_by(f64::total_cmp);
        println!("fitted pigment with linear-light mips: {rates:?} ms/groomed actor, {bytes} bytes/actor, zero per frame");
    }
}
