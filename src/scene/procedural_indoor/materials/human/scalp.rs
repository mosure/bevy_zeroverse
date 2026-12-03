//! Opaque fibre coverage on a short cut. The pigment transition and the
//! cut edge use the same field in rest space, including under animation.
use super::*;
use crate::scene::procedural_indoor::humans::{hair::ScalpCoverage, HumanSurface, IndoorHuman};
use std::collections::BTreeMap;

const SIZE: usize = 128;

fn chart(person: &IndoorHuman, cut: ScalpCoverage) -> Image {
    let pigment = |surface| {
        let c = person.material_color(surface).to_linear();
        Vec3::new(c.red, c.green, c.blue)
    };
    let skin = pigment(HumanSurface::Skin) * 0.968;
    let hair = pigment(HumanSurface::Hair);
    let mut budget = 16 * 1024;
    let fibres = field::PreparedPeriodic::new([89, 21], person.seed ^ 0x7c49, &mut budget);
    let bundles = field::PreparedPeriodic::new([41, 9], person.seed ^ 0x491f, &mut budget);
    let flow = field::PreparedPeriodic::new([9, 7], person.seed ^ 0xc358, &mut budget);
    let mut transfer = super::super::mip_transfer::ColorTransfer::new();
    let mut bytes = Vec::with_capacity(SIZE * SIZE * 4);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let uv = (Vec2::new(x as f32, y as f32) + 0.5) / SIZE as f32;
            let p = ScalpCoverage::point(uv);
            let coverage = cut.density(cut.distance(p));
            let base = if coverage > 0. {
                let direction = flow.sample(uv.x, uv.y) - 0.5;
                let across = uv.x + 0.19 * uv.y * p.x + 0.044 * direction;
                let grain = fibres.sample(across, uv.y) - 0.5;
                let bundle = bundles.sample(across, uv.y) - 0.5;
                // Aggregate short locks with visible skin between sparse
                // bundles. Dense hair retains a directional root-to-tip tone.
                let amount = (coverage + (2.3 * grain + 1.3 * bundle) * coverage * (1. - coverage))
                    .clamp(0., 1.);
                skin.lerp(hair * (0.90 + 0.73 * grain + 0.52 * bundle), amount)
            } else {
                skin
            };
            bytes.extend(base.to_array().map(|v| transfer.encode(v.clamp(0., 1.))));
            bytes.push(255);
        }
    }
    let mut image = mip_image(bytes, SIZE as u32, MapType::Color);
    if let ImageSampler::Descriptor(s) = &mut image.sampler {
        s.address_mode_u = ImageAddressMode::ClampToEdge;
        s.address_mode_v = ImageAddressMode::ClampToEdge;
    }
    image
}

pub(super) fn install(
    scene: &IndoorManifest,
    images: &mut impl AssetStore<Image>,
) -> BTreeMap<usize, Handle<Image>> {
    scene
        .humans
        .iter()
        .filter_map(|person| {
            let cut = person.worn_scalp_coverage()?;
            Some((person.id, images.add(chart(person, cut))))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{humans::hair::HairStyle, layout::IndoorLayout};

    #[test]
    #[ignore = "CPU cost of the added pigment chart on naturally sampled wearers"]
    fn benchmark_worn_scalp_charts() {
        let mut people = Vec::new();
        for seed in 550..590 {
            let room =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Coworking, 0.52, 0, 1.)
                    .unwrap();
            people.extend(
                room.humans
                    .into_iter()
                    .filter_map(|h| Some((h.worn_scalp_coverage()?, h)))
                    .take(8 - people.len()),
            );
            if people.len() == 8 {
                break;
            }
        }
        assert_eq!(people.len(), 8);
        let mut times = Vec::new();
        for rep in 0..8 {
            let start = std::time::Instant::now();
            for (cut, h) in &people {
                std::hint::black_box(chart(h, *cut));
            }
            if rep > 0 {
                times.push(start.elapsed().as_secs_f64() * 1000. / people.len() as f64);
            }
        }
        times.sort_by(f64::total_cmp);
        println!("8 wearers, 7 timed batches, median opaque pigment chart including mips {:.2} ms/person", times[3]);
    }

    #[test]
    fn only_worn_cuts_receive_an_opaque_prefiltered_wearer_specific_chart() {
        let mut room =
            IndoorManifest::generate_with_humans(543, IndoorLayout::Coworking, 0.52, 0, 1.)
                .unwrap();
        room.humans.truncate(3);
        assert_eq!(room.humans.len(), 3);
        let cut = ScalpCoverage {
            front_depth: 0.,
            temple_width: 0.72,
            forelock: 0.12,
            crown_radius: 0.44,
            crown_aspect: 0.98,
            crown_center: [0.02, 0.20],
            feather: 0.15,
        };
        for (i, h) in room.humans.iter_mut().enumerate() {
            h.hairstyle = if i == 2 {
                HairStyle::Bald
            } else {
                HairStyle::Buzz
            } as u8;
            h.appearance.as_mut().unwrap().hair_program.coverage = (i != 1).then_some(cut);
        }
        let mut images = Assets::<Image>::default();
        let maps = install(&room, &mut images);
        let h = &room.humans[0];
        assert_eq!(images.len(), 1);
        let im = images.get(&maps[&h.id]).unwrap();
        assert_eq!(im.texture_descriptor.mip_level_count, 8);
        let bytes = im.data.as_ref().unwrap();
        assert_eq!(bytes.len(), 87380);
        assert!(bytes.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
        let center = Vec2::from_array(cut.crown_center);
        let take = |delta: f32| {
            let xy = (ScalpCoverage::uv(center + Vec2::X * delta) * SIZE as f32).as_uvec2();
            let n = (xy.y as usize * SIZE + xy.x as usize) * 4;
            Vec3::new(
                f32::from(bytes[n]),
                f32::from(bytes[n + 1]),
                f32::from(bytes[n + 2]),
            )
        };
        let skin = take(0.);
        let full = take(cut.crown_radius + cut.feather);
        let mid = take(cut.crown_radius);
        let skin_rgb = h.material_color(HumanSurface::Skin).to_srgba();
        assert!(
            (skin - Vec3::new(skin_rgb.red, skin_rgb.green, skin_rgb.blue) * 255.)
                .abs()
                .max_element()
                <= 5.
        );
        assert!(mid.distance(skin) > 2. && mid.distance(full) > 2.);
        assert_eq!(*bytes, chart(h, cut).data.unwrap());
        let mut other = h.clone();
        other.appearance.as_mut().unwrap().melanin = 1. - h.appearance.as_ref().unwrap().melanin;
        assert_ne!(*bytes, chart(&other, cut).data.unwrap());
        println!(
            "opaque scalp chart {} bytes; sparse/transition/dense sRGB8 {skin} {mid} {full}",
            bytes.len()
        );
    }
}
