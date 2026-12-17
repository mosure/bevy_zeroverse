//! Opaque fibre coverage on a short cut. The pigment transition and the
//! cut edge use the same field in rest space, including under animation.
use super::*;
use crate::scene::procedural_indoor::humans::{
    appearance::SilverHair,
    hair::{ClipperTaper, CombedPart, HairStyle, ScalpCoverage},
    HumanSurface, IndoorHuman,
};
use std::collections::BTreeMap;

const SIZE: usize = 128;

#[cfg(test)]
fn chart(person: &IndoorHuman, cut: Option<ScalpCoverage>, taper: Option<ClipperTaper>) -> Image {
    fitted_chart(person, cut, taper, &[])
}

mod hairline;

fn fitted_chart(
    person: &IndoorHuman,
    cut: Option<ScalpCoverage>,
    taper: Option<ClipperTaper>,
    line: &[[Vec2; 2]],
) -> Image {
    let boundary = taper
        .filter(|_| !line.is_empty())
        .map(|t| hairline::feather(line, t));
    let pigment = |color: Color| {
        let c = color.to_linear();
        Vec3::new(c.red, c.green, c.blue)
    };
    let skin = pigment(person.material_color(HumanSurface::Skin)) * 0.968;
    let buzz = taper.and_then(|_| {
        let a = person.appearance.as_ref()?;
        (person.hairstyle == HairStyle::Buzz as u8).then_some((
            a.hair_program.scalp_cut?.buzz_coverage(),
            pigment(a.color(HumanSurface::Hair)?),
        ))
    });
    // For a buzz, start with the actual hair pigment. The fallback material
    // colour already includes scalp show-through and would apply it twice.
    let (max_coverage, hair) =
        buzz.unwrap_or_else(|| (1., pigment(person.material_color(HumanSurface::Hair))));
    // Vary the share of pale fibres in the existing pigment chart. Skin and
    // cut coverage remain independent, including completely bald texels.
    let silver = person.appearance.as_ref().and_then(|a| {
        let mix = a.silver_hair?;
        let g = SilverHair::fraction(a.hair_grey);
        if !(0. < g && g < 1.) {
            return None;
        }
        let linear = |[r, g, b]: [f32; 3]| pigment(Color::srgb(r, g, b));
        let delta = linear(mix.tint) - linear(a.hair);
        Some((delta * g.min(1. - g), mix.temples))
    });
    let mut budget = 16 * 1024;
    let part = taper.and_then(|_| CombedPart::for_taper(person));
    let comb = buzz.is_none().then(|| {
        // Longer locks above a taper. Keep the two scales independent
        // and vary their length without allocating another texture.
        let [fine, locks, flow] = if part.is_some() {
            [[81, 10], [36, 5], [8, 4]]
        } else {
            [[89, 21], [41, 9], [9, 7]]
        };
        (
            field::PreparedPeriodic::new(fine, person.seed ^ 0x7c49, &mut budget),
            field::PreparedPeriodic::new(locks, person.seed ^ 0x491f, &mut budget),
            field::PreparedPeriodic::new(flow, person.seed ^ 0xc358, &mut budget),
        )
    });
    let mut transfer = super::super::mip_transfer::ColorTransfer::new();
    let mut bytes = Vec::with_capacity(SIZE * SIZE * 4);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let uv = (Vec2::new(x as f32, y as f32) + 0.5) / SIZE as f32;
            let p = ScalpCoverage::point(uv);
            let coverage = cut.map_or(1., |c| c.density(c.distance(p)));
            let coverage = boundary.as_ref().map_or(coverage, |mask| {
                coverage * (f32::from(mask[y * SIZE + x]) / 255.)
            });
            let guard = taper.map_or(1., |t| t.guard(p));
            let roots = if taper.is_some() {
                // Sub-texel fibres aggregate into short, irregular flecks. Their
                // contribution is area averaged in the linear-light mip chain.
                super::super::hash(x as u32, y as u32, person.seed ^ 0xcb71) - 0.5
            } else {
                0.
            };
            let fibre = |cluster: f32| {
                if let Some((delta, temples)) = silver {
                    // A soft band running up from both ears. Keep the original
                    // fibre direction so silver follows the comb and taper.
                    let side = (p.x.abs() - 0.90) / 0.48;
                    let front = (p.y + 0.22) / 0.68;
                    let temple = (1. - side * side - front * front).max(0.).powi(2);
                    hair + delta * (temples * temple + 0.82 * cluster).clamp(-1., 1.)
                } else {
                    hair
                }
            };
            let base = if coverage == 0. {
                skin
            } else if let Some((fibres, bundles, flow)) = &comb {
                let direction = flow.sample(uv.x, uv.y) - 0.5;
                let (across, root_tone) = if let Some(part) = &part {
                    let (sweep, shade) = part.pigment(p);
                    (uv.x + 0.10 * uv.y * p.x + 0.023 * direction + sweep, shade)
                } else {
                    (uv.x + 0.19 * uv.y * p.x + 0.044 * direction, 1.)
                };
                let grain = fibres.sample(across, uv.y) - 0.5;
                let bundle = bundles.sample(across, uv.y) - 0.5;
                // Aggregate short locks with visible skin between sparse
                // bundles. Dense hair retains a directional root-to-tip tone.
                let occupied = coverage * guard;
                let texture = guard * (2.3 * grain + 1.3 * bundle) + (1. - guard) * 1.70 * roots;
                let amount = (occupied + texture * occupied * (1. - occupied)).clamp(0., 1.);
                let tone = if part.is_some() {
                    // Keep the fine locks visible in bright hair. Short
                    // stubble fades back to the uncombed pigment.
                    let combed = 0.95 * grain + 0.66 * bundle + 0.062 * roots;
                    (0.91 + guard * combed).max(0.23) * root_tone
                } else {
                    0.90 + 0.73 * (guard * grain) + 0.52 * (guard * bundle)
                };
                skin.lerp(fibre(guard * bundle + (1. - guard) * roots) * tone, amount)
            } else {
                let occupied = max_coverage * coverage * guard;
                let amount = occupied + 1.70 * roots * occupied * (1. - occupied);
                skin.lerp(fibre(roots), amount)
            };
            bytes.extend(base.to_array().map(|v| transfer.encode(v.clamp(0., 1.))));
            bytes.push(255);
        }
    }
    let mut image = mip_image(bytes, SIZE as u32, MapType::Color);
    if taper.is_some() {
        image.texture_descriptor.label = Some("Indoor clipper scalp pigment");
    }
    if let ImageSampler::Descriptor(s) = &mut image.sampler {
        s.address_mode_u = ImageAddressMode::ClampToEdge;
        s.address_mode_v = ImageAddressMode::ClampToEdge;
    }
    image
}

pub(super) fn install(
    scene: &IndoorManifest,
    images: &mut impl AssetStore<Image>,
    lines: &crate::scene::procedural_indoor::humans::hair::ClipperLines,
) -> BTreeMap<usize, Handle<Image>> {
    scene
        .humans
        .iter()
        .filter_map(|person| {
            let cut = person.worn_scalp_coverage();
            let taper = person.worn_clipper();
            if cut.is_none() && taper.is_none() {
                return None;
            }
            let line = lines
                .get(&person.id)
                .filter(|_| taper.is_some() && person.portrait().is_some());
            Some((
                person.id,
                images.add(fitted_chart(
                    person,
                    cut,
                    taper,
                    line.map(|l| l.as_ref()).unwrap_or_default(),
                )),
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{humans::hair::HairStyle, layout::IndoorLayout};

    #[test]
    fn clipper_only_room_binds_each_wearers_chart_without_baking_long_fibres() {
        use crate::scene::procedural_indoor::humans::person_material;
        let mut room =
            IndoorManifest::generate_with_humans(543, IndoorLayout::Coworking, 0.52, 0, 1.)
                .unwrap();
        room.humans.truncate(3);
        for (h, style) in
            room.humans
                .iter_mut()
                .zip([HairStyle::Buzz, HairStyle::Buzz, HairStyle::Bald])
        {
            h.set_hairstyle(style);
        }
        let mut images = Assets::<Image>::default();
        let mut materials = Assets::<StandardMaterial>::default();
        let set = IndoorMaterials::build_for_parts(&room, &mut images, &mut materials, []);
        assert_eq!(set.hair, set.cloth);
        assert_eq!(set.portraits.scalps.len(), 2);
        assert_ne!(
            set.portraits.scalps[&room.humans[0].id],
            set.portraits.scalps[&room.humans[1].id]
        );
        for h in &room.humans[..2] {
            let m = person_material(h, HumanSurface::Hair, &set, &materials);
            assert_eq!(
                m.base_color_texture.as_ref(),
                Some(&set.portraits.scalps[&h.id])
            );
            assert!(m.normal_map_texture.is_none() && m.metallic_roughness_texture.is_none());
            assert_eq!(m.uv_transform, bevy::math::Affine2::IDENTITY);
            assert_eq!(m.alpha_mode, AlphaMode::Opaque);
        }
    }

    #[test]
    fn local_silver_follows_both_temples_but_never_fills_the_crown_opening() {
        let mut h = IndoorManifest::generate_with_humans(543, IndoorLayout::Coworking, 0.52, 0, 1.)
            .unwrap()
            .humans
            .remove(0);
        let cut = ScalpCoverage {
            front_depth: 0.,
            temple_width: 0.72,
            forelock: 0.12,
            crown_radius: 0.55,
            crown_aspect: 1.,
            crown_center: [0., 0.],
            feather: 0.09,
            thinning: None,
        };
        for style in [HairStyle::Buzz, HairStyle::SidePart] {
            h.set_hairstyle(style);
            let a = h.appearance.as_mut().unwrap();
            a.hair = [0.131, 0.101, 0.077];
            a.hair_grey = 0.49;
            a.silver_hair = Some(SilverHair {
                tint: [0.78, 0.77, 0.75],
                brow_share: 0.53,
                temples: 0.,
            });
            let taper = h.worn_clipper();
            let uniform = chart(&h, Some(cut), taper).data.unwrap();
            h.appearance
                .as_mut()
                .unwrap()
                .silver_hair
                .as_mut()
                .unwrap()
                .temples = 0.79;
            let pixels = chart(&h, Some(cut), taper).data.unwrap();
            assert_eq!(pixels, chart(&h, Some(cut), taper).data.unwrap());
            let mut raised = [0; 2];
            for i in 0..SIZE * SIZE {
                let p = ScalpCoverage::point(
                    (Vec2::new((i % SIZE) as f32, (i / SIZE) as f32) + 0.5) / SIZE as f32,
                );
                let before = &uniform[4 * i..4 * i + 4];
                let after = &pixels[4 * i..4 * i + 4];
                if cut.density(cut.distance(p)) == 0. || p.x.abs() < 0.41 || p.y > 0.47 {
                    assert_eq!(before, after);
                }
                if after[1].saturating_sub(before[1]) > 5 {
                    raised[usize::from(p.x > 0.)] += 1;
                }
            }
            assert!(raised.into_iter().all(|n| n > 200), "{style:?} {raised:?}");
            assert!(pixels.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
        }
    }

    #[test]
    fn buzz_chart_preserves_crown_guard_and_tapers_to_the_wearers_skin() {
        let mut h = IndoorManifest::generate_with_humans(543, IndoorLayout::Coworking, 0.52, 0, 1.)
            .unwrap()
            .humans
            .remove(0);
        h.set_hairstyle(HairStyle::Buzz);
        // Separating the two measured pigments makes their area fractions
        // observable after quantization of the final sRGB8 image.
        let a = h.appearance.as_mut().unwrap();
        a.hair = [0.10, 0.07, 0.05];
        a.hair_grey = 0.;
        a.melanin = 0.30;
        let a = h.appearance.as_ref().unwrap();
        let to_rgb = |c: Color| Vec3::from_array(c.to_linear().to_f32_array_no_alpha());
        let skin = to_rgb(h.material_color(HumanSurface::Skin)) * 0.968;
        let pigment = to_rgb(a.color(HumanSurface::Hair).unwrap()) - skin;
        let crown_guard = a.hair_program.scalp_cut.unwrap().buzz_coverage();
        let taper = h.worn_clipper().unwrap();
        let im = chart(&h, None, Some(taper));
        let bytes = im.data.as_ref().unwrap();
        assert_eq!(im.texture_descriptor.mip_level_count, 8);
        assert_eq!(bytes.len(), 87380);
        assert!(bytes.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
        let fraction = |x: usize, y: usize| {
            let b = &bytes[4 * (y * SIZE + x)..];
            (to_rgb(Color::srgb_u8(b[0], b[1], b[2])) - skin).dot(pigment)
                / pigment.length_squared()
        };
        let mut counts = [0; 2];
        let mut sum = [0.; 2];
        let mut variation = [0.; 2];
        for y in 1..SIZE {
            for x in 1..SIZE {
                let p = ScalpCoverage::point((Vec2::new(x as f32, y as f32) + 0.5) / SIZE as f32);
                let near_crown = p.length() < 0.32;
                let at_nape = p.x.abs() < 0.18 && (1.20..1.26).contains(&p.y);
                if near_crown || at_nape {
                    let i = usize::from(at_nape);
                    counts[i] += 1;
                    let value = fraction(x, y);
                    sum[i] += value;
                    if near_crown {
                        variation[0] += (value - fraction(x - 1, y)).abs();
                        variation[1] += (value - fraction(x, y - 1)).abs();
                    }
                }
            }
        }
        let [crown, nape] = std::array::from_fn(|i| sum[i] / counts[i] as f32);
        assert!(
            (crown - crown_guard).abs() < 0.035,
            "{crown} vs {crown_guard}"
        );
        assert!(nape < crown * 0.58 && nape > 0.);
        // End-on fibres have fine structure in both axes, with no long comb banding.
        assert!(
            variation[0] > counts[0] as f32 * 0.04
                && (0.75..1.33).contains(&(variation[0] / variation[1]))
        );
        println!("baked linear pigment fraction crown {crown:.3}, nape {nape:.3}, requested crown {crown_guard:.3}");
        assert_eq!(*bytes, chart(&h, None, Some(taper)).data.unwrap());
    }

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
                std::hint::black_box(chart(h, Some(*cut), h.worn_clipper()));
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
            thinning: None,
        };
        for (i, h) in room.humans.iter_mut().enumerate() {
            h.hairstyle = if i == 2 {
                HairStyle::Bald
            } else {
                HairStyle::Buzz
            } as u8;
            h.appearance.as_mut().unwrap().hair_program.coverage = (i != 1).then_some(cut);
            h.appearance.as_mut().unwrap().hair_program.clipper = None;
        }
        let mut images = Assets::<Image>::default();
        let fitted = crate::scene::procedural_indoor::humans::body::palette_grooms(&room.humans);
        let maps = install(&room, &mut images, &fitted.clippers);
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
        assert_eq!(*bytes, chart(h, Some(cut), None).data.unwrap());
        let mut other = h.clone();
        other.appearance.as_mut().unwrap().melanin = 1. - h.appearance.as_ref().unwrap().melanin;
        assert_ne!(*bytes, chart(&other, Some(cut), None).data.unwrap());
        println!(
            "opaque scalp chart {} bytes; sparse/transition/dense sRGB8 {skin} {mid} {full}",
            bytes.len()
        );
    }
}
