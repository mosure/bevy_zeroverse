//! Seeded, mipmapped fibre arcs used by the coiled grooms in a room. A smooth
//! local rotation bends fibres through a lock; colour, relief and gloss follow
//! that same path. The finite kernel is periodic across both atlas boundaries.
use super::*;
use rand::Rng;
mod turns;

const SIZE: usize = 128;
const CELLS: i32 = 4;

struct Whorl {
    offset: Vec2,
    turn: Vec2,
    radius_sq: f32,
}

struct Fibres {
    locks: [Whorl; (CELLS * CELLS) as usize],
    broad: field::PreparedPeriodic,
    fine: field::PreparedPeriodic,
    pigment: field::PreparedPeriodic,
    period: f32,
}
impl Fibres {
    fn new(seed: u64) -> Self {
        let mut r = crate::scene::procedural_indoor::layout::stream(seed, 0x434f_494c_4649_4252);
        let locks = std::array::from_fn(|_| {
            let angle = r.random_range(0.95..2.48) * if r.random_bool(0.5) { 1. } else { -1. };
            Whorl {
                offset: Vec2::new(r.random_range(0.24..0.76), r.random_range(0.24..0.76)),
                turn: Vec2::from_angle(angle) - Vec2::X,
                radius_sq: r.random_range(0.54..0.90),
            }
        });
        let mut budget = 4096;
        Self {
            locks,
            broad: field::PreparedPeriodic::new(
                [r.random_range(24..39), 7],
                r.random(),
                &mut budget,
            ),
            fine: field::PreparedPeriodic::new(
                [r.random_range(48..78), 13],
                r.random(),
                &mut budget,
            ),
            pigment: field::PreparedPeriodic::new([8, 7], r.random(), &mut budget),
            period: r.random_range(0.047..0.071),
        }
    }

    fn strand(&self, uv: Vec2) -> (f32, f32) {
        let p = uv * CELLS as f32;
        let base = p.floor().as_ivec2();
        let mut warped = uv;
        for y in base.y - 1..=base.y + 1 {
            for x in base.x - 1..=base.x + 1 {
                let whorl =
                    &self.locks[(x.rem_euclid(CELLS) + CELLS * y.rem_euclid(CELLS)) as usize];
                let d = p - Vec2::new(x as f32, y as f32) - whorl.offset;
                let weight = 1. - d.length_squared() / whorl.radius_sq;
                if weight > 0. {
                    warped += whorl.turn.rotate(d) * (weight * weight / CELLS as f32);
                }
            }
        }
        let broad = self.broad.sample(warped.x, warped.y);
        let fine = self.fine.sample(warped.x + 0.008 * (broad - 0.5), warped.y);
        let pigment = self.pigment.sample(warped.x, warped.y);
        (0.66 * broad + 0.34 * fine, pigment)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in super::super) enum Turns {
    Original,
    Layered,
}

/// One colour, normal and packed map for the entire room. Keep the
/// archived atlas when a room includes an earlier cut with those UVs.
pub(in super::super) fn worn_turns(
    people: &[crate::scene::procedural_indoor::humans::IndoorHuman],
) -> Option<Turns> {
    let mut selected = None;
    for h in people {
        if h.worn_curl_groups().is_some() {
            if h.portrait_detail().is_none() {
                return Some(Turns::Original);
            }
            selected = Some(Turns::Layered);
        }
    }
    selected
}

pub(in super::super) fn templates(
    seed: u64,
    original: bool,
    defined: Option<Turns>,
    straight: &Handle<StandardMaterial>,
    images: &mut impl AssetStore<Image>,
    materials: &mut impl AssetStore<StandardMaterial>,
) -> [Handle<StandardMaterial>; 2] {
    let groups = if defined.is_some() {
        material(seed, defined, images, materials)
    } else {
        straight.clone()
    };
    let legacy = if original {
        material(seed, None, images, materials)
    } else {
        groups.clone()
    };
    [legacy, groups]
}

fn material(
    seed: u64,
    detail: Option<Turns>,
    images: &mut impl AssetStore<Image>,
    materials: &mut impl AssetStore<StandardMaterial>,
) -> Handle<StandardMaterial> {
    let f = Fibres::new(seed);
    let defined_turns = detail.is_some();
    let turns = defined_turns.then(|| turns::heights(seed));
    let mut samples = Vec::with_capacity(SIZE * SIZE);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let (bundle, pigment) = f.strand(Vec2::new(x as f32, y as f32) / SIZE as f32);
            let bundle = turns
                .as_ref()
                .map_or(bundle, |turns| 0.40 * bundle + 0.60 * turns[y * SIZE + x]);
            samples.push((bundle, pigment));
        }
    }
    let mut maps: [Vec<u8>; 3] = std::array::from_fn(|_| Vec::with_capacity(SIZE * SIZE * 4));
    // The resolved clumps already displace the scalp. The tangent map models
    // submillimetre fibre relief within that volume.
    let fibre_height_m = if defined_turns { 0.00046 } else { 0.00016 };
    let slope = fibre_height_m * SIZE as f32 / (2. * f.period);
    let byte = |n: f32| (255. * n.clamp(0., 1.)).round() as u8;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let (bundle, pigment) = samples[y * SIZE + x];
            let value = |x: usize, y: usize| samples[y * SIZE + x].0;
            let dx = value((x + 1) % SIZE, y) - value((x + SIZE - 1) % SIZE, y);
            let dy = value(x, (y + 1) % SIZE) - value(x, (y + SIZE - 1) % SIZE);
            let contrast = if defined_turns { 0.57 } else { 0.39 };
            // Use the same periodic height field as the normal map.
            // Nearby turns screen some incident light in the valleys.
            // Keep exposed crests bright and retain the effect through
            // the mip chain without a second texture lookup.
            let recess = if detail == Some(Turns::Layered) {
                let across = value((x + 3) % SIZE, y) + value((x + SIZE - 3) % SIZE, y);
                let along = value(x, (y + 3) % SIZE) + value(x, (y + SIZE - 3) % SIZE);
                let rim = (0.25 * (across + along) - bundle).max(0.);
                // Fine crossing fibres break up bright, continuous arcs.
                // Sample the same tile at a diagonal. Integer coefficients
                // give exact repeats on both axes and require no extra map.
                let crossing = value((x + y + 31) % SIZE, (SIZE + x - y + 11) % SIZE);
                let exposed = bundle + 0.48 * (crossing - 0.28);
                (0.46 - 0.78 * exposed + 1.25 * rim).clamp(0., 1.)
            } else {
                0.
            };
            let shade = 0.87 + contrast * (bundle - 0.5) + 0.24 * (pigment - 0.5);
            let tone = byte(shade * (1. - 0.38 * recess));
            maps[0].extend([tone, tone, tone, 255]);
            maps[1].extend(filter::encode(
                Vec3::new(-dx * slope, -dy * slope, 1.).normalize(),
            ));
            maps[2].extend([
                byte(0.88 + 0.12 * bundle - 0.17 * recess),
                byte(0.80 + 0.16 * (1. - bundle) + 0.03 * pigment + 0.048 * recess),
                0,
                255,
            ]);
        }
    }
    let [color, normal, packed] = maps;
    let [normal, packed] = if defined_turns {
        // Carry unresolved curl directions into GGX roughness as the groom recedes.
        filter::relief_images(normal, packed, SIZE as u32)
    } else {
        [
            mip_image(normal, SIZE as u32, MapType::Normal),
            mip_image(packed, SIZE as u32, MapType::Data),
        ]
    };
    let packed = images.add(packed);
    materials.add(StandardMaterial {
        base_color_texture: Some(images.add(mip_image(color, SIZE as u32, MapType::Color))),
        normal_map_texture: Some(images.add(normal)),
        metallic_roughness_texture: Some(packed.clone()),
        occlusion_texture: Some(packed),
        uv_transform: bevy::math::Affine2::from_scale(Vec2::splat(f.period.recip())),
        anisotropy_rotation: std::f32::consts::FRAC_PI_2,
        ..default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "matched CPU generation of the room-shared fibre atlases"]
    fn benchmark_coiled_fibre_templates() {
        let mut times = [Vec::new(), Vec::new()];
        let mut bytes = [0; 2];
        for seed in 0..17 {
            let first = seed as usize % 2;
            for i in [first, 1 - first] {
                let mut images = Assets::<Image>::default();
                let mut materials = Assets::<StandardMaterial>::default();
                let start = std::time::Instant::now();
                let handle = material(
                    seed,
                    Some([Turns::Original, Turns::Layered][i]),
                    &mut images,
                    &mut materials,
                );
                if seed > 0 {
                    times[i].push(start.elapsed().as_secs_f64() * 1000.);
                }
                bytes[i] = images
                    .iter()
                    .map(|(_, im)| im.data.as_ref().unwrap().len())
                    .sum::<usize>();
                assert!(materials.contains(&handle));
            }
        }
        assert_eq!(bytes, [262140; 2]);
        for t in &mut times {
            t.sort_by(f64::total_cmp);
        }
        println!("shared curly fibre atlas ms (16 seeds), original turns {:.3}, layered turns {:.3}; mipmapped bytes {bytes:?}",(times[0][7]+times[0][8])*0.5,(times[1][7]+times[1][8])*0.5);
    }

    #[test]
    fn allocate_only_the_worn_fibre_maps_and_filter_curved_relief_to_one_texel() {
        for (original, defined) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut images = Assets::<Image>::default();
            let mut materials = Assets::<StandardMaterial>::default();
            let straight = materials.add(StandardMaterial::default());
            let [old, new] = templates(
                81,
                original,
                defined.then_some(Turns::Layered),
                &straight,
                &mut images,
                &mut materials,
            );
            assert_eq!(
                images.len(),
                3 * (usize::from(original) + usize::from(defined))
            );
            assert_eq!(new == straight, !defined);
            assert_eq!(old == new, !original);
            if !defined {
                continue;
            }
            let m = materials.get(&new).unwrap();
            let data = |h: &Option<Handle<Image>>| {
                images
                    .get(h.as_ref().unwrap())
                    .unwrap()
                    .data
                    .as_ref()
                    .unwrap()
            };
            let normals = data(&m.normal_map_texture);
            let base = &normals[..SIZE * SIZE * 4];
            let slope =
                |p: &[u8]| (Vec2::new(p[0] as f32, p[1] as f32) / 127.5 - Vec2::ONE).length();
            let tilted = base
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|&p| slope(p) > 0.12)
                .count();
            assert!(tilted > SIZE * SIZE / 20, "{tilted} tilted normals");
            assert!(slope(&normals[normals.len() - 4..]) < 0.02);
            let orm = data(&m.metallic_roughness_texture);
            let mean_roughness4 = orm[..SIZE * SIZE * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| (p[1] as f32 / 255.).powi(4))
                .sum::<f32>()
                / (SIZE * SIZE) as f32;
            assert!((orm[orm.len() - 3] as f32 / 255.).powi(4) > mean_roughness4);
            for p in orm.as_chunks::<4>().0 {
                assert!(p[1] > 195 && p[2] == 0 && p[3] == 255);
            }
            if original {
                assert_ne!(
                    data(&m.base_color_texture),
                    data(&materials.get(&old).unwrap().base_color_texture)
                );
            }
        }
        let heights = turns::heights(22);
        assert_eq!(heights, turns::heights(22));
        assert_ne!(heights, turns::heights(23));
    }

    #[test]
    fn the_shared_atlas_keeps_archived_cut_appearance_in_a_mixed_room() {
        use crate::scene::procedural_indoor::{
            humans::hair::HairStyle,
            layout::{IndoorLayout, IndoorManifest},
        };
        let mut scene =
            IndoorManifest::generate_with_humans(549, IndoorLayout::Coworking, 0.52, 0, 1.)
                .unwrap();
        let mut current = scene.humans.pop().unwrap();
        current.set_hairstyle(HairStyle::Afro);
        assert_eq!(
            worn_turns(std::slice::from_ref(&current)),
            Some(Turns::Layered)
        );
        let mut archived = current.clone();
        archived
            .appearance
            .as_mut()
            .unwrap()
            .face
            .portrait
            .as_mut()
            .unwrap()
            .detail = None;
        let mut people = [archived, current];
        assert_eq!(worn_turns(&people), Some(Turns::Original));
        people.reverse();
        assert_eq!(worn_turns(&people), Some(Turns::Original));
        for person in &mut people {
            person.set_hairstyle(HairStyle::Buzz);
        }
        assert_eq!(worn_turns(&people), None);
    }

    #[test]
    fn recesses_follow_fibre_height_without_changing_the_normal_or_allocating_more_maps() {
        let mut counts = [0; 3];
        for seed in 0..8 {
            let mut images = Assets::<Image>::default();
            let mut materials = Assets::<StandardMaterial>::default();
            let [prior, layered] = [Turns::Original, Turns::Layered]
                .map(|kind| material(seed, Some(kind), &mut images, &mut materials));
            assert_eq!(images.len(), 6);
            let [old, new] = [&prior, &layered].map(|key| materials.get(key).unwrap());
            assert_eq!(old.uv_transform, new.uv_transform);
            assert_eq!(new.occlusion_texture, new.metallic_roughness_texture);
            let bytes = |h: &Option<Handle<Image>>| {
                images
                    .get(h.as_ref().unwrap())
                    .unwrap()
                    .data
                    .as_deref()
                    .unwrap()
            };
            assert_eq!(
                bytes(&old.normal_map_texture),
                bytes(&new.normal_map_texture)
            );
            let base = SIZE * SIZE * 4;
            let [a, b, c, d] = [
                &old.base_color_texture,
                &new.base_color_texture,
                &old.occlusion_texture,
                &new.occlusion_texture,
            ]
            .map(bytes);
            assert_eq!(a.len(), b.len());
            for i in (0..base).step_by(4) {
                assert!(a[i] >= b[i] && c[i] >= d[i] && c[i + 1] <= d[i + 1]);
                counts[0] += 1;
                counts[1] += usize::from(a[i] == b[i]);
                counts[2] += usize::from(a[i] - b[i] > 14 && c[i] - d[i] > 5);
            }
        }
        println!("Shared fibre samples [all, exposed, screened] {counts:?}");
        assert!(counts[1] > counts[0] / 40 && counts[2] > counts[0] / 5);
    }

    #[test]
    fn fibres_wrap_and_mips_remain_dielectric_and_normalized() {
        let mut stock = std::collections::BTreeSet::new();
        for seed in 10..18 {
            let f = Fibres::new(seed);
            let mut lo = 1_f32;
            let mut hi = 0_f32;
            for i in 0..173 {
                let uv = Vec2::new(i as f32 / 127. - 0.27, i as f32 / 91. - 0.72);
                let (v, p) = f.strand(uv);
                lo = lo.min(v);
                hi = hi.max(v);
                for shift in [Vec2::X, Vec2::Y, Vec2::new(-1., 2.)] {
                    let (w, q) = f.strand(uv + shift);
                    assert!((v - w).abs() < 0.0001 && (p - q).abs() < 0.0001);
                }
            }
            assert!(hi - lo > 0.4);
            stock.insert(f.strand(Vec2::new(0.21, 0.48)).0.to_bits());
        }
        assert_eq!(stock.len(), 8);
        let mut images = Assets::<Image>::default();
        let mut materials = Assets::<StandardMaterial>::default();
        let handle = material(81, None, &mut images, &mut materials);
        let m = materials.get(&handle).unwrap();
        for handle in [
            &m.base_color_texture,
            &m.normal_map_texture,
            &m.metallic_roughness_texture,
        ] {
            let im = images.get(handle.as_ref().unwrap()).unwrap();
            assert_eq!(im.texture_descriptor.mip_level_count, 8);
        }
        let orm = images.get(m.occlusion_texture.as_ref().unwrap()).unwrap();
        for p in orm.data.as_ref().unwrap().as_chunks::<4>().0 {
            assert!(p[0] > 210 && p[1] > 195 && p[2] == 0 && p[3] == 255);
        }
        let normal = images.get(m.normal_map_texture.as_ref().unwrap()).unwrap();
        for p in normal.data.as_ref().unwrap().as_chunks::<4>().0 {
            let n = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32) / 127.5 - Vec3::ONE;
            assert!((n.length() - 1.).abs() < 0.012);
        }
    }
}
