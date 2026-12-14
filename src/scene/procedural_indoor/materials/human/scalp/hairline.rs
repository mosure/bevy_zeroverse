//! The side guard can end halfway up a dark texel, even when the shell
//! finishes perfectly flush against skin. Soften only the outermost few
//! millimetres of the cut, along the edge actually clipped on this skull.
use super::{ClipperTaper, Vec2, SIZE};

pub(super) fn feather(line: &[[Vec2; 2]], taper: ClipperTaper) -> Vec<u8> {
    // About 2 mm per texel near the temples. A close fade blends farther
    // inward. A fuller guard keeps a more sharply cut outline.
    let width = 3.12 - 2.4 * taper.edge_fraction;
    let mut mask = vec![255; SIZE * SIZE];
    for segment in line {
        let [a, b] = segment.map(|point| point * (SIZE as f32) - 0.5);
        let v = b - a;
        let inv = v.length_squared().max(1e-12).recip();
        let lo = (a.min(b) - width).ceil().max(Vec2::ZERO).as_uvec2();
        let hi = (a.max(b) + width)
            .floor()
            .min(Vec2::splat((SIZE - 1) as f32))
            .as_uvec2();
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let p = Vec2::new(x as f32, y as f32) - a;
                let delta = p - v * (p.dot(v) * inv).clamp(0., 1.);
                let t = (delta.length() / width).min(1.);
                let w = 0.11 + 0.89 * t * t * (3. - 2. * t);
                let texel = &mut mask[y as usize * SIZE + x as usize];
                *texel = (*texel).min((255. * w).round() as u8);
            }
        }
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::scene::procedural_indoor::{
        humans::{build_human, hair::ClipperLines},
        layout::IndoorLayout,
    };

    fn linear(c: Color) -> Vec3 {
        let c = c.to_linear();
        Vec3::new(c.red, c.green, c.blue)
    }

    // The material sampler decodes the four sRGB texels before interpolation.
    fn sample(bytes: &[u8], uv: Vec2) -> Vec3 {
        let p = (uv * SIZE as f32 - 0.5).clamp(Vec2::ZERO, Vec2::splat((SIZE - 1) as f32));
        let [x, y] = p.as_uvec2().to_array();
        let texel = |u: u32, v: u32| {
            let offset =
                (v.min(SIZE as u32 - 1) as usize * SIZE + u.min(SIZE as u32 - 1) as usize) * 4;
            linear(Color::srgb_u8(
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
            ))
        };
        let rem = p.fract();
        texel(x, y)
            .lerp(texel(x + 1, y), rem.x)
            .lerp(texel(x, y + 1).lerp(texel(x + 1, y + 1), rem.x), rem.y)
    }

    #[test]
    fn fitted_taper_reaches_skin_only_at_its_own_outline() {
        measure(1);
    }

    #[test]
    #[ignore = "multi-room short cuts, fitted scalp outlines and opaque mip replay"]
    fn clipper_hairline_census() {
        measure(10);
    }

    fn measure(rooms: u64) {
        let mut total = [0.; 2];
        let mut length = 0.;
        let mut wearers = 0;
        let mut pixels = 0;
        let mut segments = 0;
        for seed in 543..543 + rooms {
            let mut scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Coworking, 0.52, 0, 1.)
                    .unwrap();
            let mut lines = ClipperLines::new();
            for h in &mut scene.humans {
                if seed == 543 || h.id.is_multiple_of(2) {
                    h.set_hairstyle(HairStyle::Buzz);
                }
                if h.worn_clipper().is_some() {
                    let body = build_human(h);
                    let line = body.groom_binding.clipper_line.unwrap();
                    assert!(!line.is_empty());
                    lines.insert(h.id, line);
                }
            }
            let mut staged = Assets::<Image>::default();
            let mut standalone = Assets::<Image>::default();
            let fitted = install(&scene, &mut staged, Some(&lines));
            let replay = install(&scene, &mut standalone, None);
            for h in &scene.humans {
                let Some(line) = lines.get(&h.id) else {
                    continue;
                };
                let prior = chart(h, h.worn_scalp_coverage(), h.worn_clipper());
                let before = prior.data.as_deref().unwrap();
                let after = staged.get(&fitted[&h.id]).unwrap().data.as_deref().unwrap();
                assert_eq!(before.len(), after.len());
                assert_eq!(
                    after,
                    standalone
                        .get(&replay[&h.id])
                        .unwrap()
                        .data
                        .as_deref()
                        .unwrap()
                );
                let n = before
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(after.as_chunks::<4>().0)
                    .take(SIZE * SIZE)
                    .filter(|(a, b)| a != b)
                    .count();
                assert!(n > 0 && n < SIZE * SIZE / 5);
                for row in SIZE / 2 - 6..SIZE / 2 + 6 {
                    let i = (row * SIZE + SIZE / 2 - 6) * 4;
                    assert_eq!(&before[i..i + 48], &after[i..i + 48]);
                }
                let skin = linear(h.material_color(HumanSurface::Skin)) * 0.968;
                for &[a, b] in line.iter() {
                    assert!(a.is_finite() && b.is_finite());
                    let w = a.distance(b);
                    let p = a.midpoint(b);
                    length += w;
                    for (sum, image) in total.iter_mut().zip([before, after]) {
                        *sum += w * sample(image, p).distance(skin);
                    }
                }
                pixels += n;
                segments += line.len();
                wearers += 1;
            }
        }
        println!("clipper outline {wearers} wearers {segments} segments {pixels} adjusted texels, mean linear RGB contrast at contour {:?}",total.map(|v|v/length));
        assert!(wearers >= 3 && total[0] > 0. && total[1] < 0.45 * total[0]);
    }
}
