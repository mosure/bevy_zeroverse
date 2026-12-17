//! Sample a dye family separately from the garment cut, then dress the
//! layers together. Store the actual sRGB dyes in the existing appearance
//! fields so replay needs no palette index or additional texture.
use super::{stream, Color, HumanOutfit, Rng};

type Dye = [f32; 3];

/// Keep the exact draws on the original appearance stream. The random
/// clothing decisions below cannot shift body, face, hair or weave samples.
pub(super) fn base_dyes(rng: &mut impl Rng) -> [Dye; 2] {
    let mut color = |light_lo, light_hi| {
        let c = Color::hsl(
            rng.random_range(0.0..360.0),
            rng.random_range(0.04..0.45),
            rng.random_range(light_lo..light_hi),
        )
        .to_srgba();
        [c.red, c.green, c.blue]
    };
    let top = color(0.13, 0.79);
    let mut trousers = color(0.07, 0.48);
    // Most trousers are neutral/dark; retain a smaller chromatic component.
    if rng.random_bool(0.80) {
        let n = rng.random_range(0.06..0.36);
        let warmth = rng.random_range(-0.08..0.14);
        trousers = [n * (1.0 + warmth), n, n * (1.0 - warmth)];
    }
    [top, trousers]
}

fn dye(hue: f32, saturation: f32, lightness: f32) -> Dye {
    let c = Color::hsl(hue, saturation, lightness).to_srgba();
    [c.red, c.green, c.blue]
}

fn pale(r: &mut impl Rng) -> Dye {
    // A washed shirt, a warm unbleached knit or a nearly neutral white.
    let hue = match r.random_range(0..5) {
        0 | 1 => r.random_range(29.0..57.),
        2 => r.random_range(198.0..228.),
        _ => r.random_range(0.0..360.),
    };
    dye(
        hue,
        r.random_range(0.035..0.43),
        r.random_range(0.795..0.945),
    )
}

fn suiting(r: &mut impl Rng) -> Dye {
    let (hue, saturation) = match r.random_range(0..6) {
        0 | 1 => (r.random_range(202.0..232.), r.random_range(0.15..0.47)),
        2 => (r.random_range(18.0..52.), r.random_range(0.08..0.31)),
        _ => (r.random_range(0.0..360.), r.random_range(0.015..0.105)),
    };
    let light = r.random_range(0.09..0.52);
    dye(hue, saturation, light)
}

pub(super) fn coordinate(
    seed: u64,
    outfit: HumanOutfit,
    [mut top, mut bottom]: [Dye; 2],
    shirt: &mut Dye,
) -> ([Dye; 2], bool) {
    let mut r = stream(seed, u64::from_le_bytes(*b"Wardrobe"));
    // Gentle cut-specific priors, with a substantial uncoordinated tail.
    // Every cut can still occur with both dark and light layers.
    let (chalk, tailored) = match outfit {
        HumanOutfit::Shirt => (30, 8),
        HumanOutfit::Blazer => (6, 42),
        HumanOutfit::Cardigan | HumanOutfit::Knitwear => (13, 21),
        HumanOutfit::Tee | HumanOutfit::Polo => (18, 12),
    };
    let family = r.random_range(0..100);
    let suit = family >= chalk && family < chalk + tailored;
    if family < chalk {
        top = pale(&mut r);
    } else if suit {
        top = suiting(&mut r);
    } else if family >= 90 {
        // Keep some strong, saturated dyes in addition to faded pastels.
        top = dye(
            r.random_range(0.0..360.),
            r.random_range(0.49..0.74),
            r.random_range(0.18..0.55),
        );
    }
    let same_fabric = suit && outfit == HumanOutfit::Blazer && r.random_bool(0.56);
    if same_fabric {
        let shade = r.random_range(0.93..1.08);
        bottom = top.map(|x| x * shade);
    } else {
        bottom = match r.random_range(0..100) {
            // Stone through olive khaki, indigo through washed denim and
            // light linen. Keep the pale neutrals away from peach without
            // tying the choice of clothing to the wearer's complexion.
            0..=15 => dye(
                r.random_range(37.0..66.),
                r.random_range(0.07..0.31),
                r.random_range(0.36..0.79),
            ),
            16..=34 => dye(
                r.random_range(198.0..232.),
                r.random_range(0.14..0.46),
                r.random_range(0.155..0.68),
            ),
            // Keep warm linen and cool stone distinct even under amber
            // lighting. The full range of pastel dyes is still used for tops.
            35..=39 => dye(
                if r.random_bool(0.46) {
                    r.random_range(44.0..64.)
                } else {
                    r.random_range(175.0..243.)
                },
                r.random_range(0.065..0.29),
                r.random_range(0.785..0.925),
            ),
            40..=49 => suiting(&mut r),
            _ => bottom,
        };
    }
    if outfit.open_front() && r.random_bool(if suit { 0.70 } else { 0.33 }) {
        *shirt = if family < chalk {
            suiting(&mut r)
        } else {
            pale(&mut r)
        };
    }
    ([top, bottom], same_fabric)
}

#[cfg(test)]
mod tests {
    use super::super::Appearance;
    use super::*;
    use bevy::prelude::Vec3;

    fn lightness(c: Dye) -> f32 {
        let rgb = Vec3::from(c);
        (rgb.max_element() + rgb.min_element()) * 0.5
    }

    #[test]
    fn full_value_range_and_mixed_layer_combinations_replay_for_each_cut() {
        use HumanOutfit::*;
        let mut before = [0; 2];
        let mut after = [0; 2];
        let mut matches = [0; 6];
        for (i, outfit) in [Shirt, Knitwear, Blazer, Tee, Polo, Cardigan]
            .into_iter()
            .enumerate()
        {
            let mut combinations = [0; 4];
            let mut dark = [0; 2];
            let mut bright = [0; 2];
            let mut independent = 0;
            for seed in 0..1024 {
                let base = base_dyes(&mut stream(seed, 46));
                let mut inner = [0.5; 3];
                let (dressed, same_fabric) = coordinate(seed, outfit, base, &mut inner);
                assert!(dressed
                    .iter()
                    .flatten()
                    .chain(&inner)
                    .all(|x| (0.0..=1.0).contains(x)));
                if seed < 16 || same_fabric {
                    use super::super::HumanSurface::{Shirt as Lining, Top, Trousers};
                    let a = Appearance::sample_dressed(seed, outfit);
                    assert_eq!([a.top, a.trousers], dressed);
                    if same_fabric {
                        assert_eq!(outfit, Blazer);
                        assert_eq!(a.layers.as_ref().unwrap().solid_dyes, Some([true; 2]));
                        assert_eq!(a.cloth_grain(Top), a.cloth_grain(Trousers));
                        assert_eq!(a.yarn_lustre(Top), a.yarn_lustre(Trousers));
                        assert_ne!(a.cloth_grain(Top), a.cloth_grain(Lining));
                    }
                    if inner != [0.5; 3] {
                        assert_eq!(a.layers.unwrap().shirt, inner);
                    }
                }
                for (j, limit) in [0.8, 0.5].into_iter().enumerate() {
                    before[j] += usize::from(lightness(base[j]) > limit);
                    after[j] += usize::from(lightness(dressed[j]) > limit);
                    bright[j] += usize::from(lightness(dressed[j]) > limit);
                    dark[j] += usize::from(lightness(dressed[j]) < 0.2);
                }
                independent += usize::from(dressed == base);
                let [t, b] = dressed.map(lightness);
                combinations[usize::from(t > 0.45) + 2 * usize::from(b > 0.45)] += 1;
                let delta = Vec3::from(dressed[0]) - Vec3::from(dressed[1]);
                matches[i] += usize::from(delta.abs().max_element() < 0.045);
            }
            println!("{outfit:?}: dark {dark:?}, light {bright:?}, top/bottom value pairs {combinations:?}, both dyes independently drawn {independent}");
            assert!(dark.into_iter().all(|n| n > 38));
            assert!(bright.into_iter().all(|n| n > 32 && n < 400));
            assert!(combinations.into_iter().all(|n| n > 26));
            assert!(independent > 155);
        }
        println!("6144 paired outfits. Tops > 80% and bottoms > 50% HSL lightness: {before:?} to {after:?}, coordinated by cut {matches:?}");
        assert_eq!(before, [0; 2]);
        assert!((125..365).contains(&matches[2]));
        assert!(matches[2] > 3 * matches[0]);
    }
}
