//! A mixture of pigmented and pale fibres. The Anny anchor shifts the odds,
//! never the choice of cut or the colour of pigmented hair.
use super::{stream, Color, Deserialize, Mix, Rng, Serialize};

/// Keep the existing appearance and brow draws. In particular the decision
/// to lighten the hair must never select a different face or outfit.
pub(super) fn base_pigment(rng: &mut impl Rng, pigment: &mut impl Rng) -> ([f32; 3], f32) {
    let darkness = rng.random_range(0.045..0.56);
    let hair = if rng.random_bool(0.08) {
        [darkness; 3]
    } else {
        let green = darkness * rng.random_range(0.50..0.86);
        [darkness, green, green * rng.random_range(0.45..0.78)]
    };
    let hair = if pigment.random::<f32>() < 0.31 {
        let copper = pigment.random::<f32>().powi(2);
        let light = pigment.random_range(0.42..0.89);
        [
            light,
            light * (0.84 - 0.39 * copper),
            light * (0.62 - 0.39 * copper),
        ]
    } else {
        hair
    };
    (hair, pigment.random_range(0.52..0.93))
}

/// Tone the pigmented fibres before the mixture with silver hair. Include
/// cool charcoal, ash, mushroom brown and less saturated sandy highlights
/// alongside the original warmer brunettes, flax and copper.
pub(super) fn tone([r, g, b]: [f32; 3], rng: &mut impl Rng) -> [f32; 3] {
    let mix = match rng.random_range(0..100) {
        0..=16 => rng.random_range(1.02..1.23),
        17..=58 => rng.random_range(0.48..0.97),
        59..=82 => rng.random_range(0.12..0.48),
        _ => return [r, g, b],
    };
    // Retain most of the value contrast. A small independent undertone
    // separates ashy from beige shades even at the neutral end of the range.
    let neutral = 0.58 * r + 0.36 * g + 0.06 * b;
    let shift = rng.random_range(-0.05..0.04) * neutral;
    [
        r + (neutral - r) * mix,
        g + (neutral - g) * mix + shift * 0.34,
        b + (neutral - b) * mix - shift,
    ]
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SilverHair {
    /// Pale fibre albedo in sRGB.
    pub tint: [f32; 3],
    pub brow_share: f32,
    /// Extra pale fibres at the sides of a short cut, in scalp chart space.
    pub temples: f32,
}

impl SilverHair {
    pub(super) fn sample(seed: u64, age: f64) -> (f32, Option<Self>) {
        // An adult shape interpolation parameter, not a chronological age.
        // Keep both precocious silver and fully pigmented hair at either end.
        let a = ((age - 0.67) / 0.33).clamp(0., 1.);
        let mut r = stream(seed, u64::from_le_bytes(*b"HairSalt"));
        if !r.random_bool(0.095 + 0.55 * a * a) {
            return (0., None);
        }
        let t = r.random::<f32>();
        let grey = 0.045 + t * (0.42 + 0.36 * t) + a as f32 * 0.15;
        let light = r.random_range(0.62..0.83);
        let warmth = r.random_range(-0.028..0.048);
        (
            grey,
            Some(Self {
                tint: [light + warmth * 0.75, light, light - warmth],
                brow_share: r.random_range(0.24..0.77),
                temples: r.random_range(0.0..0.83),
            }),
        )
    }

    pub(crate) fn valid(self) -> bool {
        self.tint.into_iter().all(|v| (0.0..=1.).contains(&v))
            && (0.0..=1.).contains(&self.brow_share)
            && (0.0..=1.).contains(&self.temples)
    }

    pub(crate) fn fraction(grey: f32) -> f32 {
        // Sparse pale fibres are partly occluded by surrounding dark hair.
        grey * (0.45 + 0.55 * grey)
    }

    pub(super) fn mix(self, dark: [f32; 3], grey: f32) -> [f32; 3] {
        if grey == 0. {
            return dark;
        }
        let linear = |[r, g, b]: [f32; 3]| Color::srgb(r, g, b).to_linear();
        let pigment = linear(dark).mix(&linear(self.tint), Self::fraction(grey));
        let c = Color::from(pigment).to_srgba();
        [c.red, c.green, c.blue]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::humans::{
        appearance::Appearance, morphology::BodyProgram, HumanOutfit, HumanSurface,
    };

    #[test]
    fn hair_can_be_cool_muted_or_warm_at_each_value_without_reselecting_the_wearer() {
        let mut counts = [[[0_u32; 3]; 3]; 2];
        for seed in 0..4096 {
            let mut body = stream(seed, 46);
            let _ = super::super::wardrobe::base_dyes(&mut body);
            let mut pigment = stream(seed, 0x48414952544f4e45);
            let (base, brow) = base_pigment(&mut body, &mut pigment);
            let toned = tone(base, &mut pigment);
            if seed < 64 {
                let p = Appearance::sample_dressed(seed, HumanOutfit::Knitwear);
                assert_eq!(p.hair, toned);
                assert_eq!(p.brow_value, Some(brow));
                assert_eq!(p.melanin, body.random_range(0.0..1.0));
                assert_eq!(
                    p.hair,
                    Appearance::sample_dressed(seed, HumanOutfit::Polo).hair
                );
            }
            for (i, colour @ [r, _, b]) in [base, toned].into_iter().enumerate() {
                assert!(colour.iter().all(|v| (0.0..=1.).contains(v)));
                let value = usize::from(r >= 0.24) + usize::from(r >= 0.54);
                let warmth = usize::from(b < r * 1.02) + usize::from(b < r * 0.60);
                counts[i][value][warmth] += 1;
            }
        }
        println!("4096 hair colours by value and relative blue/red channel, cool, muted, warm {counts:?}");
        for [cool, _, _] in counts[0] {
            assert_eq!(cool, 0);
        }
        for [cool, muted, warm] in counts[1] {
            assert!(cool > 30 && muted > 200 && warm > 65, "{counts:?}");
        }
    }

    #[test]
    fn pigmentation_is_diverse_at_both_ends_of_the_adult_range() {
        let mut stats = [[0; 4]; 4];
        let mut warmth = [0; 2];
        for seed in 0..8192 {
            let age = BodyProgram::sample(seed).age;
            let (grey, silver) = SilverHair::sample(seed, age);
            let bin = &mut stats[(((age - 0.67) / 0.33 * 4.) as usize).min(3)];
            bin[0] += 1;
            if let Some(s) = silver {
                assert!(s.valid() && (0.04..=1.).contains(&grey));
                bin[1] += 1;
                bin[2] += usize::from(grey < 0.32);
                bin[3] += usize::from(grey > 0.65);
                warmth[usize::from(s.tint[0] > s.tint[2])] += 1;
            } else {
                assert_eq!(grey, 0.);
            }
            if seed < 256 {
                let a = Appearance::sample(seed);
                let b = Appearance::sample_dressed(seed, HumanOutfit::Blazer);
                assert_eq!((a.hair_grey, a.silver_hair), (grey, silver));
                assert_eq!((b.hair_grey, b.silver_hair), (grey, silver));
                for group in [
                    HumanSurface::Hair,
                    HumanSurface::Brow,
                    HumanSurface::FacialHair,
                ] {
                    assert_eq!(a.color(group), b.color(group));
                }
            }
        }
        println!("Adult shape quartiles [total, grey, light admixture, mostly silver] {stats:?}, cool/warm {warmth:?}");
        let rate = stats.map(|[n, grey, some, mostly]| {
            assert!(n - grey > 520 && some > 25 && mostly > 10);
            grey as f32 / n as f32
        });
        assert!((0.065..0.18).contains(&rate[0]));
        assert!((0.43..0.64).contains(&rate[3]));
        assert!(rate.windows(2).all(|w| w[0] < w[1]));
        assert!(warmth.iter().all(|&n| n > 500));
    }

    #[test]
    fn worn_hair_uses_pale_fibres_and_retains_legacy_tint_on_replay() {
        let mut a = (0..128)
            .map(Appearance::sample)
            .find(|a| a.silver_hair.is_some())
            .unwrap();
        let mut s = a.silver_hair.unwrap();
        a.hair = [0.10, 0.085, 0.060];
        a.hair_grey = 0.48;
        let c = |a: &Appearance, surface| a.color(surface).unwrap().to_srgba().green;
        let hair = c(&a, HumanSurface::Hair);
        assert!(hair > c(&a, HumanSurface::Brow) && hair < s.tint[1]);
        let mut data = serde_json::to_value(&a).unwrap();
        data.as_object_mut().unwrap().remove("silver_hair");
        let legacy: Appearance = serde_json::from_value(data.clone()).unwrap();
        assert_eq!(serde_json::to_value(&legacy).unwrap(), data);
        assert_eq!(
            c(&legacy, HumanSurface::Hair),
            a.hair[1] * (1. - 0.65 * a.hair_grey) + 0.56 * a.hair_grey
        );
        s.temples = f32::NAN;
        assert!(!s.valid());
    }
}
