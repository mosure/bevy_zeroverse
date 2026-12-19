//! Furnishings can share a textile or hide without all being the same
//! hue. One small collection per interior, one dye per existing stock
//! slot. No additional materials, image bakes or mesh batches.
use super::{stream, Color, Rng, Surface};
use bevy::color::Hsla;

pub(super) struct Dyes {
    turn: f32,
    accent: f32,
    strength: f32,
}

impl Dyes {
    pub(super) fn sample(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"DyeHouse"));
        let sign = if r.random_bool(0.5) { 1. } else { -1. };
        let offset = if r.random_bool(0.71) {
            r.random_range(116.0..211.)
        } else {
            r.random_range(51.0..100.)
        };
        Self {
            turn: sign * r.random_range(17.0..55.),
            accent: sign * offset,
            // Some rooms still use all the same shade from one supplier.
            strength: if r.random_bool(0.22) {
                0.
            } else {
                r.random_range(0.39..0.94)
            },
        }
    }

    pub(super) fn shade(
        &self,
        seed: u64,
        surface: Surface,
        index: usize,
        base: Color,
        original: Color,
    ) -> Color {
        if self.strength == 0.
            || !matches!(
                surface,
                Surface::Fabric | Surface::FabricAlt | Surface::Leather
            )
        {
            return original;
        }
        let mut r = stream(
            seed,
            u64::from_le_bytes(*b"DyeSwatc") ^ ((index as u64) << 16) ^ surface as u64,
        );
        let leather = surface == Surface::Leather;
        if r.random::<f32>() > self.strength * if leather { 0.67 } else { 1. } {
            return original;
        }
        let cloth = Hsla::from(base);
        let delta = r.random_range(-14.0..14.);
        let (h, s, l) = if leather && r.random_bool(0.78) {
            // Antique saddle, cognac and russet through darker oxblood.
            (
                r.random_range(-14.0..39.),
                r.random_range(0.27..0.63),
                r.random_range(0.18..0.49),
            )
        } else if r.random_bool(0.21) {
            // Linen, charcoal, stone and oat tones beside stronger solids.
            let h = if r.random_bool(0.64) {
                r.random_range(24.0..53.)
            } else {
                cloth.hue
            };
            (h, r.random_range(0.018..0.166), r.random_range(0.23..0.81))
        } else {
            let offset = if r.random_bool(if surface == Surface::FabricAlt {
                0.59
            } else {
                0.36
            }) {
                self.accent
            } else {
                self.turn * r.random_range(-0.8..1.25)
            };
            let strength = r.random_range(0.38..0.79);
            // Keep some tonal relation to the underlying room palette.
            let light = 0.25 * cloth.lightness + 0.75 * r.random_range(0.32..0.64);
            (cloth.hue + offset + delta, strength, light)
        };
        Color::hsl(h.rem_euclid(360.), s, l)
    }
}

#[test]
fn textile_lots_mix_related_accents_and_uniform_suites_without_recoloring_other_parts() {
    let mut tonal = 0;
    let mut split = 0;
    let mut dark = 0;
    let mut rich = 0;
    for seed in 0..384 {
        let dyes = Dyes::sample(seed);
        let p = super::program::PaletteProgram::sample(seed);
        let cloth = Color::hsl(p.hue, p.furnishing_saturation, p.furnishing_lightness);
        let mut strong = false;
        let mut quiet = true;
        for index in 0..super::COUNT {
            let sample = |s| dyes.shade(seed, s, index, cloth, cloth);
            assert_eq!(sample(Surface::Wood), cloth);
            assert_eq!(sample(Surface::Metal), cloth);
            for s in [Surface::Fabric, Surface::FabricAlt, Surface::Leather] {
                let tint = sample(s);
                assert_eq!(tint, Dyes::sample(seed).shade(seed, s, index, cloth, cloth));
                let color = Hsla::from(tint);
                assert!(color.hue.is_finite() && (0.1..0.83).contains(&color.lightness));
                if s != Surface::Fabric {
                    continue;
                }
                let d = (color.hue - p.hue).to_radians().cos();
                quiet &= tint == cloth;
                strong |= d < 0. && color.saturation > 0.36;
                dark += usize::from(color.lightness < 0.3);
                rich += usize::from(color.saturation > 0.6);
            }
        }
        split += usize::from(strong);
        tonal += usize::from(quiet);
    }
    eprintln!("384 textile suites, {split} with contrasting hues, {tonal} uniform, {dark} dark and {rich} bright swatches");
    assert!((80..285).contains(&split));
    assert!((44..150).contains(&tonal));
    assert!(rich > 200 && dark > 220);
}
