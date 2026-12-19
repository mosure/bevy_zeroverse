//! Stock for a single weave at a venue. Narrow stripes resolve as thread
//! counts across a filter footprint, including where the repeat wraps.
use super::*;

#[derive(Clone, Copy, Debug)]
struct DyeLot {
    ground: Vec3,
    ink: Vec3,
    width: Vec2,
    piping: f32,
    period: Vec2,
    chevrons: f32,
    contrast: f32,
    rough: f32,
    relief: f32,
    salt: u64,
}

impl DyeLot {
    fn sample(seed: u64, weave: LinenWeave) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"loomCuts") ^ weave.slot() as u64);
        // Warm flax, cooler greys and chalk whites. Keep the stripe thread
        // darker even in a subdued tonal setting.
        let tone = r.random_range(-1.0_f32..1.0);
        let pale = r.random_range(0.72..0.94);
        let fibre = Vec3::new(0.039 * tone, 0., -0.058 * tone);
        let white = (Vec3::splat(pale) + fibre).min(Vec3::splat(0.955));
        let shades = [
            Vec3::new(0.52, 0.15, 0.19),
            Vec3::new(0.70, 0.34, 0.20),
            Vec3::new(0.74, 0.52, 0.22),
            Vec3::new(0.43, 0.49, 0.30),
            Vec3::new(0.16, 0.38, 0.30),
            Vec3::new(0.14, 0.37, 0.43),
            Vec3::new(0.15, 0.26, 0.43),
            Vec3::new(0.30, 0.38, 0.58),
            Vec3::new(0.44, 0.28, 0.42),
            Vec3::new(0.52, 0.37, 0.29),
            Vec3::new(0.26, 0.27, 0.29),
            Vec3::new(0.36, 0.35, 0.31),
        ];
        let color = shades[r.random_range(0..shades.len())] * r.random_range(0.77..1.06);
        let ground = white.lerp(color, r.random_range(0.0..0.10));
        let ink = color.lerp(
            ground,
            if r.random_bool(0.26) {
                r.random_range(0.47..0.76)
            } else {
                r.random_range(0.0..0.30)
            },
        );
        let pitch = match weave {
            LinenWeave::Plain => r.random_range(0.008..0.022),
            LinenWeave::Herringbone => r.random_range(0.017..0.049),
            LinenWeave::AwningStripe | LinenWeave::BistroCheck => r.random_range(0.028..0.145),
        };
        let period = Vec2::new(pitch, pitch * r.random_range(0.80..1.25));
        let width = r.random_range(0.16..0.61);
        let cross = if r.random_bool(0.56) {
            width
        } else {
            r.random_range(0.10..0.51)
        };
        let piping = if r.random_bool(0.52) {
            r.random_range(0.03..0.075)
        } else {
            0.
        };
        let (ground, ink) = if r.random_bool(0.32) {
            (ink, ground)
        } else {
            (ground, ink)
        };
        Self {
            ground,
            ink,
            width: Vec2::new(width, cross),
            piping,
            period,
            chevrons: r.random_range(2..=5) as f32,
            contrast: r.random_range(0.034..0.084),
            rough: r.random_range(0.74..0.92),
            // Keep thread slopes visible on broad checks after quantization.
            // Bound the peak relief even at the largest weave repeat.
            relief: (pitch * r.random_range(0.0021_f32..0.0038)).clamp(0.000018, 0.00032),
            salt: r.random(),
        }
    }

    fn yarn(&self, t: f32, width: f32) -> f32 {
        let distance = (t - 0.5).abs();
        let band = |d: f32| (d * 32. + 0.5).clamp(0., 1.);
        let main = band(width * 0.5 - distance);
        if self.piping == 0. {
            return main;
        }
        // Two fine stripes beyond the main band. Both edges stay
        // inside the repeat even at the widest combination.
        let centre = width * 0.5 + 0.054 + self.piping * 0.5;
        let pin = band(self.piping * 0.5 - (distance - centre).abs());
        main + pin * 0.69
    }

    fn maps(self, weave: LinenWeave, reverse: bool) -> TextureMaps {
        let (ground, ink) = if reverse {
            (self.ink, self.ground)
        } else {
            (self.ground, self.ink)
        };
        sheet::metric_maps::<32>(self.period, |uv| {
            let warp = (TAU * 8. * uv.x).cos();
            let crossing = warp * (TAU * 8. * uv.y).cos();
            let slub = periodic_noise(uv.x, uv.y, 5, 3, self.salt) - 0.5;
            let mut rib = 0.;
            let pigment = match weave {
                LinenWeave::Plain => ground,
                LinenWeave::Herringbone => {
                    rib = (TAU * self.chevrons * ((2. * uv.x - 1.).abs() + uv.y)).cos();
                    ground.lerp(ink, self.contrast * (1. + rib))
                }
                LinenWeave::AwningStripe => ground.lerp(ink, 0.93 * self.yarn(uv.x, self.width.x)),
                LinenWeave::BistroCheck => {
                    let x = self.yarn(uv.x, self.width.x);
                    let y = self.yarn(uv.y, self.width.y);
                    ground.lerp(ink, 0.48 * (x + y))
                }
            };
            (
                pigment * (1. + 0.017 * crossing + 0.026 * slub),
                self.relief * (0.69 * crossing + 0.24 * warp + 0.27 * slub + 0.21 * rib),
                self.rough + 0.032 * crossing + 0.022 * slub - 0.014 * rib,
            )
        })
    }
}

pub(super) fn dyed(
    seed: u64,
    weave: LinenWeave,
    reverse: bool,
    images: &mut impl AssetStore<Image>,
) -> StandardMaterial {
    let stock = DyeLot::sample(seed, weave);
    finish(stock.maps(weave, reverse), stock.period, images)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swapping_lots_only_exchanges_pigment_on_a_shared_loom() {
        let mut pitches = [
            std::collections::BTreeSet::new(),
            std::collections::BTreeSet::new(),
        ];
        for weave in LinenWeave::ALL {
            assert!(registered_finish(Surface::Fabric, weave.slot() + 4));
            let mut palette = std::collections::BTreeSet::new();
            for seed in 0..96 {
                let dye = DyeLot::sample(seed, weave);
                assert!(dye.period.min_element() > 0.006 && dye.period.max_element() < 0.185);
                assert!(dye.ground.distance(dye.ink) > 0.035);
                if weave as usize >= 2 {
                    pitches[weave as usize - 2].insert((dye.period.x * 1000.).round() as i32);
                }
                palette.insert((dye.ink * 255.).as_ivec3().to_array());
                let (a, n, r) = dye.maps(weave, false);
                let slopes = n
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|v| [v[0].abs_diff(128), v[1].abs_diff(128)]);
                let max = slopes.max().unwrap();
                assert!((4..=24).contains(&max), "{weave:?}, {seed}, {max}");
                if seed < 8 {
                    let (other, n2, r2) = dye.maps(weave, true);
                    assert_ne!(a, other);
                    assert_eq!((n, r), (n2, r2));
                    assert_eq!(a, DyeLot::sample(seed, weave).maps(weave, false).0);
                    assert!(a
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .chain(other.as_chunks::<4>().0.iter())
                        .all(|rgba| rgba[3] == 255
                            && rgba[..3].iter().all(|v| (12..=254).contains(v))));
                }
            }
            assert!(palette.len() > 90);
        }
        assert!(pitches.iter().all(|p| p.len() > 45));
    }
}
