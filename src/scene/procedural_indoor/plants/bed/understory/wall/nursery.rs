//! Related plantings form drifts across boxes. Allow juvenile and mature
//! growth in the same run and let established plants spill onto the tier below.
use super::*;

pub(super) fn accent(r: &mut impl Rng, collection: Collection) -> &'static str {
    use exterior::orchard::*;
    let palette = match collection {
        Collection::Woodland => [SAGE, LIME, CLARET, COPPER, "plant"],
        Collection::Tropical => [CLARET, LIME, LIME, SAGE, "plant"],
        Collection::DryGarden => [SAGE, SAGE, CLARET, COPPER, GOLD],
    };
    palette[r.random_range(0..palette.len())]
}

pub(super) struct Stock {
    seed: u64,
    phase: f32,
    wave: f32,
    drift: f32,
    growth: f32,
    gap: f32,
    habits: [Habit; 2],
    flowers: bool,
    accent: &'static str,
    runner_rate: f32,
}

impl Stock {
    pub(super) fn sample(seed: u64, collection: Collection, flowers: bool) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"NurseryW"));
        let mature = r.random_bool(0.66);
        Self {
            seed,
            phase: r.random_range(-PI..PI),
            wave: r.random_range(1.45..4.8),
            drift: r.random_range(-3.4..3.4),
            growth: if mature {
                r.random_range(0.70..1.)
            } else {
                r.random_range(0.18..0.67)
            },
            gap: r.random_range(0.175..0.36),
            habits: [
                Habit::sample(collection, &mut r),
                Habit::sample(collection, &mut r),
            ],
            flowers,
            accent: accent(&mut r, collection),
            runner_rate: match collection {
                Collection::DryGarden => 0.,
                Collection::Tropical => r.random_range(0.32..0.91),
                Collection::Woodland => r.random_range(0.01..0.52),
            },
        }
    }

    pub(super) fn plant(&self, row: &mut Row, headroom: f32, boxes: usize, index: usize) {
        let mut r = stream(self.seed, u64::from_le_bytes(*b"WallVine") + index as u64);
        let (lo, hi) = (row.min_m, row.max_m);
        // Bound detail over the whole installation even for ten separate
        // boxes. It is the size of a planting, not the number of supports,
        // that determines the number of crowns.
        let width = hi.x - lo.x;
        let count = ((width / self.gap) * r.random_range(0.80..1.15)).round() as usize;
        let count = count.clamp(2, (44 / boxes).min(13));
        let step = width / count as f32;
        row.plants.reserve(count);
        for i in 0..count {
            let x = lo.x + (i as f32 + r.random_range(0.23..0.77)) * step;
            let margin = (x - lo.x).min(hi.x - x);
            let z = hi.z - (hi.z - lo.z) * r.random_range(0.26..0.48);
            let band = (self.phase + x * self.wave + hi.y * self.drift).sin();
            let color = band + r.random_range(-0.4..0.4) > 0.38;
            let habit = self.habits[usize::from(color)];
            let vigor = (self.growth + 0.22 * band + r.random_range(-0.28..0.28)).clamp(0.07, 1.);
            let root = Vec3::new(x, hi.y - SOIL_RECESS_M, z);
            let rise = headroom * (0.44 + 0.56 * vigor);
            let spread_m = (step * (0.66 + 0.83 * vigor)).min(0.41).min(margin * 0.93);
            let reach = ((z - lo.z) * 0.89).min(spread_m);
            let cluster = Cluster {
                root,
                rise,
                reach,
                seed: r.random(),
                inflorescence: self.flowers
                    && !matches!(habit, Habit::Sedge)
                    && r.random_bool(0.49),
            };
            let rate = self.runner_rate * (0.55 + 0.45 * vigor);
            let trail_m = if lo.y > 0.17 && spread_m > 0.109 && r.random_bool(f64::from(rate)) {
                ((headroom + hi.y - lo.y) * r.random_range(0.47..1.85) * (0.64 + 0.36 * vigor))
                    .clamp(0.14, 0.85)
                    .min(root.y - 0.025)
            } else {
                0.
            };
            row.plants.push(Plant {
                cluster,
                habit,
                spread_m,
                fullness: 1.05 + 0.90 * vigor,
                trail_m,
                leaf_label: if color { self.accent } else { "plant" },
            });
        }
    }
}
