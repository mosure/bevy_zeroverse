//! Draw a reusable vessel from the heel to the shoulder. The maximum
//! diameter stays inside its assigned cabinet, desk or bag compartment.
use super::*;

pub(super) const VERSION: u32 = 506;

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub(super) struct Wall {
    // Radii are fractions of the largest body radius. Heights are fractions
    // of the straight run, above the heel and below the shoulder.
    lower: f32,
    upper: f32,
    pub(super) slope: f32,
    sole: f32,
    section: Section,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
enum Section {
    Drawn,
    CupHolder { step: f32, rise: f32 },
    Flared { land: f32, collar: f32 },
    Barrel { widest: f32 },
}

impl Wall {
    /// Retain the pinched sporting grip on a minority of products. A wide
    /// insulated flask more often steps in to fit a vehicle cup holder.
    pub(super) fn sample(seed: u64, radius: f32) -> Option<Self> {
        let mut rng = stream(seed, u64::from_le_bytes(*b"SideDie2"));
        let die = rng.random_range(0..100);
        let wide = ((radius - 0.030) / 0.014).clamp(0., 1.);
        let (lower, upper, section) = match die {
            0..=19 => return None,
            20..=35 => (
                rng.random_range(0.75..0.945),
                rng.random_range(0.83..0.965),
                Section::Barrel {
                    widest: rng.random_range(0.20..0.79),
                },
            ),
            _ if die < 45 + (18. * wide) as u32 => {
                let step = rng.random_range(0.17..0.59);
                let rise = rng.random_range(0.063..0.30);
                // A narrow base of roughly 54–72 mm where the blank
                // permits. Avoid forcing every wide bottle to one ratio.
                let slim = (0.027 / radius).clamp(0.73, 0.865);
                let broad = (0.036 / radius).clamp(0.81, 0.928);
                let lower = rng.random_range(slim..broad);
                (lower, 1., Section::CupHolder { step, rise })
            }
            _ => match rng.random_range(0..10) {
                0..=2 => (1., 1., Section::Drawn),
                3..=5 => {
                    // A tall travel cup opens over a longer distance than
                    // the foot on a flask. Keep short cylindrical lands at
                    // both ends for the heel and the shoulder pressing.
                    let land = rng.random_range(0.06..0.40);
                    let collar = rng.random_range(0.62..0.91);
                    (
                        rng.random_range(0.72..0.94),
                        1.,
                        Section::Flared { land, collar },
                    )
                }
                _ if rng.random_bool(0.46) => (1., rng.random_range(0.84..0.965), Section::Drawn),
                _ => (rng.random_range(0.76..0.96), 1., Section::Drawn),
            },
        };
        Some(Self {
            lower,
            upper,
            section,
            slope: rng.random_range(0.36..3.5),
            sole: rng.random_range(0.83..0.96),
        })
    }

    pub(super) fn foot(self) -> f32 {
        // The support ring must sit outside the hollow under the floor.
        (self.lower * self.sole).max(0.67)
    }

    pub(super) fn ratio(self) -> f32 {
        self.upper / self.lower
    }

    /// Return the last radius so that the shoulder shares its rim exactly.
    pub(super) fn append(self, path: &mut Vec<(f32, f32)>, r: f32, heel: f32, end: f32) -> f32 {
        // Roll the heel into the wall, limiting the bend by its radial
        // thickness. A tall thermos can still sit on a short steel foot.
        let foot = self.foot();
        let fillet = self.lower - foot;
        let heel = heel.min(r * (fillet * 1.65).max(0.08));
        path.push((r * (foot + 0.71 * fillet), 0.29 * heel));
        let mut emit = |t: f32, width: f32| path.push((r * width, heel + t * (end - heel)));
        emit(0., self.lower);
        match self.section {
            Section::Drawn => {
                // Keep the heel and shoulder normals local to their bends.
                for t in [0.05, 0.94] {
                    emit(t, self.lower + t * (self.upper - self.lower));
                }
            }
            Section::CupHolder { step, rise } => {
                for (t, amount) in [(0., 0.), (0.22, 0.10), (0.78, 0.90), (1., 1.)] {
                    emit(
                        step + rise * t,
                        self.lower + (self.upper - self.lower) * amount,
                    );
                }
                emit(0.95, self.upper);
            }
            Section::Flared { land, collar } => {
                let span = self.upper - self.lower;
                let rise = collar - land;
                emit(land, self.lower);
                emit(land + rise * 0.17, self.lower + 0.078 * span);
                emit(collar - rise * 0.17, self.upper - 0.078 * span);
                emit(collar, self.upper);
            }
            Section::Barrel { widest } => {
                for t in [0.18_f32, 0.52, 1.] {
                    emit(t * widest, 1. - (1. - self.lower) * (1. - t).powi(2));
                }
                for t in [0.48, 0.82] {
                    emit(widest + (1. - widest) * t, 1. - (1. - self.upper) * t * t);
                }
            }
        }
        r * self.upper
    }
}

#[cfg(test)]
mod tests;
