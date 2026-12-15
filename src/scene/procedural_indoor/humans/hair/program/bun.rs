//! Construction recorded only for a worn bun. Dimensions are relative to the
//! tied bundle in the fitted head's rest frame.
use super::{stream, Deserialize, Rng, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BunShape {
    /// Number of turns of the lock before its tip tucks under the winding.
    Wound { turns: f32 },
    /// Position of the crossover as a fraction of the folded knot's span.
    Folded { crossover: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BunPattern {
    pub shape: BunShape,
    pub fullness: f32,
    /// Multiplier on the knot's width-to-height ratio before it is tilted.
    pub aspect: f32,
    pub tilt_rad: f32,
    pub reverse: bool,
}

impl BunPattern {
    pub(super) fn sample(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"BunDress"));
        let (shape, aspect, tilt_rad) = if r.random_bool(0.54) {
            (
                BunShape::Wound {
                    turns: r.random_range(1.05..1.63),
                },
                r.random_range(0.80..1.22),
                r.random_range(-std::f32::consts::PI..std::f32::consts::PI),
            )
        } else {
            (
                BunShape::Folded {
                    crossover: r.random_range(-0.18..0.23),
                },
                r.random_range(0.90..1.64),
                r.random_range(-0.94..0.94),
            )
        };
        Self {
            shape,
            fullness: r.random_range(0.75..1.07),
            aspect,
            tilt_rad,
            reverse: r.random(),
        }
    }

    pub(super) fn valid(self) -> bool {
        (0.75..=1.07).contains(&self.fullness)
            && (0.80..=1.64).contains(&self.aspect)
            && self.tilt_rad.abs() <= std::f32::consts::PI
            && match self.shape {
                BunShape::Wound { turns } => (1.05..=1.63).contains(&turns),
                BunShape::Folded { crossover } => (-0.18..=0.23).contains(&crossover),
            }
    }
}
