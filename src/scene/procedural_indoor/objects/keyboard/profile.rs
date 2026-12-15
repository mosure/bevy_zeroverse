//! A keyset shares tooling across its rows. Heights and slopes are fitted to
//! the available switch housing so compact laptops can close over their keys.
use super::*;

pub(super) const INTRODUCED: u32 = 444;

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Family {
    LowProfile,
    Uniform,
    Sculpted,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub(crate) struct Profile {
    pub(super) family: Family,
    row_relief_fraction: f32,
    row_slope: f32,
    dish_factor: f32,
    typing_trough_fraction: f32,
    space_crown_factor: f32,
    space_crest_fraction: f32,
}

impl Profile {
    pub(crate) fn sample(o: &IndoorObject, headroom: f32) -> Self {
        let mut rng = stream(o.seed, 0x4b45595f4d4f4c44);
        let family = if o.kind == ObjectKind::Laptop || headroom < 0.0035 {
            Family::LowProfile
        } else {
            match rng.random_range(0..10) {
                0..=1 => Family::LowProfile,
                2..=4 => Family::Uniform,
                _ => Family::Sculpted,
            }
        };
        let (row_relief_fraction, row_slope, dish_factor) = match family {
            Family::LowProfile => (0., 0., rng.random_range(0.14..0.76)),
            Family::Uniform => (0., 0., rng.random_range(0.60..1.22)),
            Family::Sculpted => (
                rng.random_range(0.13..0.34),
                rng.random_range(0.085..0.235),
                rng.random_range(0.78..1.32),
            ),
        };
        let space_crown_factor = if rng.random_bool(if family == Family::LowProfile {
            0.60
        } else {
            0.19
        }) {
            0.
        } else {
            rng.random_range(0.28..1.05)
        };
        Self {
            family,
            row_relief_fraction,
            row_slope,
            dish_factor,
            typing_trough_fraction: rng.random_range(0.12..0.77),
            space_crown_factor,
            space_crest_fraction: rng.random_range(0.66..0.90),
        }
    }

    pub(super) fn taper(self, caps: &Caps) -> f32 {
        if self.family == Family::LowProfile {
            caps.taper.min(0.0010)
        } else {
            caps.taper
        }
    }

    pub(super) fn crown(self, caps: &Caps, rim: Vec2, row: f32, space: bool) -> Crown {
        let row = row.clamp(-1., 1.);
        let (headroom, dish) = if self.family == Family::LowProfile {
            (caps.height.min(0.0042), caps.dish.min(0.0005))
        } else {
            (caps.height, caps.dish)
        };
        // Reserve the tilt allowance for the whole row family. Subtracting only
        // each row's actual tilt would push steep rows below the home row.
        let tilt_allowance = (self.row_slope * rim.y).min(0.20 * headroom);
        let slope = row * tilt_allowance / rim.y;
        let depth = if space {
            -self.space_crown_factor
        } else {
            self.dish_factor
        } * dish;
        let height = (headroom - tilt_allowance)
            * (1. - self.row_relief_fraction * (1. - row * row))
            - (-depth).max(0.);
        Crown {
            height,
            slope,
            depth,
            ridge_fraction: if space {
                self.space_crest_fraction
            } else {
                self.typing_trough_fraction
            },
            across_board: space,
        }
    }
}

/// Heights refer to the cap above the deck. Positive depth is a finger dish,
/// negative depth a thumb crest. Slope is the change in Y per metre toward the typist.
pub(super) struct Crown {
    pub(super) height: f32,
    pub(super) slope: f32,
    pub(super) depth: f32,
    pub(super) ridge_fraction: f32,
    pub(super) across_board: bool,
}
