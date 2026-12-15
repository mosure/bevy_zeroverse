//! Alternate fabric pieces are cut out of the dressed triangles in rest space.
//! Their boundaries and motion weights therefore agree on both sides of a seam.
use super::super::{stream, HumanOutfit};
use super::{emit, split, split_values, GarmentCut, GarmentVertex, HumanAssembly, HumanSurface};
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PanelCut {
    Raglan {
        underarm_fraction: f32,
        neck_fraction: f32,
    },
    Yoke {
        height_fraction: f32,
        pitch: f32,
    },
    ChestBand {
        height_fraction: f32,
        width_m: f32,
        pitch: f32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct UpperPanels {
    pub cut: PanelCut,
    /// Fraction of the second fabric's dye visible against the main body.
    pub dye_contrast: f32,
}

impl UpperPanels {
    pub(super) fn sample(seed: u64, outfit: HumanOutfit) -> Option<Self> {
        use HumanOutfit::*;
        let (frequency, raglan, yoke) = match outfit {
            Tee => (0.43, 0.53, 0.70),
            Knitwear => (0.36, 0.41, 0.72),
            Polo => (0.34, 0.18, 0.60),
            Shirt => (0.21, 0.0, 1.0),
            Blazer | Cardigan => return None,
        };
        let mut r = stream(seed, u64::from_le_bytes(*b"TopPanel"));
        if !r.random_bool(frequency) {
            return None;
        }
        let style: f32 = r.random();
        let cut = if style < raglan {
            PanelCut::Raglan {
                underarm_fraction: r.random_range(0.57..0.74),
                neck_fraction: r.random_range(0.65..0.94),
            }
        } else if style < yoke {
            PanelCut::Yoke {
                height_fraction: r.random_range(0.73..0.88),
                pitch: r.random_range(-0.27..0.34),
            }
        } else {
            PanelCut::ChestBand {
                height_fraction: r.random_range(0.45..0.76),
                width_m: r.random_range(0.031..0.093),
                pitch: r.random_range(-0.065..0.065),
            }
        };
        Some(Self {
            cut,
            dye_contrast: if r.random_bool(0.38) {
                r.random_range(0.20..0.49)
            } else {
                r.random_range(0.53..0.98)
            },
        })
    }

    pub(crate) fn valid(self) -> bool {
        (0.0..=1.).contains(&self.dye_contrast)
            && match self.cut {
                PanelCut::Raglan {
                    underarm_fraction,
                    neck_fraction,
                } => {
                    (0.50..=0.80).contains(&underarm_fraction)
                        && (0.50..=1.).contains(&neck_fraction)
                }
                PanelCut::Yoke {
                    height_fraction,
                    pitch,
                } => (0.68..=0.93).contains(&height_fraction) && pitch.abs() <= 0.40,
                PanelCut::ChestBand {
                    height_fraction,
                    width_m,
                    pitch,
                } => {
                    (0.40..=0.85).contains(&height_fraction)
                        && (0.02..=0.10).contains(&width_m)
                        && pitch.abs() <= 0.10
                }
            }
    }

    pub(super) fn emit(self, poly: &[GarmentVertex], cut: &GarmentCut, mesh: &mut HumanAssembly) {
        if poly.len() < 3 {
            return;
        }
        let span = cut.neck - cut.waist;
        match self.cut {
            PanelCut::Raglan {
                underarm_fraction,
                neck_fraction,
            } => {
                let underarm = cut.fit.front_half_width(cut.chest) * 1.12;
                let collar = neck_fraction * cut.program.neckline_width;
                let slope = (underarm - collar) / (span * (1. - underarm_fraction));
                // Each sleeve is an independent half-plane. This also handles
                // long triangles spanning the centreline at the collar.
                let width = |p: Vec3| collar + (cut.neck - p.y) * slope;
                if poly.iter().all(|v| v.rest.x.abs() <= width(v.rest)) {
                    emit(poly, HumanSurface::Top, mesh);
                } else if poly
                    .iter()
                    .all(|v| v.rest.x <= -width(v.rest) || v.rest.x >= width(v.rest))
                    && poly
                        .iter()
                        .all(|v| v.rest.x.signum() == poly[0].rest.x.signum())
                {
                    emit(poly, HumanSurface::Shirt, mesh);
                } else {
                    let (remaining, left) = split(poly, |p| -p.x - width(p), None);
                    emit(&left, HumanSurface::Shirt, mesh);
                    divide(&remaining, |v| v.rest.x - width(v.rest), mesh);
                }
            }
            PanelCut::Yoke {
                height_fraction,
                pitch,
            } => {
                let height = cut.waist + height_fraction * span;
                divide(
                    poly,
                    |v| v.rest.y - height - pitch * (v.rest.z - cut.depth_center),
                    mesh,
                );
            }
            PanelCut::ChestBand {
                height_fraction,
                width_m,
                pitch,
            } => {
                let center = cut.waist + height_fraction * span;
                let height = |v: GarmentVertex| v.rest.y - center - pitch * v.rest.x;
                let half = 0.5 * width_m;
                let (lo, hi) = poly
                    .iter()
                    .map(|&v| height(v))
                    .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
                        (lo.min(v), hi.max(v))
                    });
                if hi <= -half || lo >= half {
                    emit(poly, HumanSurface::Top, mesh);
                } else if lo >= -half {
                    divide(poly, |v| half - height(v), mesh);
                } else {
                    let (below, above) = split_values(poly, |v| height(v) + half, None);
                    emit(&below, HumanSurface::Top, mesh);
                    divide(&above, |v| half - height(v), mesh);
                }
            }
        }
    }
}

fn divide(poly: &[GarmentVertex], field: impl Fn(GarmentVertex) -> f32, mesh: &mut HumanAssembly) {
    if poly.iter().all(|&v| field(v) <= 0.) {
        emit(poly, HumanSurface::Top, mesh);
    } else if poly.iter().all(|&v| field(v) >= 0.) {
        emit(poly, HumanSurface::Shirt, mesh);
    } else {
        let (body, accent) = split_values(poly, field, None);
        emit(&body, HumanSurface::Top, mesh);
        emit(&accent, HumanSurface::Shirt, mesh);
    }
}

#[cfg(test)]
mod tests;
