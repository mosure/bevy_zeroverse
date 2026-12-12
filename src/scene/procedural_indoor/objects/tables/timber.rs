//! Stock and veneer cuts in metres on the actual tabletop. Cuts change the
//! tangent/UV charts for all PBR maps together without adding a second surface.
use super::*;
use crate::scene::procedural_indoor::{envelope::polygon, geometry::Geometry};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Stock {
    Continuous,
    BookmatchedVeneer,
    EdgeGlued,
}

#[derive(Clone, Copy)]
pub(crate) struct StockProgram {
    pub stock: Stock,
    pub pitch_m: Option<f32>,
}
impl StockProgram {
    pub(crate) fn sample(seed: u64) -> Self {
        // Keep construction consistent across manufactured leaves. Each leaf can
        // use a different cut from the same species and the same cached PBR stock.
        let mut stock_rng = stream(seed, 0x5449_4d42_5354_4f43);
        let stock = match stock_rng.random::<f32>() {
            t if t < 0.30 => Stock::Continuous,
            t if t < 0.59 => Stock::BookmatchedVeneer,
            _ => Stock::EdgeGlued,
        };
        let pitch = match stock {
            Stock::Continuous => None,
            Stock::BookmatchedVeneer => Some(stock_rng.random_range(0.21..0.48)),
            Stock::EdgeGlued => Some(stock_rng.random_range(0.095..0.235)),
        };
        Self {
            stock,
            pitch_m: pitch,
        }
    }

    pub(super) fn across(o: &IndoorObject) -> Vec2 {
        if o.size.x > o.size.z {
            Vec2::Y
        } else {
            Vec2::X
        }
    }

    // One chart plan for both the original clipped strips and the continuous
    // perimeter. The perimeter can use these same boundaries to split its rim.
    pub(super) fn cuts(self, o: &IndoorObject, cap: &[Vec2], leaf: usize) -> Vec<Cut> {
        let mut rng = stream(o.seed, 0x5449_4d42_4348_4152 ^ leaf as u64);
        let mut offset = Vec2::new(rng.random_range(0.0..2.7), rng.random_range(0.0..3.9));
        let Some(pitch) = self.pitch_m else {
            return vec![Cut {
                start: f32::NEG_INFINITY,
                end: f32::INFINITY,
                offset,
                skew: 0.,
                stock: self.stock,
                mirrored: false,
            }];
        };
        let across = Self::across(o);
        let (lo, hi) = cap
            .iter()
            .map(|v| v.dot(across))
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), x| {
                (lo.min(x), hi.max(x))
            });
        let count = ((hi - lo) / pitch).round().clamp(1., 32.) as usize;
        let mut start = lo;
        let mut skew = 0.;
        (0..count)
            .map(|i| {
                let end = if i + 1 == count {
                    hi
                } else {
                    let proposed = lo
                        + (hi - lo) * (i as f32 + 1. + rng.random_range(-0.14..0.14))
                            / count as f32;
                    // Snap grazing seams to an existing vertex before cutting.
                    cap.iter()
                        .map(|v| v.dot(across))
                        .find(|s| (*s - proposed).abs() < 0.00045)
                        .unwrap_or(proposed)
                };
                if self.stock == Stock::EdgeGlued || i.is_multiple_of(2) {
                    offset = Vec2::new(rng.random_range(0.0..2.7), rng.random_range(0.0..3.9));
                    skew = rng.random_range(-0.025..0.025);
                }
                let cut = Cut {
                    start,
                    end,
                    offset,
                    skew,
                    stock: self.stock,
                    mirrored: self.stock == Stock::BookmatchedVeneer && i.is_multiple_of(2),
                };
                start = end;
                cut
            })
            .collect()
    }

    pub(super) fn fitted_cuts(self, o: &IndoorObject, cap: &[Vec2]) -> Vec<Cut> {
        let mut cuts = self.cuts(o, cap, 0);
        let across = Self::across(o);
        // Snapping on one side of a nearly symmetrical top can miss a
        // vertex on the opposite side by a few ulps. Move the *whole*
        // seam into clear stock. Each iteration passes another vertex.
        for i in 1..cuts.len() {
            let mut x = cuts[i].start;
            for _ in 0..cap.len() {
                let Some(at) = cap
                    .iter()
                    .map(|v| v.dot(across))
                    .find(|v| (*v - x).abs() < 0.0002)
                else {
                    break;
                };
                x = at + 0.00025;
            }
            cuts[i - 1].end = x;
            cuts[i].start = x;
        }
        cuts
    }

    pub(super) fn build(
        self,
        g: &mut Geometry,
        o: &IndoorObject,
        p: &TableProgram,
        outline: &[Vec2],
        tf: Transform,
        leaf: usize,
    ) {
        let across = Self::across(o);
        let along = across.perp();
        let start = g.positions.len();
        g.slab_with_profile(
            outline,
            p.top_thickness,
            top::slab_profile(o, p, outline),
            tf,
            |g, outline, inset, y, tf| {
                let mut remaining: Vec<_> = outline.iter().map(|v| *v * inset).collect();
                let cuts = self.cuts(o, &remaining, leaf);
                for (i, cut) in cuts.iter().enumerate() {
                    let strip = if i + 1 == cuts.len() {
                        std::mem::take(&mut remaining)
                    } else {
                        let strip = polygon::clip(&remaining, -across, -cut.end);
                        remaining = polygon::clip(&remaining, across, cut.end);
                        strip
                    };
                    if strip.len() >= 3 {
                        let center = if self.pitch_m.is_some() {
                            strip.iter().sum::<Vec2>() / strip.len() as f32
                        } else {
                            Vec2::ZERO
                        };
                        g.slab_cap(&strip, 1., center, y, tf, |v| cut.uv(v, across));
                    }
                }
            },
        );
        for i in start..g.positions.len() {
            let ny = g.normals[i][1];
            if ny < -0.99999 {
                let v = Vec2::from_array(g.uvs[i]);
                g.uvs[i] = [v.dot(across), v.dot(along)];
            } else if ny < 0.99999 {
                // The material's fibre axis is V. Edge banding follows the
                // perimeter at any table orientation, including the curved ends.
                let [distance, height] = g.uvs[i];
                g.uvs[i] = [height, -distance];
            }
        }
    }
}

pub(super) struct Cut {
    pub start: f32,
    pub end: f32,
    offset: Vec2,
    skew: f32,
    stock: Stock,
    mirrored: bool,
}

impl Cut {
    pub fn uv(&self, v: Vec2, across: Vec2) -> Vec2 {
        let width = v.dot(across);
        let length = v.dot(across.perp());
        if self.stock == Stock::Continuous {
            return Vec2::new(width, length) + self.offset;
        }
        // Consecutive veneer sheets open like a book and share a
        // growth-ring intersection at their common seam.
        let from_edge = if self.mirrored {
            self.end - width
        } else {
            width - self.start
        };
        Vec2::new(from_edge + self.skew * length, length) + self.offset
    }
}
