//! Some boards are organized by one person. A posted schedule can use
//! a row of photocopies, while a planning board can gather columns of
//! small tasks. Later arrivals still fill the remaining gaps freely.
use super::*;
use crate::scene::procedural_indoor::placement::rotated_half;

pub(crate) const ARRANGEMENT_VERSION: u32 = 571;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) enum Arrangement {
    Empty,
    Loose,
    DisplayRows,
    TaskGroups,
}

impl Arrangement {
    pub(crate) fn for_board(o: &IndoorObject, count: usize, version: u32) -> Self {
        if count == 0 {
            return Self::Empty;
        }
        if version < ARRANGEMENT_VERSION {
            return Self::Loose;
        }
        let mut r = stream(o.seed, u64::from_le_bytes(*b"PinStyle"));
        match r.random_range(0..100) {
            0..=42 => Self::Loose,
            43..=62 if count >= 4 => Self::TaskGroups,
            _ => Self::DisplayRows,
        }
    }

    /// Work from a real sheet edge. The two halves of a divided board can
    /// have different page sizes and never need to post over its moulding.
    pub(super) fn install(self, board: &mut Board, count: usize, seed: u64) -> usize {
        if matches!(self, Self::Loose | Self::Empty) {
            return 0;
        }
        let mut r = stream(seed, u64::from_le_bytes(*b"PinLanes"));
        let goal = (count as f32 * r.random_range(0.58..1.18))
            .round()
            .clamp(1., count as f32) as usize;
        let mut sections = [board.bounds; 2];
        let n = if let Some(divider) = board.divider {
            sections[0].1.x = divider - board.frame * 0.32;
            sections[1].0.x = divider + board.frame * 0.32;
            if r.random_bool(0.5) {
                sections.swap(0, 1);
            }
            2
        } else {
            1
        };

        let mut attempts = 0;
        for (lo, hi) in sections.into_iter().take(n) {
            let columns = self == Self::TaskGroups;
            // Travel along the top edge of a row or down the side of a
            // column. Keep each sheet's portrait/landscape orientation.
            let axes = |v: Vec2| if columns { v.yx() } else { v };
            let from_left = r.random_bool(0.61);
            let dir = Vec2::new(if from_left { 1. } else { -1. }, -1.);
            let origin = Vec2::new(if from_left { lo.x } else { hi.x }, hi.y);
            let extent = axes(hi - lo);
            let gap = board.frame * 0.15;
            let spacing = r.random_range(0.012..0.044) + gap;
            let mut across = gap + r.random_range(0.012..0.13) * extent.y;
            for _ in 0..6 {
                if across + 0.07 >= extent.y || board.notes.len() >= goal {
                    break;
                }
                let mut along = gap + r.random_range(0.008..0.14) * extent.x;
                let mut breadth = 0_f32;
                let jitter = r.random_range(0.0006..0.009);
                let stock = self.stock(&mut r);
                for _ in 0..r.random_range(2..=6) {
                    if board.notes.len() >= goal || attempts >= 48 {
                        return attempts;
                    }
                    attempts += 1;
                    let yaw = r.random_range(-0.043..0.043);
                    let size = if !columns && breadth > 0. && r.random_bool(0.26) {
                        self.stock(&mut r)
                    } else {
                        stock
                    };
                    let available = extent - Vec2::new(along, across + jitter) - gap;
                    // Step down to the next paper format when a page
                    // will not fit. Never squeeze its width or its height.
                    let Some((size, half)) = [1., std::f32::consts::FRAC_1_SQRT_2, 0.50]
                        .into_iter()
                        .take(if columns { 1 } else { 3 })
                        .map(|scale| size * scale)
                        .filter(|s| s.min_element() >= 0.070)
                        .map(|s| (s, rotated_half(s, yaw)))
                        .find(|(s, h)| {
                            (axes(*h) * 2.).cmple(available).all()
                                && board.used + s.element_product() <= board.area
                        })
                    else {
                        break;
                    };
                    let inset = Vec2::new(along, across + r.random_range(0.0..jitter));
                    let center = origin + dir * (axes(inset) + half);
                    let sheet = Footprint { center, half, yaw };
                    if !sheet.inside(board.bounds.0, board.bounds.1, gap)
                        || !board.attach(size, sheet, &mut r)
                    {
                        break;
                    }
                    let size = axes(half) * 2.;
                    breadth = breadth.max(size.y + jitter);
                    along += size.x + spacing * r.random_range(0.7..1.3);
                }
                across += breadth + spacing;
            }
        }
        attempts
    }

    fn stock(self, r: &mut impl Rng) -> Vec2 {
        if self == Self::TaskGroups {
            let edge = r.random_range(0.077..0.130);
            Vec2::new(edge, edge * r.random_range(0.72..1.25))
        } else {
            let short = [0.148, 0.21, 0.21, 0.297, 0.297][r.random_range(0..5)];
            let page =
                Vec2::new(short, short * r.random_range(1.27..1.44)) * r.random_range(0.95..1.05);
            if r.random_bool(0.29) {
                page.yx()
            } else {
                page
            }
        }
    }
}
