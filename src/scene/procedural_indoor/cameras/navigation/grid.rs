//! Reuse level grid edges between proposals in the same furnished room.
//! Each entry covers an exact interval of lens heights. The endpoints and
//! rounded shortcuts are off-grid and always use the full segment test.
use super::*;
mod cache;
use cache::{Edges, Visits};
use std::{cmp::Reverse, collections::BinaryHeap};

pub(super) type Cell = (i32, i32);

#[derive(Clone, Copy)]
pub(super) struct Band {
    lo: f32,
    hi: f32,
    clear: bool,
}

impl Band {
    fn at(self, y: f32) -> Option<bool> {
        (self.lo <= y && y <= self.hi).then_some(self.clear)
    }

    pub(super) fn blocked() -> Self {
        Self {
            lo: f32::NEG_INFINITY,
            hi: f32::INFINITY,
            clear: false,
        }
    }

    pub(super) fn level(
        scene: &IndoorManifest,
        a: Vec3,
        b: Vec3,
        obstacles: impl Iterator<Item = (Vec3, Vec3)>,
    ) -> Self {
        debug_assert_eq!(a.y, b.y);
        let mut band = Self {
            clear: true,
            ..Self::blocked()
        };
        for (lo, hi) in obstacles {
            if lo.y > band.hi || hi.y < band.lo {
                continue;
            }
            // The X/Z slab intersection is independent of height. Closed
            // contact blocks the entire vertical span, including both faces.
            if segment_hits_box(a, b, lo.with_y(a.y), hi.with_y(a.y)) {
                if a.y < lo.y {
                    band.hi = band.hi.min(lo.y.next_down());
                } else if a.y > hi.y {
                    band.lo = band.lo.max(hi.y.next_up());
                } else {
                    return Self {
                        lo: lo.y,
                        hi: hi.y,
                        clear: false,
                    };
                }
            }
        }
        if let Some(shell) = &scene.envelope {
            band.clear = shell.segment_clear(scene.room_size, a, b, CAMERA_CLEARANCE);
            // A lens above every step and below every soffit cannot fail
            // the shell's vertical test. In that interval the X/Z polygon
            // alone determines clearance, even for a sloped roof (the shell
            // checks its height at both ends). A wall blocks at every height.
            let mut floor = CAMERA_CLEARANCE;
            let mut ceiling = shell
                .roof_height(scene.room_size, a.xz())
                .min(shell.roof_height(scene.room_size, b.xz()))
                - CAMERA_CLEARANCE;
            if !shell.floor_patches.is_empty() || !shell.soffits.is_empty() {
                for patch in &shell.floor_patches {
                    floor = floor.max(patch.height + CAMERA_CLEARANCE);
                }
                for patch in &shell.soffits {
                    ceiling = ceiling.min(patch.height - CAMERA_CLEARANCE);
                }
                // segment_clear interpolates y at patch boundaries. Allow
                // rounding in both products, their sum and (1 - t).
                let pad = 8. * f32::EPSILON * floor.abs().max(ceiling.abs()).max(1.);
                floor += pad;
                ceiling -= pad;
            }
            if !(floor..=ceiling).contains(&a.y) {
                // Keep the scalar result at and near steps, soffits or roof.
                band.lo = a.y;
                band.hi = a.y;
            } else if band.clear {
                band.lo = band.lo.max(floor);
                band.hi = band.hi.min(ceiling);
            } else {
                return Self::blocked();
            }
        }
        band
    }
}

// Keep the original nested x then z iteration order. The edge slots,
// lexicographic queue tie break and visit limit are part of replay.
const STEPS: [Cell; 8] = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
];

#[derive(Default)]
pub(in crate::scene::procedural_indoor::cameras) struct Search {
    edges: Edges,
    visits: Visits,
    queue: BinaryHeap<Reverse<(i32, i32, Cell)>>,
}

impl Search {
    pub(super) fn path(
        &mut self,
        a: Cell,
        b: Cell,
        y: f32,
        mut test: impl FnMut(Cell, Cell) -> Band,
    ) -> Option<Vec<Cell>> {
        // Keep the original tie break on cost and lexicographic cell, including
        // the visit bound. A cache eviction only causes another exact test.
        let heuristic = |p: Cell| (p.0 - b.0).abs().max((p.1 - b.1).abs()) * 10;
        if a == b {
            return Some(vec![a]);
        }
        self.visits.reset();
        self.edges.prepare();
        self.queue.clear();
        self.queue.push(Reverse((heuristic(a), 0, a)));
        self.visits.insert(a, (0, a));
        while let Some(Reverse((_, g, c))) = self.queue.pop() {
            if c == b {
                let mut path = vec![b];
                let mut p = b;
                while p != a {
                    p = self.visits.get(p).expect("visited path cell").1;
                    path.push(p);
                }
                path.reverse();
                return Some(path);
            }
            if self.visits.len > 4096 {
                return None;
            }
            if self.visits.get(c).expect("queued cell").0 != g {
                continue;
            }
            for ((dx, dz), edge) in STEPS.into_iter().zip(self.edges.at(c)) {
                let n = (c.0 + dx, c.1 + dz);
                let next = g + if dx == 0 || dz == 0 { 10 } else { 14 };
                if self.visits.get(n).is_some_and(|(cost, _)| next >= cost) {
                    continue;
                }
                let clear = edge.at(y).unwrap_or_else(|| {
                    *edge = test(c, n);
                    edge.clear
                });
                if clear {
                    self.visits.insert(n, (next, c));
                    self.queue.push(Reverse((next + heuristic(n), next, n)));
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests;
