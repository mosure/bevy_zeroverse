//! A pair of piecewise-linear borders in the field's design frame. Intersect
//! their strips with the clear paving parcels, sharing both sides of each edge.
use super::*;
use std::f32::consts::{PI, TAU};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum OutlineKind {
    Formal,
    Oval,
    Winding,
    Chamfered,
}

#[derive(Clone, Copy)]
struct Station {
    along: f32,
    sides: Vec2,
}

pub(super) struct Outline {
    pub(super) kind: OutlineKind,
    transpose: bool,
    stations: Vec<Station>,
}

// World X/Z corners in the same upward winding and UV chart as the slab.
pub(super) fn corners(rect: Rect) -> [Vec2; 4] {
    [
        Vec2::new(rect.min.x, rect.max.y),
        rect.max,
        Vec2::new(rect.max.x, rect.min.y),
        rect.min,
    ]
}

impl Outline {
    pub(super) fn sample(scene: &IndoorManifest, field: Rect, cover: Cover) -> Self {
        use OutlineKind::*;
        let mut r = stream(scene.seed, u64::from_le_bytes(*b"CourtRim"));
        let kind = if scene.generator_version < LANDSCAPED_COURT_VERSION {
            Formal
        } else {
            let roll = r.random_range(0..100);
            match cover {
                Cover::Brick | Cover::PaleStone => {
                    if roll < 40 {
                        Formal
                    } else if roll < 82 {
                        Chamfered
                    } else {
                        Oval
                    }
                }
                _ => match roll {
                    0..18 => Formal,
                    18..53 => Oval,
                    53..85 => Winding,
                    _ => Chamfered,
                },
            }
        };
        if kind == Formal {
            return Self {
                kind,
                transpose: false,
                stations: vec![],
            };
        }
        let transpose = if r.random_bool(0.72) {
            field.width() > field.height()
        } else {
            r.random()
        };
        let map = |p: Vec2| if transpose { p.yx() } else { p };
        let lo = map(field.min);
        let hi = map(field.max);
        let station = |t: f32, left: f32, right: f32| Station {
            along: if t == 1. {
                hi.y
            } else {
                lo.y + (hi.y - lo.y) * t
            },
            sides: Vec2::splat(lo.x)
                + (hi.x - lo.x) * Vec2::new(left, right).clamp(Vec2::ZERO, Vec2::ONE),
        };
        let stations = match kind {
            Oval => {
                // Equal angles put more stations near the two rounded ends.
                let slant = r.random_range(-0.22..0.22);
                let fullness = r.random_range(0.40..0.495);
                (0..=16)
                    .map(|i| {
                        let theta = i as f32 * (PI / 16.);
                        let t = (1. - theta.cos()) * 0.5;
                        let center = 0.5 + slant * (t - 0.5);
                        let half = if i == 0 || i == 16 {
                            0.
                        } else {
                            fullness * theta.sin()
                        };
                        station(t, center - half, center + half)
                    })
                    .collect()
            }
            Winding => {
                let phase = r.random_range(0.0..TAU);
                let turn = r.random_range(0.54..1.12) * TAU;
                let sweep = r.random_range(0.11..0.235);
                let width = r.random_range(0.19..0.29);
                (0..=14)
                    .map(|i| {
                        let t = i as f32 / 14.;
                        let center = 0.5 + sweep * (phase + t * turn).sin();
                        let half = width * (1. + 0.24 * (phase - t * turn * 0.86).sin());
                        station(t, center - half, center + half)
                    })
                    .collect()
            }
            Chamfered => {
                // Unequal cuts leave an oblique end at each side of a terrace.
                let cuts = [r.random_range(0.14..0.37), r.random_range(0.13..0.33)];
                let near = station(0., r.random_range(0.12..0.41), r.random_range(0.65..0.94));
                let first = station(cuts[0], 0., r.random_range(0.85..1.));
                let last = station(1. - cuts[1], r.random_range(0.0..0.15), 1.);
                let far = station(1., r.random_range(0.06..0.35), r.random_range(0.59..0.90));
                vec![near, first, last, far]
            }
            Formal => unreachable!(),
        };
        Self {
            kind,
            transpose,
            stations,
        }
    }

    pub(super) fn partition(
        &self,
        cell: Rect,
        exact_joints: bool,
        mut emit: impl FnMut([Vec2; 4], bool),
    ) {
        if self.kind == OutlineKind::Formal {
            emit(corners(cell), true);
            return;
        }
        let map = |p: Vec2| if self.transpose { p.yx() } else { p };
        let lo = map(cell.min);
        let hi = map(cell.max);
        for pair in self.stations.windows(2) {
            let [a, b] = [pair[0], pair[1]];
            let from = a.along.max(lo.y);
            let to = b.along.min(hi.y);
            if from >= to {
                continue;
            }
            // Between two crossings, clipping a linear border to the edges
            // of this cell is still linear. At most four crossings are possible.
            let mut breaks = [from, to, to, to, to, to];
            let mut n = 2;
            // Keep the known parcel coordinate at each intersection. Inverting
            // the line and interpolating it again can miss the parcel edge by
            // several ULPs, turning a triangle into a nearly collapsed quad.
            let mut crossings = [[None; 2]; 2];
            for (k, border) in crossings.iter_mut().enumerate() {
                for (i, side) in [lo.x, hi.x].into_iter().enumerate() {
                    if side > a.sides[k].min(b.sides[k]) && side < a.sides[k].max(b.sides[k]) {
                        let t = (side - a.sides[k]) / (b.sides[k] - a.sides[k]);
                        let cross = a.along + t * (b.along - a.along);
                        border[i] = Some(cross);
                        if from < cross && cross < to {
                            breaks[n] = cross;
                            n += 1;
                        }
                    }
                }
            }
            breaks[..n].sort_unstable_by(f32::total_cmp);
            let spans = |v| {
                let sides = if v == b.along {
                    b.sides
                } else {
                    a.sides.lerp(b.sides, (v - a.along) / (b.along - a.along))
                };
                let mut sides = sides.clamp(Vec2::splat(lo.x), Vec2::splat(hi.x));
                if exact_joints {
                    for (k, [left, right]) in crossings.iter().copied().enumerate() {
                        if left == Some(v) {
                            sides[k] = lo.x;
                        } else if right == Some(v) {
                            sides[k] = hi.x;
                        }
                    }
                }
                [lo.x, sides.x, sides.y, hi.x]
            };
            let mut near = spans(from);
            for ends in breaks[..n].windows(2) {
                let [v, w] = [ends[0], ends[1]];
                if v == w {
                    continue;
                }
                let far = spans(w);
                for i in 0..3 {
                    if near[i] == near[i + 1] && far[i] == far[i + 1] {
                        continue;
                    }
                    let mut p = [
                        Vec2::new(far[i], w),
                        Vec2::new(far[i + 1], w),
                        Vec2::new(near[i + 1], v),
                        Vec2::new(near[i], v),
                    ]
                    .map(map);
                    if self.transpose {
                        p.reverse();
                    }
                    emit(p, i == 1);
                }
                near = far;
            }
        }
    }
}
