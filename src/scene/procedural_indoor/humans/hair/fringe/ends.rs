//! Reallocate one row just above the ends of a fringe. The same number
//! of samples now describes a finer, closed edge. Adjacent panels share
//! the same endpoints and the old scalp, part and brow constraints.
use super::{FringeHem, Strand, COLS, ROWS, SHEET};
use bevy::prelude::*;
use rand::Rng;

pub(super) const COUNT: usize = 2 * COLS;
pub(super) const START: usize = SHEET - COUNT;
const ABOVE: usize = START - COLS;

pub(super) struct Tips {
    extra: usize,
    // Lateral drift in fractions of a gap, length along the local combing
    // direction in metres. Blunter styles keep a quieter margin.
    tips: [(f32, f32); COLS],
}

impl Tips {
    pub(super) fn sample(hem: FringeHem, rng: &mut impl Rng) -> Self {
        let spread = rng.random_range(0.0011..0.0034) * (1.26 - 0.73 * hem.end_width);
        Self {
            extra: rng.random_range(0..COLS - 1),
            tips: std::array::from_fn(|_| {
                (
                    rng.random_range(-0.10..0.10),
                    spread * rng.random_range(-0.9..1.),
                )
            }),
        }
    }

    fn knot(&self, i: usize) -> usize {
        2 * i + usize::from(i > self.extra)
    }

    fn splits(&self, mut visit: impl FnMut(usize, usize, f32, f32)) {
        let mut next = 0;
        for i in 0..COLS - 1 {
            let start = self.knot(i);
            let count = self.knot(i + 1) - start;
            for j in 1..count {
                let (drift, length) = self.tips[next];
                let u = (j as f32 + drift) / count as f32;
                visit(START + start + j, i, u, length);
                next += 1;
            }
        }
    }

    pub(super) fn shape(&self, brow: f32, comb: &mut [Strand; SHEET]) -> f32 {
        let ends: [_; COLS] = std::array::from_fn(|i| comb[SHEET - COLS + i]);
        for (i, &p) in ends.iter().enumerate() {
            comb[START + self.knot(i)] = p;
        }
        self.splits(|k, i, u, length| {
            let (a, b) = (comb[ABOVE + i], comb[ABOVE + i + 1]);
            let (p, q) = (ends[i], ends[i + 1]);
            let root = a.xy.lerp(b.xy, u);
            let tip = p.xy.lerp(q.xy, u);
            let direction = (tip - root).normalize_or_zero();
            // Even in the narrowest three-way fan the two inner knots
            // are over 0.26 gaps apart. Limit relief relative to the
            // *shorter* neighbour, keeping their straight fan unfolded.
            let relief = 0.20 * (a.xy.y - p.xy.y).min(b.xy.y - q.xy.y);
            let mut xy = tip + direction * length.clamp(-relief, relief);
            xy.y = xy.y.max(brow);
            comb[k] = Strand {
                xy,
                lift: 0.00085,
                straight: p.straight.lerp(q.straight, u),
            };
        });

        // Twice the projected triangle area is affine in the lateral sweep.
        // Keep at least 4% of the unswept area, without retries, re-projecting
        // the forehead or moving the hairline/ends vertically.
        let mut limit = 1_f32;
        let mut visit = |a: usize, b: usize, c: usize| {
            let [a, b, c] = [comb[a], comb[b], comb[c]];
            let swept = (c.xy - a.xy).perp_dot(b.xy - a.xy);
            let flat = (c.straight - a.straight) * (b.xy.y - a.xy.y)
                - (b.straight - a.straight) * (c.xy.y - a.xy.y);
            debug_assert!(flat > 0.);
            if swept < 0.04 * flat {
                limit = limit.min(0.96 * flat / (flat - swept));
            }
        };
        for row in 0..ROWS - 3 {
            for col in 0..COLS - 1 {
                let a = row * COLS + col;
                let b = a + COLS;
                visit(a, a + 1, b);
                visit(b, a + 1, b + 1);
            }
        }
        self.fan(visit);
        limit
    }

    pub(super) fn continue_fibres(&self, points: &[Vec3; SHEET], coords: &mut [Vec2; SHEET]) {
        for i in 0..COLS {
            let j = START + self.knot(i);
            coords[j] = coords[ABOVE + i] + Vec2::Y * points[ABOVE + i].distance(points[j]);
        }
        self.splits(|k, i, u, _| {
            let root = points[ABOVE + i].lerp(points[ABOVE + i + 1], u);
            coords[k] = coords[ABOVE + i].lerp(coords[ABOVE + i + 1], u)
                + Vec2::Y * root.distance(points[k]);
        });
    }

    fn fan(&self, mut triangle: impl FnMut(usize, usize, usize)) {
        for i in 0..COLS - 1 {
            let a = ABOVE + i;
            let start = START + self.knot(i);
            let end = START + self.knot(i + 1);
            let mid = (start + end) / 2;
            triangle(a, a + 1, mid);
            for b in start..end {
                triangle(b, if b < mid { a } else { a + 1 }, b + 1);
            }
        }
    }

    /// Fan each span between two original knots. Always seal the end
    /// and only seal the sides of open notches, just like the upper rows.
    pub(super) fn join(
        &self,
        base: u32,
        indices: &mut Vec<u32>,
        open_row: [usize; 2],
        edge: impl Fn(&mut Vec<u32>, u32, u32),
    ) {
        let top = base + ABOVE as u32;
        let tip = base + START as u32;
        let inside = SHEET as u32;
        self.fan(|a, b, c| {
            let [a, b, c] = [a, b, c].map(|i| base + i as u32);
            indices.extend([a, b, c, a + inside, c + inside, b + inside]);
        });
        for i in 0..COUNT - 1 {
            let end = tip + i as u32;
            edge(indices, end + 1, end);
        }
        if open_row[0] < ROWS - 1 {
            edge(indices, tip, top);
        }
        if open_row[1] < ROWS - 1 {
            edge(indices, top + (COLS - 1) as u32, tip + (COUNT - 1) as u32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{closed_section, Geometry};
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn terminal_fans_have_closed_edges_outward_winding_and_the_same_vertex_budget() {
        for extra in 0..COLS - 1 {
            let tips = Tips {
                extra,
                tips: [(0., 0.); COLS],
            };
            let points = std::array::from_fn(|i| {
                if i < START {
                    Vec3::new((i % COLS) as f32 * 0.005, (i / COLS) as f32 * -0.005, 0.)
                } else {
                    Vec3::new((i - START) as f32 * 0.020 / (COUNT - 1) as f32, -0.04, 0.)
                }
            });
            let mut g = Geometry::default();
            closed_section(
                &points,
                &points.map(|p| p.truncate()),
                [0, 0],
                Some(&tips),
                &mut g,
            );
            assert_eq!(g.positions.len(), 2 * SHEET);
            assert_eq!(g.indices.len() / 3, 2 * g.positions.len() - 4);
            let mut edges = BTreeMap::new();
            for &tri in g.indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
                let normal = (b - a).cross(c - a);
                assert!(normal.length_squared() > 1e-16);
                if tri.iter().all(|&v| v < SHEET as u32) {
                    assert!(normal.z < 0.);
                }
                if tri.iter().all(|&v| v >= SHEET as u32) {
                    assert!(normal.z > 0.);
                }
                for edge in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                    assert!(edges.insert(edge, ()).is_none(), "{edge:?}");
                }
            }
            for &(a, b) in edges.keys() {
                assert!(edges.contains_key(&(b, a)));
            }
        }
    }
}
