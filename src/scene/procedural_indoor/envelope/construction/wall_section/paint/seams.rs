//! Snap both sides of a plaster seam to the same raster edges.
//!
//! Even when a vertex lies exactly on another triangle's edge in metres,
//! independently rounded screen coordinates can leave a one-pixel hole.
//! Window rows can end at jambs, and the arch has two springs and a crown
//! between the ends of much longer edges on the surrounding plaster.
use super::Vec2;

#[derive(Default)]
pub(in super::super) struct Front(Vec<([Vec2; 3], bool)>);

impl Front {
    pub(in super::super) fn add(&mut self, p: &[Vec2], ink: bool) {
        for i in 2..p.len() {
            self.0.push(([p[0], p[i - 1], p[i]], ink));
        }
    }

    pub(in super::super) fn finish(mut self, mut emit: impl FnMut([Vec2; 3], bool)) {
        if self.0.len() > 2 {
            let mut knots = Vec::with_capacity(self.0.len() * 2);
            self.stitch(0, &mut knots);
            self.stitch(1, &mut knots);
        }
        for (triangle, ink) in self.0 {
            emit(triangle, ink);
        }
    }

    // Each triangle has at most one edge on a given axis. Split that
    // edge at its neighbours' endpoints, retaining the opposite vertex.
    // The second pass handles triangles with both a horizontal and a
    // vertical seam. Neither pass creates any new vertex positions.
    fn stitch(&mut self, fixed: usize, knots: &mut Vec<Vec2>) {
        let along = 1 - fixed;
        let edge = |p: &[Vec2; 3]| (0..3).find(|&i| p[i][fixed] == p[(i + 1) % 3][fixed]);
        knots.clear();
        for (tri, _) in &self.0 {
            if let Some(i) = edge(tri) {
                knots.extend([tri[i], tri[(i + 1) % 3]]);
            }
        }
        let before =
            |a: Vec2, b: Vec2| a[fixed] < b[fixed] || (a[fixed] == b[fixed] && a[along] < b[along]);
        knots.sort_unstable_by(|a, b| {
            if a[fixed] == b[fixed] {
                a[along].total_cmp(&b[along])
            } else {
                a[fixed].total_cmp(&b[fixed])
            }
        });
        knots.dedup();
        for j in 0..self.0.len() {
            let (tri, ink) = self.0[j];
            let Some(i) = edge(&tri) else { continue };
            let (a, b, c) = (tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]);
            let reversed = a[along] > b[along];
            let (mut lo, hi) = if reversed { (b, a) } else { (a, b) };
            let first = knots.partition_point(|&p| !before(lo, p));
            for &p in knots[first..].iter().take_while(|&&p| before(p, hi)) {
                self.0
                    .push((if reversed { [p, lo, c] } else { [lo, p, c] }, ink));
                lo = p;
            }
            self.0[j].0[if reversed { (i + 1) % 3 } else { i }] = lo;
        }
    }
}
