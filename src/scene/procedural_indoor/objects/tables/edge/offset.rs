//! Parallel offsets of the convex stock, including tapered tops. Every
//! successive ring retains the same order and number of boundary samples.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Corner {
    pub outer: Vec2,
    pub miter: Vec2,
    pub normal: Vec2,
    pub along: f32,
    pub face: Vec2,
}

pub(super) struct Perimeter {
    pub corners: Vec<Corner>,
    pub length: f32,
    pub limit: f32,
}

impl Perimeter {
    pub fn new(outline: &[Vec2]) -> Self {
        let mut corners = Vec::with_capacity(outline.len());
        let mut length = 0.;
        let mut prev = -(outline[0] - outline[outline.len() - 1]).perp().normalize();
        for (&p, &q) in outline.iter().zip(outline.iter().cycle().skip(1)) {
            let span = q - p;
            let len = span.length();
            let next = -span.perp() / len;
            let sum = prev + next;
            let miter = sum / (1. + prev.dot(next));
            corners.push(Corner {
                outer: p,
                miter,
                normal: sum.normalize(),
                along: length,
                face: p,
            });
            length += len;
            prev = next;
        }
        // At offset d the side e becomes e - d * (m_next - m_prev).
        // Keep at least one quarter of even the shortest corner facet.
        // An unrestricted offset can reverse a facet on a tight radius.
        let mut limit = 0.012_f32;
        for (a, b) in corners.iter().zip(corners.iter().cycle().skip(1)) {
            let e = b.outer - a.outer;
            let shrink = e.dot(b.miter - a.miter);
            if shrink > 0. {
                limit = limit.min(0.75 * e.length_squared() / shrink);
            }
        }
        Self {
            corners,
            length,
            limit,
        }
    }

    pub fn face(&mut self, run: f32) -> Vec<Vec2> {
        self.corners
            .iter_mut()
            .map(|c| {
                c.face = c.outer - c.miter * run;
                c.face
            })
            .collect()
    }

    /// Interpolate each chart seam once. Both adjacent boards and every
    /// edge strip then use that exact vertex, even on the closing segment.
    pub fn split(&mut self, cuts: &[timber::Cut], across: Vec2) {
        if cuts.len() < 2 {
            return;
        }
        let mut split = Vec::with_capacity(self.corners.len() + 2 * (cuts.len() - 1));
        for (i, &a) in self.corners.iter().enumerate() {
            let mut b = self.corners[(i + 1) % self.corners.len()];
            if i + 1 == self.corners.len() {
                b.along = self.length;
            }
            split.push(a);
            let (lo, hi) = (a.face.dot(across), b.face.dot(across));
            let begin = split.len();
            for cut in &cuts[..cuts.len() - 1] {
                let x = cut.end;
                if x <= lo.min(hi) || x >= lo.max(hi) {
                    continue;
                }
                let t = (x - lo) / (hi - lo);
                let mut face = a.face.lerp(b.face, t);
                if across == Vec2::X {
                    face.x = x
                } else {
                    face.y = x
                }
                split.push(Corner {
                    outer: a.outer.lerp(b.outer, t),
                    miter: a.miter.lerp(b.miter, t),
                    normal: a.normal.lerp(b.normal, t).normalize(),
                    face,
                    along: a.along + (b.along - a.along) * t,
                });
            }
            if lo > hi {
                split[begin..].reverse();
            }
        }
        self.corners = split;
    }
}
