//! Indexed planar faces. Each side of a rectangular opening stays a single
//! edge even where neighboring cutouts have different widths and heights.
use super::*;

struct Sheet<'a> {
    g: &'a mut Geometry,
    z: f32,
}

impl Sheet<'_> {
    fn vertex(&mut self, p: Vec2) -> u32 {
        let index = self.g.positions.len() as u32;
        self.g.positions.push(p.extend(self.z).to_array());
        self.g.normals.push(Vec3::Z.to_array());
        self.g.uvs.push(p.to_array());
        index
    }

    fn quad(&mut self, [a, b, c, d]: [u32; 4]) {
        self.g.indices.extend([a, b, c, a, c, d]);
    }

    // Bridge the outer edge to the ordered chain of cut edges. Anchor the
    // middle triangle at the nearer lip so the fans stay inside the panel
    // for staggered blade lengths and paired switch/USB openings.
    fn bridge(&mut self, ends: [u32; 2], cuts: &[[u32; 4]], top: bool) {
        let at = |i: usize| cuts[i / 2][if top { 3 - i % 2 } else { i % 2 }];
        let mut pivot = 1;
        if cuts.len() == 2 {
            let y = |i| self.g.positions[at(i) as usize][1];
            let next_is_nearer = if top { y(2) > y(1) } else { y(2) < y(1) };
            if next_is_nearer {
                pivot = 2;
            }
        }
        let [l, r] = ends;
        let mid = at(pivot);
        self.g
            .indices
            .extend(if top { [l, mid, r] } else { [l, r, mid] });
        for i in 0..2 * cuts.len() - 1 {
            let v = ends[usize::from(i >= pivot)];
            let (a, b) = (at(i), at(i + 1));
            self.g
                .indices
                .extend(if top { [v, a, b] } else { [v, b, a] });
        }
    }
}

/// Each row is ordered left to right. Rows are ordered from the bottom up.
/// Inset only the internal joins, so no cut introduces a T on a sidewall.
pub(super) fn panel(g: &mut Geometry, outline: Rect, z: f32, rows: &[&[Rect]]) {
    let mut s = Sheet { g, z };
    let [bl, br, tr, tl] = outline.corners().map(|p| s.vertex(p));
    let mut low = [bl, br];
    for (row, &openings) in rows.iter().enumerate() {
        let high = if let Some(next) = rows.get(row + 1) {
            let below = openings
                .iter()
                .map(|p| p.hi.y)
                .fold(f32::NEG_INFINITY, f32::max);
            let above = next.iter().map(|p| p.lo.y).fold(f32::INFINITY, f32::min);
            debug_assert!(above > below);
            let y = 0.5 * (below + above);
            [outline.lo.x + 0.00015, outline.hi.x - 0.00015].map(|x| s.vertex(Vec2::new(x, y)))
        } else {
            [tl, tr]
        };
        if row > 0 {
            s.g.indices
                .extend([bl, low[0], high[0], br, high[1], low[1]]);
        }
        let mut slots = [[0; 4]; 3];
        let cuts = &mut slots[..openings.len()];
        for (cut, h) in cuts.iter_mut().zip(openings) {
            *cut = h.corners().map(|p| s.vertex(p));
        }
        let first = cuts[0];
        let last = cuts[cuts.len() - 1];
        s.quad([low[0], first[0], first[3], high[0]]);
        s.quad([last[1], low[1], high[1], last[2]]);
        for pair in cuts.windows(2) {
            s.quad([pair[0][1], pair[1][0], pair[1][3], pair[0][2]]);
        }
        s.bridge(low, cuts, false);
        s.bridge(high, cuts, true);
        low = high;
    }
}

/// Connect a round opening to four unsplit edges, or reverse the winding
/// for a rectangular island inside a circular recess. The ground contact
/// has a semicircular crown and a straight lower half.
pub(super) fn collar<const N: usize>(
    g: &mut Geometry,
    rect: Rect,
    ring: [Vec2; N],
    z: f32,
    inside: bool,
) {
    let mut s = Sheet { g, z };
    let square = rect.corners().map(|p| s.vertex(p));
    let rim = ring.map(|p| s.vertex(p));
    let quarters = if N == GROUND { 2 } else { 4 };
    let step = if N == GROUND { (N - 3) / 2 } else { N / 4 };
    let mut wedge = |a, b, c| {
        s.g.indices
            .extend(if inside { [a, c, b] } else { [a, b, c] })
    };
    for i in 0..quarters {
        let anchor = square[(i + 2) % 4];
        wedge(square[(i + 1) % 4], anchor, rim[i * step]);
        for k in i * step..(i + 1) * step {
            wedge(anchor, rim[(k + 1) % N], rim[k]);
        }
    }
    if N == GROUND {
        s.quad([square[3], square[0], rim[N - 2], rim[N - 3]]);
        s.quad([square[0], square[1], rim[N - 1], rim[N - 2]]);
        s.g.indices.extend([square[1], rim[0], rim[N - 1]]);
    }
}

pub(super) fn cap(g: &mut Geometry, outline: &[Vec2], z: f32, front: bool) {
    let base = g.positions.len() as u32;
    let normal = if front { Vec3::Z } else { Vec3::NEG_Z };
    for &p in outline {
        g.positions.push(p.extend(z).to_array());
        g.normals.push(normal.to_array());
        g.uvs.push(p.to_array());
    }
    for i in 1..outline.len() as u32 - 1 {
        let b = base + i;
        g.indices.extend(if front {
            [base, b, b + 1]
        } else {
            [base, b + 1, b]
        });
    }
}
