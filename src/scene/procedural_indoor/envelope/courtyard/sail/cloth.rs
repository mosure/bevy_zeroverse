use super::*;

const N: usize = 8;
const POINTS: usize = (N + 1) * (N + 2) / 2;
const TRIS: usize = N * N;
const fn at(i: usize, j: usize) -> usize {
    i * (2 * N + 3 - i) / 2 + j
}

const fn surface(up: bool) -> [u32; TRIS * 3] {
    let mut index = [0; TRIS * 3];
    let mut k = 0;
    let mut i = 0;
    while i < N {
        let mut j = 0;
        while i + j < N {
            let a = at(i, j) as u32;
            let b = at(i + 1, j) as u32;
            index[k] = a;
            index[k + 1] = if up { a + 1 } else { b };
            index[k + 2] = if up { b } else { a + 1 };
            k += 3;
            if i + j + 1 < N {
                index[k] = b;
                index[k + 1] = if up { a + 1 } else { b + 1 };
                index[k + 2] = if up { b + 1 } else { a + 1 };
                k += 3;
            }
            j += 1;
        }
        i += 1;
    }
    assert!(k == index.len());
    index
}

impl Sail {
    fn cloth(&self, i: usize, j: usize) -> Vec3 {
        let w = Vec3::new((N - i - j) as f32, i as f32, j as f32) / N as f32;
        let span = w.yzx() * w.zxy();
        // A concave cut along each edge and a shallow sag in the field.
        // Corners remain exactly on their cable terminations.
        let b = w * (1. - self.cut * span.element_sum()) + self.cut * span;
        self.tips[0] * b.x + self.tips[1] * b.y + self.tips[2] * b.z
            - Vec3::Y * (3. * self.dip * span.element_sum())
    }

    fn edge(&self) -> [Vec3; 3 * N] {
        std::array::from_fn(|i| match i / N {
            0 => self.cloth(i, 0),
            1 => self.cloth(N - i % N, i % N),
            _ => self.cloth(0, N - i % N),
        })
    }

    pub(super) fn canvas(&self, g: &mut Geometry) {
        let mut p = [Vec3::ZERO; POINTS];
        for i in 0..=N {
            for j in 0..=N - i {
                p[at(i, j)] = self.cloth(i, j);
            }
        }
        let lens = p.map(|p| (p - self.tips[0]).xz().to_array());
        let lift = Vec3::Y * GAUGE;
        append_patch(g, p, lens, &const { surface(false) });
        append_patch(g, p.map(|v| v + lift), lens, &const { surface(true) });
        let hem = self.edge();
        for i in 0..hem.len() {
            let a = hem[i];
            let b = hem[(i + 1) % hem.len()];
            g.metric_quad([a, b, b + lift, a + lift], Vec3::Y.cross(b - a).normalize());
        }
    }

    pub(crate) fn plan_area(&self) -> f32 {
        polygon::area(&self.edge().map(|p| p.xz()))
    }

    /// Meter the projected outline inside both slab lips. Very low angles
    /// may fold the projection. The renderer traces the mesh in all cases.
    pub(in super::super) fn shadow_area(&self, slope: Vec2, lo: Vec2, hi: Vec2) -> f32 {
        if hi.cmple(lo).any() {
            return 0.;
        }
        let footprint = self.edge().map(|p| p.xz() - slope * (p.y - 0.75));
        // The tensioned edges bow *inwards*. Taking the convex hull here
        // would meter the uncut triangular stock in place of the sail.
        polygon::clipped_area(&footprint, lo, hi) as f32
    }
}
