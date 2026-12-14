//! Inlay a shelf mark in a plain spine. A single flat face is replaced,
//! with matching vertices along the lettering and the stock beneath it.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Stamp {
    pub stock: Surface,
    pub ink: Surface,
    pub ys: [f32; 2],
    pub glyph: [u8; 5],
}

impl Stamp {
    fn ink_cells(self) -> usize {
        self.glyph.iter().map(|b| b.count_ones() as usize).sum()
    }

    // Ten quads worth of border fans plus the unpainted cells.
    pub(super) fn stock_quads(self) -> usize {
        10 + 15 - self.ink_cells()
    }

    pub(super) fn draw(
        self,
        a: &mut Assembly,
        (cover, label): (Surface, &str),
        tf: Transform,
        face: [Vec3; 4],
    ) {
        let x = tf.rotation * Vec3::X;
        let y = tf.rotation * Vec3::Y;
        let normal = tf.rotation * Vec3::Z;
        let width = face[0].distance(face[1]);
        let center = (face[0] + face[1]) * 0.5;
        let at = |u: f32, v: f32| center + x * u + y * v;
        let [low, high] = self.ys;
        let half = 0.42 * width;
        let border = [
            at(-half, low),
            at(half, low),
            at(half, high),
            at(-half, high),
        ];
        let g = a.part(cover, label);
        for i in 0..4 {
            let j = (i + 1) % 4;
            g.metric_quad([face[i], face[j], border[j], border[i]], normal);
        }
        let step = (half * 0.4).min((high - low) / 7.);
        let origin = (low + high) * 0.5 - 2.5 * step;
        let points: [Vec3; 28] = std::array::from_fn(|i| {
            if i < 24 {
                at(
                    ((i % 4) as f32 - 1.5) * step,
                    origin + (i / 4) as f32 * step,
                )
            } else {
                border[i - 24]
            }
        });

        // Keep one indexed lattice per ink. Border fans retain every cell
        // corner without splitting the vertical seams of the book.
        for (paint, part) in [(false, (self.stock, label)), (true, (self.ink, "books"))] {
            let g = a.part(part.0, part.1);
            if paint && g.positions.capacity() == 0 {
                g.reserve_mesh(24, 6 * self.ink_cells());
            }
            let mut ids = [u32::MAX; 28];
            let mut triangle = |tri: [usize; 3]| {
                for i in tri {
                    if ids[i] == u32::MAX {
                        ids[i] = g.positions.len() as u32;
                        let p = points[i];
                        g.positions.push(p.to_array());
                        g.normals.push(normal.to_array());
                        g.uvs.push([p.dot(x), p.dot(y)]);
                    }
                    g.indices.push(ids[i]);
                }
            };
            if !paint {
                for (i, side) in [
                    &[0, 1, 2, 3][..],
                    &[3, 7, 11, 15, 19, 23],
                    &[23, 22, 21, 20],
                    &[20, 16, 12, 8, 4, 0],
                ]
                .into_iter()
                .enumerate()
                {
                    triangle([24 + i, 24 + (i + 1) % 4, side[side.len() - 1]]);
                    for edge in side.windows(2) {
                        triangle([24 + i, edge[1], edge[0]]);
                    }
                }
            }
            for (row, bits) in self.glyph.into_iter().rev().enumerate() {
                for col in 0..3 {
                    if (bits & (4 >> col) != 0) == paint {
                        let i = row * 4 + col;
                        triangle([i, i + 1, i + 5]);
                        triangle([i, i + 5, i + 4]);
                    }
                }
            }
        }
    }
}
