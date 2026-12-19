//! A single closed binding. The exposed inner lips join the three page edges.
//! Flush-trimmed paperbacks skip the return altogether.
use super::*;

pub(super) struct Trim {
    pub turned: bool,
    pub paperback: bool,
    pub gauge: f32,
    pub flat: f32,
    pub crown: f32,
    pub overhang: f32,
}

/// The two boards share one unfolded outer chart. Coordinates run from
/// the back fore-edge across the spine to the front fore-edge.
struct Wrap {
    corners: [[Vec3; 8]; 2],
    count: usize,
    u: [f32; 8],
}

impl Trim {
    fn wrap(&self, size: Vec3, tf: Transform, printed: bool) -> Wrap {
        let w = size.x * 0.5;
        let d = size.z * 0.5;
        let depth = self.crown.min(d * 0.5);
        let rounded = !self.paperback && depth > 0.22 * w;
        let mid = if rounded { 3 } else { 2 };
        let count = 2 * (mid + 1);
        let flat = w * if self.paperback {
            0.50 + 0.62 * self.flat
        } else {
            self.flat
        };
        let mut section = [Vec2::ZERO; 8];
        section[0] = Vec2::new(-w, -d);
        section[1] = Vec2::new(-w, d - depth);
        if rounded {
            // An intermediate tangent between the board and the flat title field.
            section[2] = Vec2::new(-(flat + (w - flat) * 0.70), d - depth * 0.30);
        }
        section[mid] = Vec2::new(-flat, d);
        for i in 0..=mid {
            section[count - 1 - i] = Vec2::new(-section[i].x, section[i].y);
        }
        let mut corners = [[Vec3::ZERO; 8]; 2];
        for (i, &p) in section[..count].iter().enumerate() {
            corners[0][i] = tf.transform_point(point(p, 0.));
            corners[1][i] = tf.transform_point(point(p, size.y));
        }
        let mut u = [0.; 8];
        if printed {
            let [left, right] = jacket::SPINE;
            // Integrate half the symmetric shoulder only. Always land exactly
            // on the two folds, even for very thin stock.
            for i in 2..=mid {
                u[i] = u[i - 1] + section[i].distance(section[i - 1]);
            }
            let scale = (right - left) * 0.5 / (u[mid] + flat);
            for i in 1..=mid {
                let offset = u[i] * scale;
                u[i] = left + offset;
                u[count - 1 - i] = right - offset;
            }
            u[count - 1] = 1.;
        }
        Wrap { corners, count, u }
    }

    pub(super) fn build(
        &self,
        a: &mut Assembly,
        (cover, label): (Surface, &str),
        s: Vec3,
        tf: Transform,
        print: Option<usize>,
        mark: Option<stamp::Stamp>,
    ) {
        let wrap = self.wrap(s, tf, print.is_some());
        if let Some(slot) = print {
            let g = a
                .parts
                .entry((
                    Surface::PrintedPaper,
                    format!("books#finish{slot}#uv_local"),
                ))
                .or_default();
            g.reserve_first_quads(wrap.count - 1);
            for i in 0..wrap.count - 1 {
                let face = wrap.wall(i);
                let n = (face[1] - face[0]).cross(face[3] - face[0]).normalize();
                // The closed binding is symmetric. Turn the full chart
                // end for end, including both folds, without perturbing
                // the contact geometry. Both axes turn so text stays legible.
                let uv = if self.turned {
                    let k = wrap.count - 1 - i;
                    let (u, v) = (wrap.u[k], wrap.u[k - 1]);
                    [[u, 0.], [v, 0.], [v, 1.], [u, 1.]]
                } else {
                    let (u, v) = (wrap.u[i], wrap.u[i + 1]);
                    [[u, 1.], [v, 1.], [v, 0.], [u, 0.]]
                };
                g.vertex_quad(face, [n; 4], uv);
            }
        }
        // Page edges can share the paperback stock. Reserve their faces and
        // the inlay together on the first use of a finish in the assembly.
        let mut board_quads = if self.paperback { 10 } else { 20 };
        let mut page_quads = 3;
        if print.is_none() {
            board_quads += wrap.count - 1;
        }
        if let Some(stamp) = mark {
            board_quads += 3; // four borders replace one face
            if stamp.stock == cover {
                board_quads += stamp.stock_quads();
            } else {
                page_quads += stamp.stock_quads();
            }
        }
        if cover == Surface::Paper {
            board_quads += page_quads;
        }
        let g = a.part(cover, label);
        g.reserve_first_quads(board_quads);
        let middle = wrap.count / 2 - 1;
        if print.is_none() {
            for i in 0..wrap.count - 1 {
                if i == middle && mark.is_some() {
                    continue;
                }
                let face = wrap.wall(i);
                let outside = (face[1] - face[0]).cross(face[3] - face[0]);
                g.metric_quad(face, outside);
            }
        }
        let w = s.x * 0.5 - self.gauge;
        let z = s.z * 0.5 - self.crown.min(s.z * 0.25);
        // Each board's open edge follows tail, fore-edge and head in that order.
        let edge = |x, reveal: f32| {
            let front = -s.z * 0.5 + reveal;
            let top = s.y - reveal;
            [(reveal, z), (reveal, front), (top, front), (top, z)]
                .map(|(y, z)| tf.transform_point(Vec3::new(x, y, z)))
        };
        let board = [edge(-w, 0.), edge(w, 0.)];
        let pages = if self.paperback {
            board
        } else {
            let inset = self.overhang.min(s.y.min(s.z) * 0.20);
            [edge(-w, inset), edge(w, inset)]
        };
        let normals = [Vec3::NEG_Y, Vec3::NEG_Z, Vec3::Y].map(|n| tf.rotation * n);
        for side in 0..2 {
            let mut outside = wrap.wall(if side == 0 { 0 } else { wrap.count - 2 });
            if side == 0 {
                outside.swap(0, 1);
                outside.swap(2, 3);
            }
            let inside = tf.rotation * if side == 0 { Vec3::X } else { Vec3::NEG_X };
            for (i, n) in normals.into_iter().enumerate() {
                g.metric_quad(strip(outside, board[side], i), n);
                if !self.paperback {
                    g.metric_quad(strip(board[side], pages[side], i), inside);
                }
            }
        }
        for (k, end) in [0, 3].into_iter().enumerate() {
            let mut cap = wrap.corners[k];
            cap[0] = board[0][end];
            cap[wrap.count - 1] = board[1][end];
            crown_cap(g, &cap[..wrap.count], tf.rotation, k == 1);
            if !self.paperback {
                g.metric_quad(
                    [board[0][end], board[1][end], pages[1][end], pages[0][end]],
                    normals[1],
                );
            }
        }
        let paper = a.part(Surface::Paper, label);
        paper.reserve_first_quads(page_quads);
        for (i, n) in normals.into_iter().enumerate() {
            paper.metric_quad(strip(pages[0], pages[1], i), n);
        }
        if let Some(stamp) = mark {
            stamp.draw(a, (cover, label), tf, wrap.wall(middle));
        }
    }
}

impl Wrap {
    fn wall(&self, i: usize) -> [Vec3; 4] {
        [
            self.corners[0][i],
            self.corners[0][i + 1],
            self.corners[1][i + 1],
            self.corners[1][i],
        ]
    }
}

fn strip(a: [Vec3; 4], b: [Vec3; 4], i: usize) -> [Vec3; 4] {
    [a[i], a[i + 1], b[i + 1], b[i]]
}

// Close the crown across the two board gauges and the intervening width.
// The three collinear segments at the hinge must all survive triangulation.
fn crown_cap(g: &mut Geometry, p: &[Vec3], rotation: Quat, top: bool) {
    let base = g.positions.len() as u32;
    let sign = if top { 1. } else { -1. };
    let normal = rotation * (Vec3::Y * sign);
    let u = rotation * Vec3::X;
    let v = normal.cross(u);
    for &q in p {
        g.positions.push(q.to_array());
        g.normals.push(normal.to_array());
        g.uvs.push([q.dot(u), q.dot(v)]);
    }
    let mut triangle = |a, b, c| {
        let ids = if top { [a, b, c] } else { [c, b, a] };
        g.indices.extend(ids.map(|i| base + i));
    };
    let last = p.len() as u32 - 1;
    let mid = last / 2;
    for i in 1..mid {
        triangle(0, i, i + 1);
        triangle(last, last - i - 1, last - i);
    }
    triangle(0, mid, mid + 1);
    triangle(0, mid + 1, last);
}
