//! Simple monotone cuts. Adjacent colours use exactly the same vertices,
//! including the inner ends of the strips in the rounded margin.
use super::*;

struct Row {
    points: [Vec2; 6],
    mark: u8,
}

pub(super) struct Panel {
    rim: [Vec2; 16],
    half: Vec2,
    top: f32,
    depth: f32,
    rows: Vec<Row>,
}
impl Panel {
    pub(super) fn new(rim: [Vec2; 16], margin: f32, top: f32, depth: f32) -> Self {
        // The corner arcs terminate at these two straight spans.
        let half = Vec2::new(rim[3].x, rim[0].y) * (1. - margin);
        Self {
            rim,
            half,
            top,
            depth,
            rows: Vec::with_capacity(15),
        }
    }
    pub(super) fn horizontal(&mut self, z: f32, [a, b, c, d]: [f32; 4], mark: u8) {
        self.row([-1., a, b, c, d, 1.].map(|x| Vec2::new(x, z)), mark);
    }
    pub(super) fn row(&mut self, points: [Vec2; 6], mark: u8) {
        self.rows.push(Row {
            points: points.map(|p| p * self.half),
            mark,
        });
    }
    pub(super) fn emit(&self, g: &mut Geometry, ink: bool) {
        let mut vertex = |p: Vec2| {
            let uv = Vec2::new(p.x, p.y + self.depth);
            let index = g.positions.len() as u32;
            g.positions.push([uv.x, self.top, uv.y]);
            g.uvs.push(uv.to_array());
            g.normals.push(Vec3::Y.to_array());
            index
        };
        let rim = (!ink).then(|| self.rim.map(&mut vertex));
        let last = self.rows.len() - 1;
        let mut prev = [0; 6];
        for (j, row) in self.rows.iter().enumerate() {
            let used = |i: usize| {
                self.rows
                    .get(i)
                    .map_or(0, |r| if ink { r.mark } else { !r.mark })
            };
            let sides = used(j) | used(j + 1);
            let top = std::array::from_fn::<_, 6, _>(|k| {
                if (sides | sides << 1) & (1 << k) != 0
                    || (!ink && (j == 0 || j == last || k == 0 || k == 5))
                {
                    vertex(row.points[k])
                } else {
                    u32::MAX
                }
            });
            if j > 0 {
                for k in 0..5 {
                    if used(j) & (1 << k) != 0 {
                        let (a, b, c, d) = (prev[k], prev[k + 1], top[k + 1], top[k]);
                        g.indices.extend([a, d, c, a, c, b]);
                    }
                }
            }
            if let Some(edge) = rim {
                // Connect each corner to one point, the four straight
                // segments to the corresponding polylines. No T joints.
                let mut arc = |i: usize, inner| {
                    for k in i..i + 3 {
                        g.indices.extend([inner, edge[k + 1], edge[k]]);
                    }
                };
                if j == 0 {
                    arc(8, top[0]);
                    arc(12, top[5]);
                    g.indices.extend([edge[11], top[5], edge[12]]);
                    for k in 0..5 {
                        g.indices.extend([edge[11], top[k], top[k + 1]]);
                    }
                } else if j == last {
                    arc(0, top[5]);
                    arc(4, top[0]);
                    g.indices.extend([edge[3], top[0], edge[4]]);
                    for k in 0..5 {
                        g.indices.extend([edge[3], top[k + 1], top[k]]);
                    }
                }
                if j > 0 {
                    g.indices
                        .extend([edge[7], top[0], prev[0], edge[15], prev[5], top[5]]);
                }
                if j == last {
                    g.indices.extend([edge[15], top[5], edge[0]]);
                }
                if j == 0 {
                    g.indices.extend([edge[7], top[0], edge[8]]);
                }
            }
            prev = top;
        }
    }
}
