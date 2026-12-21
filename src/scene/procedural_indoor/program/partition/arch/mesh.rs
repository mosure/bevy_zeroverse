use super::*;
use crate::scene::procedural_indoor::{geometry::Geometry, objects::Assembly};

/// Two ends of a strip, in traversing order up the left jamb, over the arch
/// and down the right. The cut normals are analytic even at the spring.
#[derive(Clone, Copy)]
struct Edge {
    inside: Vec3,
    outside: Vec3,
    inward: Vec3,
    outward: Vec3,
    along: f32,
}

impl Arch {
    pub(in super::super) fn build(self, w: &Partition, height: f32, a: &mut Assembly) {
        let base = w.position(w.door_center, 0.);
        let x = if w.axis == 0 { Vec3::Z } else { Vec3::X };
        let z = x.cross(Vec3::Y);
        let world = |p: Vec2| x * p.x + Vec3::Y * p.y;
        let half = w.thickness * 0.5;
        let face = half + self.lining.map_or(0., |l| l.projection);
        let make = |dir: Vec2, spring: f32| {
            let position = |r: Vec2| base + world(dir * r) + Vec3::Y * spring;
            let normal = |r: Vec2| world((dir / r).normalize());
            Edge {
                inside: position(self.inner),
                outside: position(self.outer),
                inward: -normal(self.inner),
                outward: normal(self.outer),
                along: 0.,
            }
        };
        let wall = a.part(Surface::Paint, "wall");
        // The head and the two faces form one skin. Adjacent wedges share
        // their edge exactly. Never cap the joins between consecutive cuts.
        let radius = x * self.outer.x;
        let top = base + Vec3::Y * height;
        let n = z * half;
        wall.metric_quad(
            [
                top - radius - n,
                top + radius - n,
                top + radius + n,
                top - radius + n,
            ],
            Vec3::Y,
        );
        // Adjacent glazed bays can be shallower than this wall. Return the
        // exposed sides all the way to the mating face of the next post.
        for sign in [-1., 1.] {
            let head = top + sign * radius;
            let foot = head.with_y(self.spring);
            wall.metric_quad([foot - n, foot + n, head + n, head - n], sign * x);
        }
        let at = |d: Vec2| make(d, self.spring);
        let shoulder = base + Vec3::Y * self.spring;
        let mut previous = shoulder - radius;
        for &d in &arc()[1..] {
            let b = shoulder + world(d * self.outer);
            for sign in [-1., 1.] {
                let [lo, hi] = [previous, b].map(|p| p + sign * n);
                let points = [lo, hi, hi.with_y(height), lo.with_y(height)];
                let uv = points.map(|p| [(p - base).dot(x), -p.y]);
                face_quad(wall, points, sign * z, uv, sign);
            }
            previous = b;
        }
        let (material, label) = self
            .lining
            .map_or((Surface::Paint, "wall"), |l| (l.finish, "door_frame"));
        let rim = a.part(material, label);
        for sign in [-1., 1.] {
            let bottom = base + sign * radius;
            let upper = bottom + Vec3::Y * self.spring;
            rim.metric_quad([bottom - n, bottom + n, upper + n, upper - n], sign * x);
        }
        let mut p = make(Vec2::NEG_X, 0.);
        let path = arc().iter().copied().map(at).chain([make(Vec2::X, 0.)]);
        for mut q in path {
            q.along = p.along + p.inside.distance(q.inside);
            let path_uv = |edge: Edge, u: f32| {
                let origin = self.lining.map_or(Vec2::ZERO, |l| l.uv);
                (origin + Vec2::new(u, edge.along)).to_array()
            };
            let depth = z * face;
            rim.vertex_quad(
                [
                    p.inside - depth,
                    q.inside - depth,
                    q.inside + depth,
                    p.inside + depth,
                ],
                [p.inward, q.inward, q.inward, p.inward],
                [
                    path_uv(p, -face),
                    path_uv(q, -face),
                    path_uv(q, face),
                    path_uv(p, face),
                ],
            );
            for sign in [-1., 1.] {
                let front = sign * depth;
                let points = [
                    p.inside + front,
                    q.inside + front,
                    q.outside + front,
                    p.outside + front,
                ];
                let uv = if self.lining.is_some() {
                    let width = |e: Edge| face + e.inside.distance(e.outside);
                    [
                        path_uv(p, sign * face),
                        path_uv(q, sign * face),
                        path_uv(q, sign * width(q)),
                        path_uv(p, sign * width(p)),
                    ]
                } else {
                    points.map(|v| [(v - base).dot(x), -v.y])
                };
                face_quad(rim, points, sign * z, uv, sign);
                if self.lining.is_some() {
                    // Only the projection beyond the plaster exposes the
                    // outer edge. A buried cap here would duplicate the wall.
                    let (near, far) = if sign > 0. { (n, depth) } else { (-depth, -n) };
                    let start = |e: Edge| face + e.inside.distance(e.outside);
                    let at_depth =
                        |e: Edge, d: Vec3| path_uv(e, sign * (start(e) + face - d.length()));
                    rim.vertex_quad(
                        [
                            p.outside + near,
                            p.outside + far,
                            q.outside + far,
                            q.outside + near,
                        ],
                        [p.outward, p.outward, q.outward, q.outward],
                        [
                            at_depth(p, near),
                            at_depth(p, far),
                            at_depth(q, far),
                            at_depth(q, near),
                        ],
                    );
                }
            }
            p = q;
        }
    }
}

fn face_quad(
    g: &mut Geometry,
    mut points: [Vec3; 4],
    normal: Vec3,
    mut uv: [[f32; 2]; 4],
    sign: f32,
) {
    if sign < 0. {
        points.reverse();
        uv.reverse();
    }
    g.vertex_quad(points, [normal; 4], uv);
}
