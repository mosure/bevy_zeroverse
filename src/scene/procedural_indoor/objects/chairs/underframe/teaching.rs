//! The existing bearings, writing-arm mount and back stays fix the upper
//! stations. Fit lower hardware between those stations and the reserved floor.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub(crate) struct Tube {
    pub(super) radius_m: f32,
    bend_m: f32,
    front: f32,
    rear: f32,
    pub(super) flare_m: f32,
    pub(crate) cantilever: bool,
}

impl Tube {
    pub(super) fn sample(r: &mut impl Rng) -> Self {
        let cantilever = r.random_bool(0.32);
        Self {
            radius_m: if cantilever {
                r.random_range(0.013..0.016)
            } else {
                r.random_range(0.0105..0.0145)
            },
            front: r.random_range(0.385..0.523),
            rear: r.random_range(0.434..0.542),
            flare_m: r.random_range(0.003..0.033),
            bend_m: r.random_range(0.031..0.048),
            cantilever,
        }
    }

    pub(in super::super) fn front_reach(self, depth: f32) -> f32 {
        depth * self.front
    }

    fn build(self, a: &mut Assembly, p: &TeachingSeat, glide: Glide, at: Vec3) {
        let foot_x = at.x + self.flare_m;
        let radius = self.radius_m;
        let front = -self.front_reach(p.seat_depth);
        let rear = p.seat_depth * self.rear;
        let corner = -0.28 * p.seat_depth;
        let r = self.bend_m;
        let pt = |y, z| Vec3::new(0., y, z);
        let h = at.y;
        let y = glide.height_m - 0.002;
        let mut g = Geometry::default();
        let soles = if self.cantilever {
            // Floor return has a real bend and a straight bearing section.
            // Leave a tangent before each glide so it meets the tube at full radius.
            let low = y + radius;
            let toe = front + r;

            g.tube(
                &[
                    pt(low, rear),
                    pt(low, toe + 0.01),
                    pt(low, toe),
                    pt(low + 0.293 * r, front + 0.293 * r),
                    pt(low + r, front),
                    pt(h - r, corner - r),
                    pt(h - 0.293 * r, corner - 0.707 * r),
                    pt(h, corner),
                    pt(h, at.z),
                ],
                radius,
                10,
            );
            [toe + 0.026, rear - 0.018]
        } else {
            // Build each side in place below, since the outward rake reverses.
            [front, rear]
        };
        let shoe = glide.mesh();
        for sign in [-1., 1.] {
            let x = sign * at.x;
            let f = sign * foot_x;
            let frame = a.part(p.frame_stock, "chair");
            if self.cantilever {
                frame.append_translated(&g, Vec3::X * x, Vec2::ZERO);
            } else {
                frame.tube(
                    &[
                        Vec3::new(f, y, front),
                        Vec3::new(x, h - r, corner - r),
                        Vec3::new(x, h - 0.293 * r, corner - 0.707 * r),
                        Vec3::new(x, h, corner),
                        Vec3::new(x, h, at.z),
                        Vec3::new(x, h - 0.293 * r, at.z + 0.707 * r),
                        Vec3::new(x, h - r, at.z + r),
                        Vec3::new(f, y, rear),
                    ],
                    radius,
                    10,
                );
            }
            let rubber = a.part(Surface::Rubber, "chair");
            for z in soles {
                rubber.append_translated(&shoe, Vec3::new(f, 0., z), Vec2::ZERO);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub(crate) struct Standard {
    pub plate_m: Vec3,
    section_m: Vec2,
    rake_m: f32,
    bolt_radius_m: f32,
}

impl Standard {
    pub(super) fn sample(r: &mut impl Rng) -> Self {
        Self {
            plate_m: Vec3::new(
                r.random_range(0.056..0.082),
                r.random_range(0.010..0.022),
                r.random_range(0.14..0.218),
            ),
            section_m: Vec2::new(r.random_range(0.025..0.035), r.random_range(0.037..0.065)),
            rake_m: r.random_range(0.006..0.106),
            bolt_radius_m: r.random_range(0.006..0.0095),
        }
    }

    fn build(self, a: &mut Assembly, p: &TeachingSeat, at: Vec3, beam_y: f32) -> f32 {
        let size = self.plate_m;
        let z = (at.z - self.rake_m).min((p.depth_metres - size.z) * 0.5 - 0.002);
        let root = Vec3::new(0., size.y - 0.002, z);
        let mut side = Geometry::default();
        side.cuboid(size, 0.003, Transform::from_xyz(0., size.y * 0.5, z));
        let half = self.section_m * 0.5;
        post(&mut side, root, at.with_x(0.), half, half, true);
        let mut head = Geometry::default();
        let r = self.bolt_radius_m;
        head.lathe(
            &[(0., -0.001), (r, -0.001), (r, 0.005), (0., 0.005)],
            6,
            Transform::IDENTITY,
        );
        for x in [-at.x, at.x] {
            a.part(p.frame_stock, "chair")
                .append_translated(&side, Vec3::X * x, Vec2::ZERO);
            let bolts = a.part(Surface::Metal, "chair");
            for end in [-1., 1.] {
                bolts.append_translated(
                    &head,
                    Vec3::new(x, size.y, z + end * size.z * 0.37),
                    Vec2::ZERO,
                );
            }
        }
        root.lerp(at, (beam_y - root.y) / (at.y - root.y)).z
    }
}

impl Support {
    pub(in super::super) fn teaching(
        self,
        a: &mut Assembly,
        p: &TeachingSeat,
        at: Vec3,
        beam_y: f32,
    ) -> f32 {
        match self {
            Self::Standard(fit) => fit.build(a, p, at, beam_y),
            Self::Classroom { glide, tube } => {
                tube.build(a, p, glide, at.with_y(beam_y));
                at.z
            }
            _ => unreachable!("teaching seats only have tube frames or floor standards"),
        }
    }
}
