use super::*;

mod paper_bag;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Pack {
    Gable,
    Tub,
    Carton,
    PaperBag,
    Can,
    Bottle,
}

/// Two independent lot-level tooling variations. Zero reproduces the original
/// container. All folds and turned sections still meet at the same boundaries.
#[derive(Clone, Copy, Default)]
pub(super) struct PackageShape {
    pub body: f32,
    pub closure: f32,
    /// Chilled products have their own paper and polymer finishes.
    pub chilled: bool,
    /// Coordinate at the center of the aisle-facing label. None replays
    /// the archived wrap, with its print seam on local +X.
    pub front_u: Option<f32>,
}

impl Pack {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Gable => "gable carton",
            Self::Tub => "tub",
            Self::Carton => "carton",
            Self::PaperBag => "paper bag",
            Self::Can => "can",
            Self::Bottle => "bottle",
        }
    }
    pub(super) fn face(self) -> (Surface, &'static str) {
        match self {
            Self::Gable => (Surface::Paper, "drink_container"),
            Self::Tub => (Surface::Plastic, "food"),
            Self::Carton | Self::PaperBag => (Surface::Paper, "food"),
            Self::Can => (Surface::Metal, "drink_container"),
            Self::Bottle => (Surface::Plastic, "drink_container"),
        }
    }
    pub(super) fn size(self, pitch: f32, clear: f32, r: &mut ChaCha8Rng) -> Vec3 {
        let (width, h, depth) = match self {
            Self::Gable => {
                let d = r.random_range(0.061_f32..0.097).min(pitch * 0.78);
                (d, r.random_range(0.15..0.249), d)
            }
            Self::Tub => {
                let d = r.random_range(0.085_f32..0.147).min(pitch * 0.78);
                (d, r.random_range(0.055..0.108), d)
            }
            Self::Carton => (
                r.random_range(0.105_f32..0.208),
                r.random_range(0.15_f32..0.294),
                r.random_range(0.052..0.117),
            ),
            Self::PaperBag => (
                r.random_range(0.093..0.166),
                r.random_range(0.143..0.25),
                r.random_range(0.052..0.103),
            ),
            Self::Can => {
                let d = r.random_range(0.061..0.082);
                (d, r.random_range(0.103..0.165), d)
            }
            Self::Bottle => {
                let d = r.random_range(0.065..0.094);
                (d, r.random_range(0.185..0.286), d)
            }
        };
        Vec3::new(width.min(pitch * 0.88), h.min(clear * 0.92), depth)
    }
    pub(super) fn build(self, a: &mut Assembly, base: Vec3, size: Vec3, yaw: f32, print: &str) {
        self.build_shaped(a, base, size, yaw, print, PackageShape::default());
    }

    pub(super) fn build_shaped(
        self,
        a: &mut Assembly,
        base: Vec3,
        size: Vec3,
        yaw: f32,
        print: &str,
        shape: PackageShape,
    ) {
        let (surface, class) = self.face();
        let rot = Quat::from_rotation_y(yaw);
        let tf = Transform::from_translation(base).with_rotation(rot);
        if matches!(self, Self::Gable) {
            return gable(a, size, tf, print, shape);
        }
        if matches!(self, Self::Tub) {
            return tub(a, size, tf, print, shape);
        }
        if matches!(self, Self::PaperBag) {
            return paper_bag::build(a, size, tf, print);
        }
        if matches!(self, Self::Carton) {
            a.part(surface, print).mapped_cuboid(
                size,
                0.,
                Transform::from_translation(base + Vec3::Y * (size.y * 0.5)).with_rotation(rot),
                |normal, _, _, du, dv, _| {
                    move |x, y| {
                        // A single wrap with a wordmark, side seam and nutrition panel.
                        let interval = if normal.z > 0.5 {
                            (0.03, 0.62)
                        } else if normal.z < -0.5 {
                            (0.65, 0.99)
                        } else {
                            (0.57, 0.74)
                        };
                        Vec2::new(
                            interval.0 + (x + du) / (2. * du) * (interval.1 - interval.0),
                            0.5 - y / (2. * dv),
                        )
                    }
                },
            );
            return;
        }
        let (r, h) = (size.x * 0.5, size.y);
        let bottle = matches!(self, Self::Bottle);
        let (low, high) = if bottle {
            (
                h * (0.15 + 0.045 * shape.body),
                h * (0.72 + 0.09 * shape.body),
            )
        } else {
            (h * 0.055, h * 0.943)
        };
        let skin = if bottle {
            Surface::Plastic
        } else {
            Surface::Metal
        };
        let body = a.part(skin, class);
        let segments = 12;
        body.lathe(&[(0., 0.), (r * 0.88, 0.), (r, low)], segments, tf);
        if bottle {
            let neck = 0.42 + 0.11 * shape.closure;
            let cap = 0.47 + 0.11 * shape.closure;
            let finish_y = h * (0.92 + 0.017 * shape.closure);
            body.lathe(
                &[
                    (r, high),
                    (
                        r * (0.92 - 0.05 * shape.body),
                        h * (0.79 + 0.05 * shape.body),
                    ),
                    (r * neck, h * (0.88 + 0.016 * shape.body)),
                    (r * neck, finish_y),
                ],
                segments,
                tf,
            );
            a.part(Surface::Accent, class).lathe(
                &[
                    (r * neck, finish_y),
                    (r * cap, h * (0.925 + 0.017 * shape.closure)),
                    (r * cap, h),
                    (0., h),
                ],
                segments,
                tf,
            );
        } else {
            body.lathe(
                &[(r, high), (r * 0.89, h * 0.972), (r * 0.92, h), (0., h)],
                segments,
                tf,
            );
        }
        let g = a.part(surface, print);
        let start = g.uvs.len();
        g.lathe(&[(r, low), (r, high)], segments, tf);
        printed_wrap(&mut g.uvs[start..], shape.front_u);
    }
}

/// A single folded shell: a square printed body, pitched shoulders and the
/// sealed fin. Adjacent sections meet at their folds without hidden box faces.
fn gable(a: &mut Assembly, s: Vec3, tf: Transform, print: &str, shape: PackageShape) {
    let ring = |y: f32, z: f32| {
        let x = s.x * 0.5;
        [
            Vec3::new(-x, y, -z),
            Vec3::new(x, y, -z),
            Vec3::new(x, y, z),
            Vec3::new(-x, y, z),
        ]
    };
    let rings = [
        ring(0., s.z * 0.5),
        ring(s.y * (0.73 + 0.08 * shape.body), s.z * 0.5),
        ring(s.y * (0.945 + 0.018 * shape.closure), 0.0017),
        ring(s.y, 0.0017),
    ];
    let paper = "drink_container";
    for (i, section) in rings.windows(2).enumerate() {
        let g = a.part(Surface::Paper, if i == 0 { print } else { paper });
        for j in 0..4 {
            let k = (j + 1) % 4;
            let p = [section[0][j], section[1][j], section[1][k], section[0][k]];
            let n = tf.rotation * (p[1] - p[0]).cross(p[2] - p[0]).normalize();
            let (left, right) = if j == 2 {
                (0.03, 0.62)
            } else if j == 0 {
                (0.65, 0.99)
            } else {
                (0.57, 0.74)
            };
            let uv = if i == 0 {
                [[right, 1.], [right, 0.], [left, 0.], [left, 1.]]
            } else {
                [
                    [0., 0.],
                    [0., p[1].distance(p[0])],
                    [p[2].distance(p[1]), p[1].distance(p[0])],
                    [p[3].distance(p[0]), 0.],
                ]
            };
            g.vertex_quad(p.map(|v| tf.transform_point(v)), [n; 4], uv);
        }
    }
    let g = a.part(Surface::Paper, paper);
    for (i, n) in [(0, Vec3::NEG_Y), (3, Vec3::Y)] {
        let mut p = rings[i];
        if i == 3 {
            p.reverse();
        }
        let uv = p.map(|v| [v.x, v.z]);
        g.vertex_quad(p.map(|v| tf.transform_point(v)), [tf.rotation * n; 4], uv);
    }
}

/// The +Z aisle ray crosses segment three of this twelve-sided wrap.
fn printed_wrap(uvs: &mut [[f32; 2]], front_u: Option<f32>) {
    let start_u = front_u.map_or(1., |u| u + 0.25);
    for (i, uv) in uvs.iter_mut().enumerate() {
        *uv = [
            start_u - (i % 13) as f32 / 12.,
            if i < 13 { 1. } else { 0. },
        ];
    }
}

fn tub(a: &mut Assembly, size: Vec3, tf: Transform, print: &str, shape: PackageShape) {
    let (r, h) = (size.x * 0.5, size.y);
    let base = 0.77 + 0.12 * shape.body;
    let rim_y = h * (0.88 + 0.044 * shape.closure);
    let side = a.part(Surface::Plastic, print);
    let start = side.uvs.len();
    side.lathe(&[(base * r, h * 0.045), (0.945 * r, rim_y)], 12, tf);
    printed_wrap(&mut side.uvs[start..], shape.front_u);
    let body = a.part(Surface::Plastic, "food");
    body.lathe(
        &[
            (0., 0.),
            ((0.73 + 0.12 * shape.body) * r, 0.),
            (base * r, h * 0.045),
        ],
        12,
        tf,
    );
    let lid = a.part(
        if shape.chilled {
            Surface::Plastic
        } else {
            Surface::Paper
        },
        "food",
    );
    lid.lathe(
        &[
            (0.945 * r, rim_y),
            (r, h * (0.91 + 0.035 * shape.closure)),
            (r, h * (0.97 + 0.010 * shape.closure)),
            (0.95 * r, h),
            (0., h),
        ],
        12,
        tf,
    );
}
