//! A rounded box has seven different bevel directions in its positive
//! octant. The other octants reflect those same positions and normals.
//! UV seams and per-face material cuts still need independent vertices.
use super::*;

#[derive(Clone, Copy)]
struct Corner {
    point: Vec3,
    normal: Vec3,
}

fn octant(half: Vec3, radius: f32, translated: bool) -> [Corner; 8] {
    let core = half - Vec3::splat(radius);
    // Keep the actual per-axis residual. Using the nominal radius instead
    // changes the normal bits, especially on thin, long sections.
    let d = half - core;
    let sample = |delta: Vec3| {
        let normal = delta.normalize();
        Corner {
            point: core + normal * radius,
            normal: if translated {
                normal.normalize_or_zero()
            } else {
                normal
            },
        }
    };
    // XYZ occupy bits 0, 1, 2. At least the face axis is always present.
    [
        Corner {
            point: core,
            normal: Vec3::ZERO,
        },
        sample(Vec3::X * d.x),
        sample(Vec3::Y * d.y),
        sample(d.with_z(0.)),
        sample(Vec3::Z * d.z),
        sample(d.with_y(0.)),
        sample(d.with_x(0.)),
        sample(d),
    ]
}

// Row-major quads in the original diagonal order.
const GRID: [u32; 54] = {
    let mut out = [0; 54];
    let mut q = 0;
    while q < 9 {
        let i = (q + q / 3) as u32;
        let cell = [i, i + 1, i + 5, i, i + 5, i + 4];
        let mut j = 0;
        while j < 6 {
            out[q * 6 + j] = cell[j];
            j += 1;
        }
        q += 1;
    }
    out
};

impl Geometry {
    pub(super) fn mapped_cuboid_faces<F, Chart>(
        &mut self,
        size: Vec3,
        bevel: f32,
        tf: Transform,
        include: impl Fn(Vec3) -> bool,
        face: F,
    ) where
        F: Fn(Vec3, Vec3, Vec3, f32, f32, f32) -> Chart,
        Chart: Fn(f32, f32) -> Vec2,
    {
        let half = size * 0.5;
        let radius = bevel.max(0.0).min(size.min_element() * 0.45);
        let translated = tf.rotation == Quat::IDENTITY && tf.scale == Vec3::ONE;
        // If a bevel rounds away on even one axis, that face would normalize
        // a zero-length residual. Keep the full flat face in that case.
        let rounded = (radius > 0.
            && radius * radius >= f32::MIN_POSITIVE
            && (half - Vec3::splat(radius)).cmplt(half).all())
        .then(|| octant(half, radius, translated));
        let [x, y, z] = [1usize, 2, 4];
        let faces = [
            (Vec3::X, -Vec3::Z, Vec3::Y, [x, z, y]),
            (-Vec3::X, Vec3::Z, Vec3::Y, [x, z, y]),
            (Vec3::Y, Vec3::X, -Vec3::Z, [y, x, z]),
            (-Vec3::Y, Vec3::X, Vec3::Z, [y, x, z]),
            (Vec3::Z, Vec3::X, Vec3::Y, [z, x, y]),
            (-Vec3::Z, -Vec3::X, Vec3::Y, [z, x, y]),
        ];
        let selected = faces.map(|(n, ..)| include(n));
        let count = selected.iter().filter(|&&yes| yes).count();
        let vertices = count * if rounded.is_some() { 16 } else { 4 };
        self.positions.reserve(vertices);
        self.normals.reserve(vertices);
        self.uvs.reserve(vertices);
        self.indices
            .reserve(count * if rounded.is_some() { 54 } else { 6 });
        for ((n, u, v, [depth, x_axis, y_axis]), keep) in faces.into_iter().zip(selected) {
            if !keep {
                continue;
            }
            let du = half.dot(u.abs());
            let dv = half.dot(v.abs());
            let dn = half.dot(n.abs());
            let chart = face(n, u, v, du, dv, dn);
            let start = self.positions.len() as u32;
            if let Some(corners) = &rounded {
                let xs = [-du, -du + radius, du - radius, du];
                let ys = [-dv, -dv + radius, dv - radius, dv];
                let quadrants = [[n - u - v, n + u - v], [n - u + v, n + u + v]];
                for (j, y) in ys.into_iter().enumerate() {
                    let row = if j == 0 || j == 3 {
                        depth | y_axis
                    } else {
                        depth
                    };
                    for (i, &x) in xs.iter().enumerate() {
                        let mask = if i == 0 || i == 3 { row | x_axis } else { row };
                        let c = corners[mask];
                        let signs = quadrants[j / 2][i / 2];
                        let p = c.point * signs;
                        // The original clamp subtraction gives +0 on interior axes.
                        let normal = c.normal * signs + Vec3::ZERO;
                        if translated {
                            self.positions.push((p + tf.translation).to_array());
                            self.normals.push(normal.to_array());
                            self.uvs.push(chart(x, y).to_array());
                        } else {
                            self.vertex(p, normal, chart(x, y), &tf);
                        }
                    }
                }
                self.indices.extend(GRID.iter().map(|i| start + i));
            } else {
                let normal = Self::transformed_normal(n, &tf).to_array();
                for y in [-dv, dv] {
                    for x in [-du, du] {
                        let p = n * dn + u * x + v * y;
                        self.positions.push(tf.transform_point(p).to_array());
                        self.normals.push(normal);
                        self.uvs.push(chart(x, y).to_array());
                    }
                }
                self.indices
                    .extend([start, start + 1, start + 3, start, start + 3, start + 2]);
            }
        }
    }
}
