//! The visible anterior teeth and first premolars. Each crown has its own
//! rounded cutting edge and neck; the continuous gingival margin rises in
//! the spaces between crowns. Both arches share the lip mesh and material.
mod contour;
use super::*;
use crate::scene::procedural_indoor::{geometry::Geometry, humans::HumanSurface};
use contour::{Sector, Smile};

const SECTION: [[f32; 2]; 10] = [
    [-0.67, 0.88],
    [0., 1.],
    [0.67, 0.88],
    [0.97, 0.45],
    [0.98, -0.34],
    [0.64, -0.84],
    [0., -0.95],
    [-0.64, -0.84],
    [-0.98, -0.34],
    [-0.97, 0.45],
];

struct Arch {
    radius: f32,
    depth: f32,
    inset: f32,
    tip_y: f32,
    up: f32,
}
impl Arch {
    fn at(&self, angle: f32) -> (Vec3, Vec3, Vec3) {
        let (s, c) = angle.sin_cos();
        let tangent = Vec3::new(c, 0., s * self.depth).normalize();
        let front = Vec3::Y.cross(tangent);
        let centre = Vec3::new(
            self.radius * s,
            self.tip_y,
            self.inset + self.radius * self.depth * (1. - c),
        );
        (centre, tangent, front)
    }
}

fn vertex(g: &mut Geometry, p: Vec3, normal: Vec3, uv: Vec2) {
    g.positions.push(p.to_array());
    g.normals.push(normal.normalize().to_array());
    g.uvs.push(uv.to_array());
}

fn quad(g: &mut Geometry, a: u32, b: u32, c: u32, d: u32, flip: bool) {
    g.indices.extend(if flip {
        [a, c, b, a, d, c]
    } else {
        [a, b, c, a, c, d]
    });
}

struct Crown {
    width: f32,
    height: f32,
    depth: f32,
    cusp: f32,
    tone: f32,
    tilt: f32,
}
impl Crown {
    fn append(&self, g: &mut Geometry, arch: &Arch, angle: f32, sector: Option<Sector>) {
        let (centre, tangent, front) = arch.at(angle);
        let up = Vec3::Y * arch.up;
        let first = g.positions.len() as u32;
        for (row, (level, width, thickness, slope)) in [
            (0., 0.84, 0.36, -0.88),
            (0.16, 0.98, 0.78, -0.22),
            (0.62, 1., 1., 0.),
            (1., 0.78, 0.86, 0.28),
        ]
        .into_iter()
        .enumerate()
        {
            for [x, z] in SECTION {
                let (p, n) = if let Some(fit) = &sector {
                    fit.point(arch, self, row, level, [x, z])
                } else {
                    let tip = self.cusp * x.abs().powi(2) * (1. - level);
                    let p = centre
                        + tangent * (0.5 * self.width * x * width + level * self.tilt)
                        + front * (0.5 * self.depth * z * thickness)
                        + up * (level * self.height + tip);
                    let n = tangent * x.powi(3) + front * z + up * slope;
                    (p, n)
                };
                vertex(g, p, n, Tissue::Enamel.uv(self.tone + 0.18 * x, level));
            }
            if row > 0 {
                let a = first + ((row - 1) * SECTION.len()) as u32;
                let b = a + SECTION.len() as u32;
                for j in 0..SECTION.len() as u32 {
                    let k = (j + 1) % SECTION.len() as u32;
                    quad(g, a + j, a + k, b + k, b + j, arch.up > 0.);
                }
            }
        }
        // The gingiva encloses the neck. The cutting edge is visible from below.
        let tip = g.positions.len() as u32;
        vertex(
            g,
            sector.map_or(centre, |s| s.tip(arch)),
            -up,
            Tissue::Enamel.uv(self.tone, 0.08),
        );
        for j in 0..SECTION.len() as u32 {
            let a = first + j;
            let b = first + (j + 1) % SECTION.len() as u32;
            g.indices.extend(if arch.up > 0. {
                [tip, a, b]
            } else {
                [tip, b, a]
            });
        }
    }
}

// Continuous gingiva across both quadrants, including the centre incisors.
fn margin(g: &mut Geometry, arch: &Arch, stations: &[(f32, f32, f32)], reversed: bool) {
    let first = g.positions.len() as u32;
    for (i, &(angle, height, scallop)) in stations.iter().enumerate() {
        let (centre, _, front) = arch.at(angle);
        let up = Vec3::Y * arch.up;
        for (v, (lift, out, n)) in [
            (0., 0.0001, -0.68),
            (0.14, 0.0021, 0.0),
            (0.56, 0.0012, 0.6),
            (0.65, -0.0027, 1.0),
        ]
        .into_iter()
        .enumerate()
        {
            let y = (0.68 + 0.22 * scallop + lift) * height;
            vertex(
                g,
                centre + up * y + front * out,
                front + up * n,
                Tissue::Gum.uv(0.5 + 0.42 * angle.sin(), v as f32 / 3.),
            );
        }
        if i > 0 {
            let a = first + (i as u32 - 1) * 4;
            for v in 0..3 {
                quad(g, a + v, a + 4 + v, a + 5 + v, a + 1 + v, reversed);
            }
        }
    }
}

impl Mouth {
    pub(in super::super) fn append(
        &self,
        mesh: &mut HumanAssembly,
        posed_head: Mat4,
        seed: u64,
        fitted: bool,
    ) -> [usize; 2] {
        let smile = fitted.then(|| Smile::new(seed));
        let mut r = stream(seed, u64::from_le_bytes(*b"Crowns01"));
        let arch_scale = r.random_range(0.97..1.03);
        [true, false].map(|upper| {
            let arch = Arch {
                radius: if upper { 0.0275 } else { 0.0245 } * arch_scale,
                depth: self.appearance.arch_depth,
                inset: 0.0068 + if upper { 0. } else { self.appearance.overjet_m },
                tip_y: -self.appearance.incisor_show_m + if upper { 0. } else { 0.0014 },
                up: if upper { 1. } else { -1. },
            };
            // Four crowns per side with two margin samples each. Start
            // both sides at the same central station, keeping the left height.
            let mut stations = [(0., 0., 0.); 17];
            let bind = mesh.facial_rig.is_some();
            let g = mesh.part(HumanSurface::Lip);
            let first = g.positions.len();
            for (side, sign) in [-1.0_f32, 1.0].into_iter().enumerate() {
                let index = |k| if side == 0 { 8 - k } else { 8 + k };
                let mut angle = 0.0_f32;
                let widths = if upper {
                    [0.0085, 0.0067, 0.0075, 0.0069]
                } else {
                    [0.0054, 0.0060, 0.0068, 0.0070]
                };
                for (i, width) in widths.into_iter().enumerate() {
                    let width = width * r.random_range(0.965..1.035);
                    let speed = |t: f32| arch.radius * t.cos().hypot(arch.depth * t.sin());
                    let delta = width / speed(angle + 0.5 * width / speed(angle));
                    let mid = angle + 0.5 * delta;
                    let height = [0.0095, 0.0084, 0.0094, 0.0070][i]
                        * if upper { 1. } else { 0.86 }
                        * r.random_range(0.95..1.05);
                    let crown = Crown {
                        width: width * 0.988,
                        height,
                        depth: [0.0048, 0.0047, 0.0057, 0.0066][i],
                        cusp: [0.00035, 0.00065, 0.00165, 0.00076][i],
                        tone: r.random_range(0.28..0.72),
                        tilt: r.random_range(-0.00042..0.00042),
                    };
                    let sector = smile
                        .as_ref()
                        .map(|s| s.sector(&arch, i, sign * mid, delta, &crown));
                    crown.append(g, &arch, sign * mid, sector);
                    if side == 0 || i != 0 {
                        stations[index(2 * i)] = (sign * angle, height, 0.);
                    }
                    stations[index(2 * i + 1)] = (sign * mid, height, 1.);
                    angle += delta;
                    if i == 3 {
                        stations[index(8)] = (sign * angle, height, 0.);
                    }
                }
            }
            margin(g, &arch, &stations, upper);
            let transform = posed_head
                * Mat4::from_scale_rotation_translation(
                    Vec3::splat(self.scale),
                    Quat::IDENTITY,
                    self.origin,
                );
            for (p, n) in g.positions[first..].iter_mut().zip(&mut g.normals[first..]) {
                *p = transform.transform_point3(Vec3::from(*p)).to_array();
                *n = transform
                    .transform_vector3(Vec3::from(*n))
                    .normalize()
                    .to_array();
            }
            let count = g.positions.len() - first;
            if bind {
                let bone = if upper { 4 } else { facial::MANDIBLE };
                mesh.record_bindings(
                    HumanSurface::Lip,
                    first,
                    std::iter::repeat_n(Some(Binding::rigid(bone)), count),
                );
            }
            first
        })
    }
}

#[cfg(test)]
mod tests;
