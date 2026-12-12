//! Small procedural mesh vocabulary. UVs are measured in metres, not object extents.
mod clipping;
mod housing;
pub(crate) use housing::{housing_front_z, housing_outline, housing_station};
#[cfg(test)]
pub(crate) mod preview;
mod primitives;
mod revolution;
pub(crate) mod rotor;
pub(crate) use revolution::{ProfileJoints, RevolvedOutline};
mod slab;
pub(crate) mod stock;
mod sweep;
mod upholstery;
use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology, VertexAttributeValues},
    prelude::*,
};
use std::f32::consts::TAU;
pub use upholstery::CushionProfile;
pub(crate) use upholstery::CushionSurface;

#[derive(Default, Clone)]
pub struct Geometry {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

/// Indices into the two aligned skins of a tessellated chair back. Fittings
/// read the finished vertices, including any subsequent waist or crest shaping.
#[derive(Clone, Copy)]
pub(crate) struct ChairBackGrid {
    front: usize,
    rear: usize,
}

impl ChairBackGrid {
    pub(crate) fn point(self, mesh: &Geometry, row: usize, col: usize, depth: f32) -> Vec3 {
        debug_assert!(row <= 8 && col <= 12);
        let i = 13 * row + col;
        let front = Vec3::from_array(mesh.positions[self.front + i]);
        let rear = Vec3::from_array(mesh.positions[self.rear + i]);
        front.lerp(rear, depth)
    }
}

impl Geometry {
    /// A planar quad with outward winding and continuous world-metric UVs.
    pub(crate) fn metric_quad(&mut self, points: [Vec3; 4], outside: Vec3) {
        self.planar_quad(points, outside, |p, normal| {
            let u = (p[1] - p[0]).normalize();
            let v = normal.cross(u);
            p.map(|point| [point.dot(u), point.dot(v)])
        });
    }

    fn planar_quad(
        &mut self,
        points: [Vec3; 4],
        outside: Vec3,
        chart: impl FnOnce([Vec3; 4], Vec3) -> [[f32; 2]; 4],
    ) {
        let mut p = points;
        if (p[1] - p[0]).cross(p[2] - p[0]).dot(outside) < 0. {
            p.reverse();
        }
        let normal = (p[1] - p[0]).cross(p[2] - p[0]).normalize();
        self.vertex_quad(p, [normal; 4], chart(p, normal));
    }

    /// Append an outward-wound quadrilateral with explicit shading and texture coordinates.
    pub(crate) fn vertex_quad(&mut self, p: [Vec3; 4], normals: [Vec3; 4], uv: [[f32; 2]; 4]) {
        let base = self.positions.len() as u32;
        self.positions.extend(p.map(|point| point.to_array()));
        self.normals.extend(normals.map(|normal| normal.to_array()));
        self.uvs.extend(uv);
        self.indices
            .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    pub fn append(&mut self, other: Self) {
        let offset = self.positions.len() as u32;
        self.positions.extend(other.positions);
        self.normals.extend(other.normals);
        self.uvs.extend(other.uvs);
        self.indices
            .extend(other.indices.into_iter().map(|i| i + offset));
    }
    /// Place another copy of a manufactured part. Rigid placement preserves
    /// the unit normals and the metric texture coordinates of the blank.
    pub(crate) fn append_rigid(&mut self, blank: &Self, rotation: Quat, translation: Vec3) {
        let offset = self.positions.len() as u32;
        self.positions.extend(
            blank
                .positions
                .iter()
                .map(|&p| (rotation * Vec3::from_array(p) + translation).to_array()),
        );
        self.normals.extend(
            blank
                .normals
                .iter()
                .map(|&n| (rotation * Vec3::from_array(n)).to_array()),
        );
        self.uvs.extend_from_slice(&blank.uvs);
        self.indices
            .extend(blank.indices.iter().map(|&i| i + offset));
    }

    /// Place stock whose bearing axis is vertical. All vertices in a part use
    /// the same planar rotation, preserving height and the vertical normal component.
    pub(crate) fn append_yaw(&mut self, blank: &Self, (sin, cos): (f32, f32), translation: Vec3) {
        let first = self.positions.len() as u32;
        let [tx, ty, tz] = translation.to_array();
        self.positions.extend(
            blank
                .positions
                .iter()
                .map(|&[x, y, z]| [cos * x + sin * z + tx, y + ty, cos * z - sin * x + tz]),
        );
        self.normals.extend(
            blank
                .normals
                .iter()
                .map(|&[x, y, z]| [cos * x + sin * z, y, cos * z - sin * x]),
        );
        self.uvs.extend_from_slice(&blank.uvs);
        self.indices
            .extend(blank.indices.iter().map(|&i| first + i));
    }

    /// Translate a duplicate part cut from another position on the same material sheet.
    pub(crate) fn append_translated(&mut self, blank: &Self, translation: Vec3, uv_offset: Vec2) {
        let offset = self.positions.len() as u32;
        self.positions.extend(
            blank
                .positions
                .iter()
                .map(|&p| (Vec3::from_array(p) + translation).to_array()),
        );
        self.normals.extend_from_slice(&blank.normals);
        self.uvs.extend(
            blank
                .uvs
                .iter()
                .map(|&uv| (Vec2::from_array(uv) + uv_offset).to_array()),
        );
        self.indices
            .extend(blank.indices.iter().map(|&i| i + offset));
    }

    fn vertex(&mut self, p: Vec3, n: Vec3, uv: Vec2, tf: &Transform) {
        self.positions.push(tf.transform_point(p).to_array());
        self.normals
            .push(Self::transformed_normal(n, tf).to_array());
        self.uvs.push(uv.to_array());
    }

    fn transformed_normal(n: Vec3, tf: &Transform) -> Vec3 {
        (tf.rotation * (n / tf.scale)).normalize_or_zero()
    }

    /// Rounded edges catch highlights without requiring a high-poly imported mesh.
    pub fn cuboid(&mut self, size: Vec3, bevel: f32, tf: Transform) {
        self.cuboid_faces(size, bevel, tf, |_| true);
    }

    /// Partition a beveled blank between finishes without adding a second skin.
    pub(crate) fn cuboid_faces(
        &mut self,
        size: Vec3,
        bevel: f32,
        tf: Transform,
        include: impl Fn(Vec3) -> bool,
    ) {
        self.mapped_cuboid_faces(size, bevel, tf, include, |_, _, _, du, dv, _| {
            move |x, y| Vec2::new(x + du, dv - y)
        });
    }

    pub(crate) fn mapped_cuboid<F, Chart>(&mut self, size: Vec3, bevel: f32, tf: Transform, face: F)
    where
        F: Fn(Vec3, Vec3, Vec3, f32, f32, f32) -> Chart,
        Chart: Fn(f32, f32) -> Vec2,
    {
        self.mapped_cuboid_faces(size, bevel, tf, |_| true, face);
    }

    fn mapped_cuboid_faces<F, Chart>(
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
        let core = half - Vec3::splat(radius);
        for (n, u, v) in [
            (Vec3::X, -Vec3::Z, Vec3::Y),
            (-Vec3::X, Vec3::Z, Vec3::Y),
            (Vec3::Y, Vec3::X, -Vec3::Z),
            (-Vec3::Y, Vec3::X, Vec3::Z),
            (Vec3::Z, Vec3::X, Vec3::Y),
            (-Vec3::Z, -Vec3::X, Vec3::Y),
        ] {
            if !include(n) {
                continue;
            }
            let du = half.dot(u.abs());
            let dv = half.dot(v.abs());
            let dn = half.dot(n.abs());
            let chart = face(n, u, v, du, dv, dn);
            let a = if radius > 0.0 {
                [-du, -du + radius, du - radius, du]
            } else {
                [-du, du, 0., 0.]
            };
            let b = if radius > 0.0 {
                [-dv, -dv + radius, dv - radius, dv]
            } else {
                [-dv, dv, 0., 0.]
            };
            // Each face needs at most four coordinates. Keep these tiny tables
            // on the stack instead of twelve heap allocations per cuboid.
            let count = if radius > 0.0 { 4 } else { 2 };
            let (a, b) = (&a[..count], &b[..count]);
            let start = self.positions.len() as u32;
            for &y in b {
                for &x in a {
                    let p = n * dn + u * x + v * y;
                    let closest = p.clamp(-core, core);
                    let normal = if radius > 0.0 {
                        (p - closest).normalize()
                    } else {
                        n
                    };
                    let p = if radius > 0.0 {
                        closest + normal * radius
                    } else {
                        p
                    };
                    self.vertex(p, normal, chart(x, y), &tf);
                }
            }
            let nx = a.len() as u32;
            for y in 0..b.len() as u32 - 1 {
                for x in 0..nx - 1 {
                    let i = start + y * nx + x;
                    self.indices
                        .extend([i, i + 1, i + nx + 1, i, i + nx + 1, i + nx]);
                }
            }
        }
    }

    pub fn mesh(&mut self, mesh: Mesh, tf: Transform) {
        self.mesh_ref(&mesh, tf);
    }

    fn mesh_ref(&mut self, mesh: &Mesh, tf: Transform) {
        let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            return;
        };
        let Some(VertexAttributeValues::Float32x3(norm)) = mesh.attribute(Mesh::ATTRIBUTE_NORMAL)
        else {
            return;
        };
        let Some(VertexAttributeValues::Float32x2(uv)) = mesh.attribute(Mesh::ATTRIBUTE_UV_0)
        else {
            return;
        };
        let offset = self.positions.len() as u32;
        self.positions.reserve(pos.len());
        self.normals.reserve(norm.len());
        self.uvs.reserve(uv.len());
        self.indices
            .reserve(mesh.indices().map_or(pos.len(), Indices::len));
        for ((p, n), uv) in pos.iter().zip(norm).zip(uv) {
            self.vertex(
                Vec3::from_array(*p),
                Vec3::from_array(*n),
                Vec2::from_array(*uv),
                &tf,
            );
        }
        if let Some(indices) = mesh.indices() {
            self.indices
                .extend(indices.iter().map(|i| i as u32 + offset));
        } else {
            self.indices
                .extend((0..pos.len() as u32).map(|i| i + offset));
        }
    }

    pub fn ellipsoid(&mut self, radii: Vec3, tf: Transform) {
        self.mesh_ref(primitives::unit_sphere(), tf.with_scale(tf.scale * radii));
    }

    /// Bounded mesh for centimetre-scale details with smooth sphere normals.
    pub(crate) fn small_ellipsoid(&mut self, radii: Vec3, tf: Transform) {
        self.mesh_ref(primitives::small_sphere(), tf.with_scale(tf.scale * radii));
    }

    /// A surface of revolution; profile goes from bottom outside to top, then inside.
    pub fn lathe(&mut self, profile: &[(f32, f32)], segments: u32, tf: Transform) {
        // One cylindrical chart for the sides. Changing the circumference at
        // each profile knot creates a horizontal texture seam on every shoulder.
        let radius = profile.iter().map(|p| p.0).fold(0., f32::max);
        self.lathe_strip(profile, segments, tf, radius, 0.);
    }

    /// Give two stretches of a continuous profile distinct part identities
    /// while preserving its original vertices, normals and metric UV chart.
    pub(crate) fn split_lathe(
        &mut self,
        tail: &mut Self,
        profile: &[(f32, f32)],
        joint: usize,
        segments: u32,
        tf: Transform,
    ) {
        let radius = profile.iter().map(|p| p.0).fold(0., f32::max);
        let distance = self.lathe_strip(&profile[..=joint], segments, tf, radius, 0.);
        tail.lathe_strip(&profile[joint..], segments, tf, radius, distance);
    }

    fn lathe_strip(
        &mut self,
        profile: &[(f32, f32)],
        segments: u32,
        tf: Transform,
        radius: f32,
        mut distance: f32,
    ) -> f32 {
        if profile.len() < 2 || segments < 3 {
            return distance;
        }
        let angles = primitives::lathe_angles(segments);
        let mut last_planar = None;
        // Duplicate rings at profile creases: a pot rim must not average its outer
        // normal with the inward-facing inner wall or invert the lighting normal.
        for pair in profile.windows(2) {
            let [(r0, y0), (r1, y1)] = [pair[0], pair[1]];
            let step = Vec2::new(r1 - r0, y1 - y0);
            let length = step.length();
            if length == 0. || r0.max(r1) <= 0.00001 {
                last_planar = None;
                continue;
            }
            let offset = self.positions.len() as u32;
            let tangent = step * length.recip();
            // At a given azimuth both ends of a ruled strip have exactly
            // the same transformed normal, including on flat caps and under
            // nonuniform scale. Copy it before starting the next profile crease.
            let first_normal = self.normals.len();
            self.normals.extend(angles.iter().map(|angle| {
                let n = Vec3::new(tangent.y * angle.cos, -tangent.x, tangent.y * angle.sin);
                (tf.rotation * (n / tf.scale))
                    .normalize_or_zero()
                    .to_array()
            }));
            self.normals.extend_from_within(first_normal..);
            let planar = y0 == y1;
            for (prev, r, y, along) in [
                (last_planar, r0, y0, distance),
                (None, r1, y1, distance + length),
            ] {
                // Adjacent strips meet at the same profile knot. Keep their
                // separate normals and the UV seam between a cap and a side.
                if let Some(was_planar) = prev {
                    self.positions
                        .extend_from_within(self.positions.len() - angles.len()..);
                    if was_planar == planar {
                        self.uvs.extend_from_within(self.uvs.len() - angles.len()..);
                        continue;
                    }
                } else {
                    self.positions.extend(angles.iter().map(|a| {
                        tf.transform_point(Vec3::new(r * a.cos, y, r * a.sin))
                            .to_array()
                    }));
                }
                if planar {
                    self.uvs
                        .extend(angles.iter().map(|a| [r * a.cos, r * a.sin]));
                } else {
                    self.uvs
                        .extend(angles.iter().map(|a| [a.radians * radius, along]));
                }
            }
            last_planar = Some(planar);
            for i in 0..segments {
                let a = offset + i;
                let b = a + segments + 1;
                if pair[0].0 > 0.00001 {
                    self.indices.extend([a, b, a + 1]);
                }
                if pair[1].0 > 0.00001 {
                    self.indices.extend([a + 1, b, b + 1]);
                }
            }
            distance += length;
        }
        distance
    }

    pub fn cylinder(&mut self, radius: f32, height: f32, tf: Transform) {
        self.lathe(
            &[
                (0.0, -height * 0.5),
                (radius, -height * 0.5),
                (radius, height * 0.5),
                (0.0, height * 0.5),
            ],
            20,
            tf,
        );
    }

    pub fn rod(&mut self, a: Vec3, b: Vec3, radius: f32) {
        let d = b - a;
        if d.length_squared() < 1e-10 {
            return;
        }
        self.cylinder(
            radius,
            d.length(),
            Transform::from_translation((a + b) * 0.5)
                .with_rotation(Quat::from_rotation_arc(Vec3::Y, d.normalize())),
        );
    }

    /// Curved leaf blade with an actual silhouette, central fold, and tapered tip.
    pub fn leaf(&mut self, length: f32, width: f32, curl: f32, tf: Transform) {
        let offset = self.positions.len() as u32;
        let rows = 9;
        for row in 0..=rows {
            let t = row as f32 / rows as f32;
            let half = width * 0.5 * (std::f32::consts::PI * t).sin().max(0.012);
            for side in [-1.0, 0.0, 1.0] {
                let x = half * side;
                let y = curl * t * t + half * side.abs() * 0.30;
                let p = Vec3::new(x, y, -length * t);
                let n = Vec3::new(-side * 0.30, 1.0, 2.0 * curl * t / length).normalize();
                self.vertex(p, n, Vec2::new((side + 1.0) * 0.5, t), &tf);
            }
        }
        for row in 0..rows {
            for x in 0..2 {
                let i = offset + row * 3 + x;
                self.indices.extend([i, i + 1, i + 4, i, i + 4, i + 3]);
            }
        }
    }

    /// Ergonomic chair shell, curved horizontally and reclined vertically.
    pub fn chair_back(&mut self, width: f32, height: f32, tf: Transform) {
        self.chair_back_profile(width, height, [0.065, 0.09, 0.13, 0.035], tf);
    }

    /// Curvature, taper, rake and shell thickness are independent metric inputs.
    pub fn chair_back_profile(
        &mut self,
        width: f32,
        height: f32,
        profile: [f32; 4],
        tf: Transform,
    ) {
        self.chair_back_contour(
            width,
            height,
            [profile[0], profile[1], profile[2], profile[3], 0.0, 0.0],
            tf,
        );
    }

    /// Independent lumbar bulge and shoulder flare, with analytic surface normals.
    pub fn chair_back_contour(
        &mut self,
        width: f32,
        height: f32,
        profile: [f32; 6],
        tf: Transform,
    ) {
        self.chair_back_grid(width, height, profile, tf);
    }

    pub(crate) fn chair_back_grid(
        &mut self,
        width: f32,
        height: f32,
        profile: [f32; 6],
        tf: Transform,
    ) -> ChairBackGrid {
        let [curvature, taper, rake, thickness, lumbar, flare] = profile;
        let offset = self.positions.len() as u32;
        for row in 0..=8 {
            let y = height * row as f32 / 8.0;
            for col in 0..=12 {
                let t = col as f32 / 12.0 * 2.0 - 1.0;
                let v = y / height;
                let wave = (std::f32::consts::PI * v).sin();
                let slope = std::f32::consts::PI * (std::f32::consts::PI * v).cos();
                let factor = (1.0 - taper * v) * (1.0 + flare * wave);
                let derivative = -taper * (1.0 + flare * wave) + (1.0 - taper * v) * flare * slope;
                let x = width * 0.5 * t * factor;
                let z = curvature * (1.0 - t * t) + y * rake - lumbar * wave;
                let dx = -4.0 * curvature * t / (width * factor);
                let dy = rake + 2.0 * curvature * t * t * derivative / (height * factor)
                    - lumbar * slope / height;
                let n = Vec3::new(dx, dy, -1.0).normalize();
                self.vertex(Vec3::new(x, y, z), n, Vec2::new(x + width * 0.5, y), &tf);
            }
        }
        for row in 0..8 {
            for col in 0..12 {
                let i = offset + row * 13 + col;
                self.indices.extend([i, i + 14, i + 1, i, i + 13, i + 14]);
            }
        }
        // Form the rear skin along the tooling/draw axis. Offsetting each point
        // along its normal folds the rear skin when a compact lumbar bend has
        // a smaller radius than the pad depth. The front is a single-valued
        // depth field over (x, y), so the translated skin stays disjoint and
        // keeps the same tangents, even for thick or strongly curved pads.
        let count = 9 * 13;
        let inner = self.positions.len() as u32;
        let draw = tf.rotation * Vec3::Z * (thickness * tf.scale.z);
        let rim_depth = draw.length();
        for i in offset..offset + count {
            let p = Vec3::from_array(self.positions[i as usize]);
            let n = Vec3::from_array(self.normals[i as usize]);
            self.positions.push((p + draw).to_array());
            self.normals.push((-n).to_array());
            self.uvs.push(self.uvs[i as usize]);
        }
        for row in 0..8 {
            for col in 0..12 {
                let i = inner + row * 13 + col;
                self.indices.extend([i, i + 1, i + 14, i, i + 14, i + 13]);
            }
        }
        let mut rim: Vec<u32> = (0..13).collect();
        rim.extend((1..9).map(|r| r * 13 + 12));
        rim.extend((0..12).rev().map(|c| 8 * 13 + c));
        rim.extend((1..8).rev().map(|r| r * 13));
        for k in 0..rim.len() {
            let i = rim[k];
            let j = rim[(k + 1) % rim.len()];
            let p = Vec3::from_array(self.positions[(offset + i) as usize]);
            let q = Vec3::from_array(self.positions[(offset + j) as usize]);
            let r = Vec3::from_array(self.positions[(inner + i) as usize]);
            let n = (q - p).cross(r - p).normalize();
            let start = self.positions.len() as u32;
            for (index, uv) in [
                (offset + i, [0.0, 0.0]),
                (offset + j, [(q - p).length(), 0.0]),
                (inner + j, [(q - p).length(), rim_depth]),
                (inner + i, [0.0, rim_depth]),
            ] {
                self.positions.push(self.positions[index as usize]);
                self.normals.push(n.to_array());
                self.uvs.push(uv);
            }
            self.indices
                .extend([start, start + 1, start + 2, start, start + 2, start + 3]);
        }
        ChairBackGrid {
            front: offset as usize,
            rear: inner as usize,
        }
    }

    pub(crate) fn into_mesh_base(self) -> Mesh {
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, self.uvs)
        .with_inserted_indices(Indices::U32(self.indices))
    }

    pub fn into_mesh(self) -> Mesh {
        let mut mesh = self.into_mesh_base();
        mesh.generate_tangents()
            .expect("procedural indoor meshes have valid normals and UVs");
        repair_tangent_frames(&mut mesh);
        mesh
    }
}

pub(crate) fn repair_tangent_frames(mesh: &mut Mesh) {
    // MikkTSpace returns a zero tangent for collapsed UV triangles (e.g.
    // tapered fibre tips and clipped garment seams). Normal mapping must
    // still receive a finite orthonormal frame at these vertices.
    if let Some(bevy::mesh::VertexAttributeValues::Float32x4(mut tangents)) =
        mesh.remove_attribute(Mesh::ATTRIBUTE_TANGENT)
    {
        if let Some(bevy::mesh::VertexAttributeValues::Float32x3(normals)) =
            mesh.attribute(Mesh::ATTRIBUTE_NORMAL)
        {
            for (tangent, normal) in tangents.iter_mut().zip(normals) {
                let n = Vec3::from_array(*normal).normalize_or(Vec3::Y);
                let t = Vec4::from_array(*tangent).truncate();
                let axis = if n.x.abs() < 0.8 { Vec3::X } else { Vec3::Z };
                let t = (t - n * n.dot(t))
                    .try_normalize()
                    .filter(|t| t.is_finite())
                    .unwrap_or_else(|| (axis - n * n.dot(axis)).normalize());
                *tangent = t
                    .extend(if tangent[3] < 0.0 { -1.0 } else { 1.0 })
                    .to_array();
            }
        }
        mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, tangents);
    }
}

#[cfg(test)]
#[path = "geometry/primitive_tests.rs"]
mod primitive_tests;
