//! One profiled length of glazing bar. The two covers rise gradually out
//! of the stock. A square, millimetre-deep lip can catch light in isolated
//! pixels as the viewer moves past a cross rail.
use super::super::Partition;
use crate::scene::procedural_indoor::geometry::Geometry;
use bevy::prelude::*;

#[derive(Clone, Copy)]
pub(crate) struct Bead {
    across: u8,
    normal: u8,
    run: f32,
    rise: f32,
}

impl Bead {
    pub(super) fn fit(
        wall: &Partition,
        vertical: bool,
        stock: Vec3,
        face_fraction: f32,
        cover: f32,
    ) -> Self {
        let normal = wall.axis * 2;
        let across = if vertical { 2 - normal } else { 1 };
        // Hand-edited manifests may specify a positive fraction smaller
        // than a float can resolve at the room's outer wall.
        let run = stock[across] * (1. - face_fraction.clamp(0.06, 0.55)) * 0.5;
        Self {
            across: across as u8,
            normal: normal as u8,
            run,
            // Leave a broad shoulder even on the narrowest extrusions.
            rise: cover.min(run * 0.52),
        }
    }

    pub(super) fn size(self, mut stock: Vec3) -> Vec3 {
        stock[self.normal as usize] += 2. * self.rise;
        stock
    }

    /// In the bar's cross section the four shoulders form two pairs of
    /// parallel planes. Clip the existing box interval against both slabs.
    pub(crate) fn first_surface(
        self,
        eye: Vec3,
        ray: Vec3,
        half: Vec3,
        (mut near, mut far): (f32, f32),
    ) -> Option<f32> {
        let (x, z) = (self.across as usize, self.normal as usize);
        let slope = self.rise / self.run;
        let limit = half[z] + slope * (half[x] - self.run);
        let p = eye + ray * near;
        if p[z].abs() + slope * p[x].abs() <= limit {
            return Some(near);
        }
        for s in [slope, -slope] {
            let origin = eye[z] + s * eye[x];
            let delta = ray[z] + s * ray[x];
            if delta.abs() < 1e-7 {
                if origin.abs() > limit {
                    return None;
                }
            } else {
                let a = (-limit - origin) / delta;
                let b = (limit - origin) / delta;
                near = near.max(a.min(b));
                far = far.min(a.max(b));
                if far < near {
                    return None;
                }
            }
        }
        Some(near)
    }

    /// U follows the perimeter and V runs along the grain. Share the
    /// highlight normal at the crest, keeping the side and end cuts crisp.
    pub(super) fn build(self, g: &mut Geometry, center: Vec3, size: Vec3, cut: Vec2) {
        let x = Vec3::AXES[self.across as usize];
        let z = Vec3::AXES[self.normal as usize];
        let along = x.cross(z);
        let length = size.dot(along.abs());
        let end = along * (length * 0.5);
        let w = size.dot(x) * 0.5;
        let d = size.dot(z) * 0.5;
        let (top, side) = (w - self.run, d - self.rise);
        let rim = [
            Vec2::new(top, d),
            Vec2::new(-top, d),
            Vec2::new(-w, side),
            Vec2::new(-w, -side),
            Vec2::new(-top, -d),
            Vec2::new(top, -d),
            Vec2::new(w, -side),
            Vec2::new(w, side),
        ];
        let point = |p: Vec2| center + x * p.x + z * p.y;
        let mut offset = g.positions.len() as u32;
        let mut vertex = |position: Vec3, normal: Vec3, uv: Vec2| {
            g.positions.push(position.to_array());
            g.normals.push(normal.to_array());
            g.uvs.push((uv + cut).to_array());
        };
        let mut u = 0.;
        for (i, &a) in rim.iter().enumerate() {
            let b = rim[(i + 1) % rim.len()];
            let span = b - a;
            let width = span.length();
            let n = (x * span.y - z * span.x) / width;
            for (p, t) in [(a, u), (b, u + width)] {
                let normal = if p.y.abs() == d { z * p.y.signum() } else { n };
                vertex(point(p) - end, normal, Vec2::new(t, length));
                vertex(point(p) + end, normal, Vec2::new(t, 0.));
            }
            let j = offset;
            g.indices.extend([j, j + 2, j + 3, j, j + 3, j + 1]);
            offset += 4;
            u += width;
        }
        for sign in [-1., 1.] {
            for &p in &rim {
                vertex(point(p) + sign * end, sign * along, p);
            }
            for i in 1..rim.len() as u32 - 1 {
                let j = offset + i;
                g.indices.extend(if sign > 0. {
                    [offset, j, j + 1]
                } else {
                    [offset, j + 1, j]
                });
            }
            offset += rim.len() as u32;
        }
    }
}
