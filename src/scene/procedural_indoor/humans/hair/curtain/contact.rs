//! Transfer shading where a loose length leaves the wearer's fitted crown.
use super::{Geometry, Groom};
use bevy::prelude::*;
use std::f32::consts::TAU;
use std::ops::Range;

const SECTORS: usize = 48;
const ROWS: usize = 22;
const LOW: f32 = -0.27;
const HIGH: f32 = 0.51;

#[derive(Clone, Copy, Default)]
struct Cell {
    normal: Vec3,
    radius: f32,
    weight: f32,
}

struct Crown {
    cells: Box<[Cell]>,
}

impl Crown {
    fn new() -> Self {
        Self {
            cells: vec![Cell::default(); ROWS * SECTORS].into_boxed_slice(),
        }
    }

    /// Rest-space azimuth and fractional head height. The back wraps, and
    /// empty cells at a cut or below the hairline contribute no normal.
    fn stencil(offset: Vec3, inv_height: f32) -> Option<[(usize, f32); 4]> {
        let height = offset.y * inv_height;
        if !(LOW..HIGH).contains(&height) {
            return None;
        }
        let u = offset.x.atan2(offset.z).rem_euclid(TAU) * (SECTORS as f32 / TAU);
        let v = (height - LOW) * ((ROWS - 1) as f32 / (HIGH - LOW));
        let i = u as usize % SECTORS;
        let j = (i + 1) % SECTORS;
        let row = (v as usize).min(ROWS - 2) * SECTORS;
        let (x, y) = (u.fract(), v - (row / SECTORS) as f32);
        Some([
            (row + i, (1. - x) * (1. - y)),
            (row + j, x * (1. - y)),
            (row + SECTORS + i, (1. - x) * y),
            (row + SECTORS + j, x * y),
        ])
    }

    fn insert(&mut self, stencil: [(usize, f32); 4], radial: f32, n: Vec3) {
        for (i, weight) in stencil {
            let c = &mut self.cells[i];
            c.normal += weight * n;
            c.radius += weight * radial;
            c.weight += weight;
        }
    }

    fn finish(&mut self) {
        for c in &mut self.cells {
            if c.weight > 1e-5 {
                c.normal /= c.weight;
                c.radius /= c.weight;
            }
        }
    }

    fn sample(&self, stencil: [(usize, f32); 4]) -> Option<(f32, Vec3)> {
        let mut normal = Vec3::ZERO;
        let mut radius = 0.;
        let mut total = 0.;
        for (i, w) in stencil {
            let c = self.cells[i];
            if c.weight > 1e-5 {
                normal += w * c.normal;
                radius += w * c.radius;
                total += w;
            }
        }
        (total > 0.3).then(|| (radius / total, normal.normalize_or(Vec3::Y)))
    }
}

/// Only shading at the contact is shared. Free ends, the shadow geometry
/// and the physical depth of the two surfaces keep their own construction.
pub(in super::super) fn blend(
    g: &mut Geometry,
    lengths: Range<usize>,
    groom: &Groom,
    head: Mat4,
    rotation: Quat,
) {
    let local = head.inverse();
    let inv_height = groom.size.y.recip();
    let inv_rotation = rotation.inverse();
    let inv_axes = (groom.size * groom.size).recip();
    let offset = |p| local.transform_point3(Vec3::from_array(p)) - groom.centre;
    let mut crown = Crown::new();
    for (&p, &n) in g.positions[..lengths.start].iter().zip(&g.normals) {
        let p = offset(p);
        let Some(stencil) = Crown::stencil(p, inv_height) else {
            continue;
        };
        let local_normal = inv_rotation * Vec3::from_array(n);
        if local_normal.dot((p * inv_axes).normalize_or(Vec3::Y)) > 0.28 {
            crown.insert(stencil, p.xz().length(), local_normal);
        }
    }
    crown.finish();
    for (&p, n) in g.positions[lengths.clone()]
        .iter()
        .zip(&mut g.normals[lengths])
    {
        let p = offset(p);
        let Some(stencil) = Crown::stencil(p, inv_height) else {
            continue;
        };
        let Some((r, crown_normal)) = crown.sample(stencil) else {
            continue;
        };
        let radius = p.xz().length();
        let radial = p.xz() / radius.max(1e-6);
        // Radial separation overstates the surface gap on a sloped crown.
        let gap = (radius - r) * radial.dot(crown_normal.xz()).clamp(0.25, 1.);
        let contact = 1. - super::smooth(0.0015, 0.016, gap);
        if contact > 0. {
            let target = rotation * crown_normal;
            let geometric = Vec3::from_array(*n);
            let outward = super::smooth(-0.25, 0.48, geometric.dot(target));
            *n = geometric
                .lerp(target, contact * outward)
                .normalize_or(geometric)
                .to_array();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contact_requires_a_worn_surface_and_is_continuous_across_the_nape() {
        let mut c = Crown::new();
        let stencil = |a: f32, h: f32| Crown::stencil(Vec3::new(a.sin(), h, a.cos()), 1.).unwrap();
        assert!(c.sample(stencil(0., 0.1)).is_none());
        let n = Vec3::new(0.28, 0.41, 0.84).normalize();
        c.insert(stencil(0., 0.1), 0.094, n);
        c.finish();
        for a in [-0.01, 0., 0.01] {
            let (r, got) = c.sample(stencil(a, 0.1)).unwrap();
            assert!((r - 0.094).abs() < 1e-6 && got.distance(n) < 1e-5);
        }
        assert!(c.sample(stencil(1., 0.1)).is_none());
        assert!(Crown::stencil(Vec3::NEG_Y, 1.).is_none());
    }
    #[test]
    fn only_an_outer_fibre_in_contact_inherits_the_posed_crown_normal() {
        use crate::scene::procedural_indoor::humans::{sample_person, HumanPoseKind};
        let h = sample_person(
            49,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        let size = Vec3::new(0.16, 0.24, 0.2);
        let groom = Groom::new(&h, -0.5 * size, 0.5 * size);
        let rot = Quat::from_rotation_y(0.61) * Quat::from_rotation_x(-0.28);
        let head = Mat4::from_scale_rotation_translation(
            Vec3::splat(1.13),
            rot,
            Vec3::new(0.1, 1.61, -0.07),
        );
        let crown_n = rot * Vec3::new(0.30, 0.41, 0.82).normalize();
        let free_n = rot * Vec3::Z;
        let mut g = Geometry::default();
        for (p, n) in [
            (Vec3::new(0., 0.024, 0.090), crown_n),
            (Vec3::new(0., 0.024, 0.091), free_n),
            (Vec3::new(0., 0.024, 0.13), free_n),
            (Vec3::new(0., 0.024, 0.091), -free_n),
            (Vec3::new(0.095, 0.024, 0.), rot * Vec3::X),
        ] {
            g.positions.push(head.transform_point3(p).to_array());
            g.normals.push(n.to_array());
        }
        let before = g.normals.clone();
        blend(&mut g, 1..5, &groom, head, rot);
        assert!(Vec3::from_array(g.normals[1]).distance(crown_n) < 1e-5);
        for i in [0, 2, 3, 4] {
            assert!(Vec3::from_array(g.normals[i]).distance(Vec3::from_array(before[i])) < 1e-6);
        }
    }
}
