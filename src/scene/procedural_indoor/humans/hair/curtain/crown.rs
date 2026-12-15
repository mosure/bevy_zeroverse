//! Horizontal sections of the wearer's cranium. Loose locks follow the head
//! down to the parietal ridge and hang freely below it.
use super::Groom;
use crate::scene::procedural_indoor::humans::face::projection::Topology;
use bevy::prelude::*;
use std::{f32::consts::TAU, sync::OnceLock};

const BANDS: usize = 14;
const SECTORS: usize = 40;

pub(super) struct Crown {
    radii: [[f32; SECTORS]; BANDS],
    bottom: f32,
    step: f32,
}

impl Crown {
    pub(super) fn fit(
        groom: &Groom,
        rest: &[Vec3],
        faces: &[i64],
        head: impl Fn(usize) -> bool,
    ) -> Self {
        // Anny shares the face indices between bodies. Its vertex positions,
        // and therefore all of these radii, belong to this individual.
        static HEAD: OnceLock<Topology> = OnceLock::new();
        let head = HEAD.get_or_init(|| Topology::new(faces, rest.len(), head));
        let mut crown = Self::new(groom);
        head.for_each_fitted_triangle(rest, Mat4::IDENTITY, |tri| {
            crown.insert(tri, groom.centre.xz());
        });
        crown
    }

    fn new(groom: &Groom) -> Self {
        Self {
            radii: [[0.; SECTORS]; BANDS],
            bottom: groom.centre.y + groom.size.y * 0.075,
            step: groom.size.y * (0.47 - 0.075) / (BANDS - 1) as f32,
        }
    }

    fn insert(&mut self, tri: [Vec3; 3], centre: Vec2) {
        static RAYS: OnceLock<[Vec2; SECTORS]> = OnceLock::new();
        let rays = RAYS.get_or_init(|| {
            std::array::from_fn(|i| {
                let (x, z) = (TAU * i as f32 / SECTORS as f32).sin_cos();
                Vec2::new(x, z)
            })
        });
        let [a, b, c] = tri;
        let first = ((a.y.min(b.y).min(c.y) - self.bottom) / self.step).ceil() as i32;
        let last = ((a.y.max(b.y).max(c.y) - self.bottom) / self.step).floor() as i32;
        for row in first.max(0)..=last.min(BANDS as i32 - 1) {
            let y = self.bottom + row as f32 * self.step;
            let mut points = [(a, b), (b, c), (c, a)]
                .into_iter()
                .filter(|(p, q)| (p.y > y) != (q.y > y))
                .map(|(p, q)| p.xz().lerp(q.xz(), (y - p.y) / (q.y - p.y)) - centre);
            let (Some(p), Some(q)) = (points.next(), points.next()) else {
                continue;
            };
            let edge = q - p;
            let numerator = p.perp_dot(edge);
            for (&ray, radius) in rays.iter().zip(&mut self.radii[row as usize]) {
                let det = ray.perp_dot(edge);
                if det.abs() > 1e-8 {
                    let along = p.perp_dot(ray) / det;
                    if (0.0..=1.).contains(&along) {
                        *radius = radius.max(numerator / det);
                    }
                }
            }
        }
    }

    /// A single meridian lookup per lock. Interpolation is periodic at the nape.
    pub(super) fn meridian(&self, angle: f32, groom: &Groom) -> Meridian {
        let column = angle.rem_euclid(TAU) * (SECTORS as f32 / TAU);
        let i = column.floor() as usize % SECTORS;
        let (x, z) = angle.sin_cos();
        let head_radius = 0.5 / (x / groom.size.x).hypot(z / groom.size.z);
        let radii = std::array::from_fn(|row| {
            let y = self.bottom + row as f32 * self.step;
            let lat = ((y - groom.centre.y) / (groom.size.y * 0.5)).clamp(0., 1.);
            let fallback = head_radius * (1. - lat * lat).sqrt();
            let r = |s| match self.radii[row][s] {
                0. => fallback,
                radius => radius,
            };
            r(i).lerp(r((i + 1) % SECTORS), column.fract())
        });
        Meridian {
            radii,
            bottom: self.bottom,
            step: self.step,
        }
    }
}

pub(super) struct Meridian {
    radii: [f32; BANDS],
    bottom: f32,
    step: f32,
}

impl Meridian {
    pub(super) fn radius(&self, y: f32) -> f32 {
        let t = ((y - self.bottom) / self.step).clamp(0., (BANDS - 1) as f32);
        let i = (t as usize).min(BANDS - 2);
        self.radii[i].lerp(self.radii[i + 1], t - i as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::humans::{sample_person, HumanPoseKind};

    #[test]
    fn roots_follow_an_asymmetric_skull_inside_the_head_bounds() {
        let person = sample_person(
            19,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        let size = Vec3::new(0.105, 0.13, 0.119);
        let groom = Groom::new(&person, -size, size);
        let mut crown = Crown::new(&groom);
        // The wide lower face does not define either horizontal crown radius.
        // This frustum also shifts its centre as it narrows towards the top.
        let band = |a: f32, y: f32| {
            let (s, c) = a.sin_cos();
            Vec3::new(
                0.009 + y * 0.05 + s * (0.076 - y * 0.24),
                y,
                c * (0.088 - y * 0.31),
            )
        };
        for i in 0..80 {
            let a = i as f32 * TAU / 80.;
            let b = (i + 1) as f32 * TAU / 80.;
            let (p, q, r, s) = (band(a, 0.), band(b, 0.), band(b, 0.13), band(a, 0.13));
            crown.insert([p, q, r], Vec2::ZERO);
            crown.insert([p, r, s], Vec2::ZERO);
        }
        for y in [0.023, 0.057, 0.096, 0.115] {
            for side in [-1., 1.] {
                let a = side * std::f32::consts::FRAC_PI_2;
                let want = band(a, y).x.abs();
                assert!((crown.meridian(a, &groom).radius(y) - want).abs() < 0.0002);
            }
            let seam = |a| crown.meridian(a, &groom).radius(y);
            assert!((seam(-0.0001) - seam(0.0001)).abs() < 0.00002);
        }
    }
}
