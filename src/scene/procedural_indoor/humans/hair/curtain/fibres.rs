//! Material coordinates for hair that flows over the crown and falls loose.
use super::super::{HairProgram, HairStyle};
use bevy::prelude::*;
use std::f32::consts::TAU;

pub(in crate::scene::procedural_indoor::humans::hair) struct Fibres {
    centre: Vec3,
    inv_radii: Vec3,
    origin: Vec2,
    shear: f32,
    scale: f32,
    release: f32,
    transition: f32,
}

impl Fibres {
    pub fn for_cut(
        style: HairStyle,
        centre: Vec3,
        size: Vec3,
        part: f32,
        program: &HairProgram,
    ) -> Option<Self> {
        (style.loose() && style != HairStyle::Locs).then(|| {
            let comb = program.comb_angle_rad.unwrap_or_default();
            Self {
                centre,
                inv_radii: 2. * size.recip(),
                // Both poles of the chart are outside the worn crown. The
                // forward pole can shift with a side part or a swept cut.
                origin: Vec2::new(0.63 * part + 0.26 * comb.sin(), -1.32),
                shear: program.crown_whorl * 0.12 + program.sweep * 0.10,
                scale: size.x,
                release: centre.y - size.y * 0.23,
                transition: size.y * 0.27,
            }
        })
    }

    pub fn period(&self) -> f32 {
        TAU * self.scale
    }

    /// Stereographic projection from below the chin keeps the vertex of the
    /// head regular. Log-polar coordinates turn away from the front part and
    /// run down the back and temples. Both surfaces use the same rest point.
    pub fn crown(&self, p: Vec3) -> Vec2 {
        let n = ((p - self.centre) * self.inv_radii).normalize_or(Vec3::Y);
        let r = n.xz() / (1. + n.y).max(0.10) - self.origin;
        let v = 0.5 * r.length_squared().max(0.0001).ln();
        Vec2::new(r.x.atan2(r.y) + self.shear * v, v) * self.scale
    }
}

#[derive(Default)]
pub(super) struct Column {
    uv: Vec2,
    previous_crown: Vec2,
}

impl Column {
    /// Below the nape the material travels down this particular lock.
    /// Blend the local increments so the phase survives the handoff and
    /// stripes on a bent length follow the fibres all the way to its tip.
    pub fn advance(&mut self, fibres: &Fibres, p: Vec3, distance: f32) -> Vec2 {
        let below = (fibres.release - p.y) / fibres.transition;
        if below >= 1. {
            self.uv.y += distance;
        } else {
            let here = fibres.crown(p);
            if below <= 0. || distance == 0. {
                self.uv = here;
            } else {
                let mut step = here - self.previous_crown;
                let period = fibres.period();
                step.x -= (step.x / period).round() * period;
                self.uv += step.lerp(Vec2::Y * distance, super::super::cut::smooth(below));
            }
            self.previous_crown = here;
        }
        self.uv
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crown_fibres_stay_resolved_across_the_worn_part_temples_and_nape() {
        let mut min_area = f32::INFINITY;
        for seed in 0..64 {
            let program = HairProgram::sample(seed);
            let radii = Vec3::new(0.078 + 0.018 * program.layers, 0.123, 0.10);
            let chart = Fibres::for_cut(
                HairStyle::WavyLong,
                Vec3::ZERO,
                2. * radii,
                program.sweep * 0.6,
                &program,
            )
            .unwrap();
            for (yaw, pitch) in [
                (0_f32, 0_f32),
                (0., 0.65),
                (0., 1.76),
                (-1.60, 1.25),
                (1.60, 1.25),
                (2.30, 1.1),
                (-2.30, 1.1),
                (std::f32::consts::PI, 0.78),
            ] {
                let dir = Vec3::new(
                    pitch.sin() * yaw.sin(),
                    pitch.cos(),
                    pitch.sin() * yaw.cos(),
                );
                let p = radii * dir;
                let n = (dir / radii).normalize();
                let u = n.any_orthonormal_vector();
                let derivative =
                    |d| (chart.crown(p + d * 0.0002) - chart.crown(p - d * 0.0002)) / 0.0004;
                let (a, b) = (derivative(u), derivative(n.cross(u)));
                let area = a.perp_dot(b).abs();
                min_area = min_area.min(area);
                assert!(
                    area > 0.18 && a.length().max(b.length()) < 6.,
                    "distorted chart: {seed} {p} {a} {b}"
                );
            }
        }
        println!("minimum fitted crown UV area per unit surface area: {min_area:.3}");
    }

    #[test]
    fn the_fitted_material_continues_along_each_free_length_without_phase_resets() {
        let p = HairProgram::sample(60);
        let chart = Fibres::for_cut(
            HairStyle::CurlyLong,
            Vec3::ZERO,
            Vec3::new(0.16, 0.25, 0.21),
            0.35,
            &p,
        )
        .unwrap();
        let mut column = Column::default();
        let mut previous = Vec3::ZERO;
        let mut previous_uv = Vec2::ZERO;
        for i in 0..=100 {
            let t = i as f32 / 100.;
            let point = Vec3::new(
                0.045 + 0.017 * (12. * t).sin(),
                0.105 - 0.51 * t,
                0.096 + 0.025 * (14. * t).cos(),
            );
            let ds = if i == 0 { 0. } else { point.distance(previous) };
            let uv = column.advance(&chart, point, ds);
            if point.y >= chart.release {
                assert_eq!(uv, chart.crown(point));
            }
            if point.y <= chart.release - chart.transition {
                assert!((uv - previous_uv - ds * Vec2::Y).length() < 1e-7);
            }
            if i > 0 {
                assert!(
                    uv.distance(previous_uv) < 4. * ds,
                    "fibre phase jumped at {i}"
                );
            }
            previous = point;
            previous_uv = uv;
        }
    }
}
