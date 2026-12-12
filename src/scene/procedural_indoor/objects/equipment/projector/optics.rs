//! A plano-convex cover in an open focusing barrel. The cover's apex is the
//! same metric optical origin used to admit projectors and check screen throw.
use super::*;
use crate::scene::procedural_indoor::geometry::{ProfileJoints, RevolvedOutline};

#[derive(serde::Serialize)]
pub(crate) struct Optics {
    pub clear_radius: f32,
    pub sag: f32,
    pub air_gap: f32,
    lip: f32,
    pupil: f32,
}

impl Optics {
    pub(crate) fn sample(p: &ProjectorProgram, seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"ProjLens"));
        let clear_radius = p.lens_radius * r.random_range(0.54..0.83);
        // The curved cabinet may be closer on the inboard edge of an offset
        // lens. Keep even the rear element in front of that part of the skin.
        let nearest_x = (p.lens_x.abs() - clear_radius).max(0.);
        let clearance = p.optical_origin().z - p.front_z(nearest_x);
        let sag = (clear_radius * r.random_range(0.060..0.20)).min(clearance * 0.40);
        Self {
            clear_radius,
            sag,
            air_gap: (clear_radius * r.random_range(0.05..0.19)).min(clearance * 0.38),
            lip: (clear_radius * r.random_range(0.035..0.19)).min(p.body.z * 0.023),
            pupil: clear_radius * r.random_range(0.57..0.86),
        }
    }

    pub(super) fn build(&self, a: &mut Assembly, p: &ProjectorProgram, label: &str) {
        let r = self.clear_radius;
        let rear = -self.sag - self.air_gap;
        let tf = Transform::from_translation(p.optical_origin())
            .with_rotation(Quat::from_rotation_x(FRAC_PI_2));
        let outline = RevolvedOutline::round(24, 0., 0);
        let collar = p.lens_radius * 0.94;
        // Bury the root in the curved housing. Only the outer sleeve and rim
        // are drawn here, leaving the entire bore open for the glass.
        outline.sweep(
            a.part(Surface::Rubber, label),
            &[
                (p.lens_radius, -p.body.z * 0.23),
                (p.lens_radius, self.lip * 0.28),
                (collar, self.lip * 0.67),
            ],
            ProfileJoints::Creased,
            tf,
        );
        outline.sweep(
            a.part(Surface::Metal, label),
            &[
                (collar, self.lip * 0.67),
                (collar, self.lip),
                (r * 1.05, self.lip),
                (r, -self.sag),
            ],
            ProfileJoints::Creased,
            tf,
        );
        outline.sweep(
            a.part(Surface::ContainerGlass, label),
            &[
                (0., -self.sag),
                (r, -self.sag),
                (0.73 * r, -0.533 * self.sag),
                (0.40 * r, -0.16 * self.sag),
                (0.12 * r, 0.),
                (0., 0.),
            ],
            ProfileJoints::Smooth,
            tf,
        );
        outline.sweep(
            a.part(Surface::Rubber, label),
            &[(r, -self.sag), (self.pupil, rear)],
            ProfileJoints::Creased,
            tf,
        );
        outline.sweep(
            a.part(Surface::Ink, label),
            &[(self.pupil, rear), (0., rear)],
            ProfileJoints::Creased,
            tf,
        );
    }
}
