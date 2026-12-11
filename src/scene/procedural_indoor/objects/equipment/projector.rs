//! Projector housings, optics and cable ports share one physical construction.
mod casework;
mod controls;
mod legacy;
mod optics;
#[cfg(test)]
mod tests;

use super::*;

use casework::Cooling;
use controls::Controls;
use optics::Optics;
pub(crate) const PANEL_VERSION: u32 = 442;

#[derive(Debug, Clone, serde::Serialize)]
pub struct ProjectorProgram {
    pub body: Vec3,
    pub foot: f32,
    pub roundness: f32,
    pub taper: f32,
    pub lens_x: f32,
    pub lens_y: f32,
    pub lens_radius: f32,
    pub housing: Surface,
    pub feet_span: Vec2,
    pub controls: usize,
    pub vents: usize,
}
#[derive(serde::Serialize)]
pub(crate) struct Panels {
    pub cooling: Cooling,
    pub controls: Controls,
    pub optics: Optics,
}

pub fn parameters(o: &IndoorObject) -> ProjectorProgram {
    construction(o, bevy_zeroverse_capture::GENERATOR_VERSION).0
}

pub(crate) fn construction(o: &IndoorObject, version: u32) -> (ProjectorProgram, Option<Panels>) {
    let mut p = body_parameters(o);
    if version < PANEL_VERSION {
        return (p, None);
    }
    let cooling = Cooling::sample(&p, o.seed);
    p.vents = [cooling.left, cooling.right]
        .into_iter()
        .flatten()
        .map(|g| g.count)
        .sum();
    let panels = Panels {
        cooling,
        controls: Controls::sample(&p, o.seed),
        optics: Optics::sample(&p, o.seed),
    };
    (p, Some(panels))
}

// Beam and cable admission only need the body, lens axis and connection frame.
pub(crate) fn body_parameters(o: &IndoorObject) -> ProjectorProgram {
    let mut r = stream(o.seed, 0x50524f4a45435452);
    let body = o.size
        * Vec3::new(
            r.random_range(0.72..0.98),
            r.random_range(0.57..0.90),
            r.random_range(0.65..0.86),
        );
    let foot = (o.size.y * r.random_range(0.045_f32..0.13)).min(o.size.y - body.y - 0.002);
    let lens_x = body.x * r.random_range(-0.28..0.27);
    ProjectorProgram {
        body,
        foot,
        roundness: r.random_range(2.6..9.0),
        taper: r.random_range(0.85..0.99),
        lens_x,
        lens_y: foot + body.y * r.random_range(0.38..0.62),
        lens_radius: body.y.min(body.x) * r.random_range(0.20..0.32),
        housing: if r.random_bool(0.38) {
            Surface::Metal
        } else {
            Surface::Plastic
        },
        feet_span: Vec2::new(r.random_range(0.24..0.30), r.random_range(0.22..0.27)),
        controls: r.random_range(2..=6),
        vents: r.random_range(5..=14),
    }
}
impl ProjectorProgram {
    fn front_z(&self, x: f32) -> f32 {
        self.body.z
            * 0.5
            * (1. - (x.abs() / (self.body.x * 0.5)).powf(self.roundness))
                .max(0.)
                .powf(1. / self.roundness)
    }
    pub fn lens(&self) -> Vec3 {
        Vec3::new(self.lens_x, self.lens_y, self.front_z(self.lens_x))
    }
    /// Front of the visible optical glass. Beam admission starts just beyond it.
    pub fn optical_origin(&self) -> Vec3 {
        self.lens() + Vec3::Z * (self.body.z * 0.045 + 0.0014)
    }
    fn port_surface(&self) -> Vec3 {
        let x = self.body.x * 0.19;
        Vec3::new(x, self.foot + self.body.y * 0.28, -self.front_z(x))
    }
    pub fn port_normal(&self) -> Vec3 {
        let p = self.port_surface();
        Vec3::new(
            (p.x / (self.body.x * 0.5)).powf(self.roundness - 1.) / self.body.x,
            0.,
            -(-p.z / (self.body.z * 0.5)).powf(self.roundness - 1.) / self.body.z,
        )
        .normalize()
    }
    pub fn power_port(&self) -> Vec3 {
        self.port_surface() + self.port_normal() * 0.001
    }
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, version: u32) {
    let (p, panels) = construction(o, version);
    let l = o.kind.class_name();
    let s = p.body;
    if let Some(panels) = &panels {
        casework::build(a, &p, l, &panels.cooling);
    } else {
        legacy::housing(a, &p, l);
    }
    for x in [-1., 1.] {
        for z in [-1., 1.] {
            a.part(Surface::Rubber, l).cylinder(
                s.x.min(s.z) * 0.032,
                p.foot,
                Transform::from_xyz(
                    x * s.x * p.feet_span.x,
                    p.foot * 0.5,
                    z * s.z * p.feet_span.y,
                ),
            );
        }
    }
    if let Some(panels) = panels {
        panels.optics.build(a, &p, l);
        panels.controls.build(a, &p, l);
    } else {
        legacy::face(a, &p, l);
    }
    a.part(Surface::Ink, l).cuboid(
        Vec3::new(0.014, 0.008, 0.0008),
        0.0002,
        Transform::from_translation(p.port_surface() + p.port_normal() * 0.0002)
            .with_rotation(Quat::from_rotation_arc(Vec3::Z, p.port_normal())),
    );
}
