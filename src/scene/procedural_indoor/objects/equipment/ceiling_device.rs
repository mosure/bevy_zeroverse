//! Passive ceiling devices. Their optics are visible geometry in the room.
use super::*;
use crate::scene::procedural_indoor::materials::input_housing::{Housing, LidStock};

mod access_point;
pub(crate) use access_point::Cover;
mod mesh;
pub(super) use mesh::build;
pub(super) use mesh::lens;
#[cfg(test)]
mod tests;

pub(crate) const VERSION: u32 = 412;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Form {
    Dome,
    Turret,
    Bullet,
    Disc,
    Square,
    Oblong,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Stock {
    pub form: Form,
    pub size: Vec3,
    pub pitch_rad: f32,
    pub face_fraction: f32,
    pub indicator_offset: f32,
    pub annular_indicator: bool,
}

impl Stock {
    pub fn sample(kind: ObjectKind, seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"RoofUnit"));
        let form = match kind {
            ObjectKind::SecurityCamera => match r.random_range(0..10) {
                0..=3 => Form::Dome,
                4..=7 => Form::Turret,
                _ => Form::Bullet,
            },
            ObjectKind::WirelessAccessPoint => match r.random_range(0..10) {
                0..=4 => Form::Disc,
                5..=7 => Form::Square,
                _ => Form::Oblong,
            },
            _ => unreachable!("expected a ceiling network device"),
        };
        let width: f32 = match form {
            Form::Dome | Form::Turret => r.random_range(0.105..0.190),
            Form::Bullet => r.random_range(0.063..0.105),
            _ => r.random_range(0.145..0.255),
        };
        let (depth, drop) = match form {
            Form::Dome => (width, width * r.random_range(0.54..0.77)),
            Form::Turret => (width, width * r.random_range(0.68..0.96)),
            Form::Bullet => (
                width * r.random_range(1.7..2.45),
                width * r.random_range(1.55..2.15),
            ),
            Form::Disc => (width, width * r.random_range(0.15..0.25)),
            Form::Square => (
                width * r.random_range(0.90..1.05),
                width * r.random_range(0.16..0.28),
            ),
            Form::Oblong => (
                width * r.random_range(0.61..0.80),
                width * r.random_range(0.18..0.30),
            ),
        };
        Self {
            form,
            size: Vec3::new(width, drop, depth),
            pitch_rad: match form {
                Form::Bullet => r.random_range(17_f32..47.).to_radians(),
                Form::Dome | Form::Turret => r.random_range(25_f32..68.).to_radians(),
                _ => 0.,
            },
            face_fraction: r.random_range(0.70..0.91),
            indicator_offset: r.random_range(-0.22..0.22),
            annular_indicator: form == Form::Disc && r.random_bool(0.39),
        }
    }

    pub(crate) fn apply(self, o: &mut IndoorObject) {
        o.variant = self.form as u32;
        o.size = self.size;
        o.solid = false;
    }

    pub(crate) fn forward(self) -> Vec3 {
        Vec3::new(0., -self.pitch_rad.sin(), self.pitch_rad.cos())
    }
}

pub(crate) fn mount_radius(size: Vec3) -> f32 {
    size.x.min(size.z) * 0.23
}
