//! An all-in-one conferencing appliance. Its optics are physical scene geometry.
use super::*;
use crate::scene::procedural_indoor::materials::input_housing::{Housing, LidStock};
mod mesh;
#[cfg(test)]
mod tests;

pub(crate) const VERSION: u32 = 368;
pub(crate) const ABOVE_DISPLAY: u32 = 1;
pub(crate) const REFINED: u32 = 2;
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Shell {
    Tapered,
    Wraparound,
    EndCaps,
    Wedge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Optics {
    Central,
    Offset,
    Dual,
}

/// Installed envelope including rear bracket, optical barrel and mounting pitch.
pub fn dimensions(seed: u64) -> Vec3 {
    dimensions_for(seed, REFINED)
}

pub(crate) fn dimensions_for(seed: u64, variant: u32) -> Vec3 {
    let mut r = stream(seed, u64::from_le_bytes(*b"VCasSize"));
    let (width, height, depth) = match r.random_range(0..10) {
        0..=3 => (0.40..0.53, 0.057..0.081, 0.058..0.085),
        4..=7 => (0.63..0.78, 0.077..0.106, 0.078..0.113),
        _ => (0.82..0.96, 0.085..0.125, 0.107..0.140),
    };
    let mut size = Vec3::new(
        r.random_range(width),
        r.random_range(height) * 1.22,
        r.random_range(depth) * 1.20,
    );
    if variant & REFINED != 0 {
        // Shared electronic platforms take different lengths of speaker wing.
        // Adjacent chassis sizes overlap while each lens still fits its housing.
        size.x *= r.random_range(0.84..1.16);
        size.y *= r.random_range(0.91..1.10);
        size.z = (size.z * r.random_range(0.91..1.12)).clamp(size.y * 0.65, size.y * 1.62);
    }
    size
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Program {
    pub optics: Optics,
    pub shell: Shell,
    pub alternate_grille: bool,
    pub lens_x_m: f32,
    pub secondary_x_m: Option<f32>,
    pub aperture_radius_m: f32,
    pub window_center_x_m: f32,
    pub window_width_m: f32,
    pub end_radius_m: f32,
    pub pitch_rad: f32,
    pub facing: Surface,
    pub light_facing: bool,
}

impl Program {
    pub fn fit(o: &IndoorObject) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"VBarBody"));
        let optics = match r.random_range(0..10) {
            0..=4 => Optics::Central,
            5..=7 => Optics::Offset,
            _ => Optics::Dual,
        };
        let sign = if r.random_bool(0.5) { 1. } else { -1. };
        let span = match optics {
            Optics::Dual => r.random_range(1.34..1.81),
            _ => r.random_range(0.68..1.22),
        } * o.size.y;
        let span = span.min(o.size.x * 0.33);
        let center = sign
            * o.size.x
            * match optics {
                Optics::Offset => r.random_range(0.15..0.27),
                _ => r.random_range(0.0..0.025),
            };
        let second = (optics == Optics::Dual).then_some(center + sign * span * 0.25);
        let lens_x = second.map_or(center, |x| 2. * center - x);
        let radius = (o.size.y * r.random_range(0.15..0.24))
            .min(span * if second.is_some() { 0.205 } else { 0.405 });
        let mut stock = stream(
            o.finish_seed.unwrap_or(o.seed),
            u64::from_le_bytes(*b"VBarSkin"),
        );
        let mut die = stream(o.seed, u64::from_le_bytes(*b"BarShell"));
        let refined = o.variant & REFINED != 0;
        let shell = if refined {
            match die.random_range(0..4) {
                0 => Shell::Wraparound,
                1 => Shell::EndCaps,
                2 => Shell::Wedge,
                _ => Shell::Tapered,
            }
        } else {
            Shell::Tapered
        };
        Self {
            optics,
            shell,
            alternate_grille: refined && die.random_bool(0.56),
            lens_x_m: lens_x,
            secondary_x_m: second,
            aperture_radius_m: radius,
            window_center_x_m: center,
            window_width_m: span,
            end_radius_m: r.random_range(0.20..0.62) * o.size.y.min(0.10 * o.size.x),
            pitch_rad: if o.variant & ABOVE_DISPLAY != 0 {
                r.random_range(0.068..0.175)
            } else {
                r.random_range(-0.053..0.046)
            },
            facing: if stock.random_bool(0.60) {
                Surface::Fabric
            } else {
                Surface::Metal
            },
            light_facing: stock.random_bool(0.27),
        }
    }

    pub(crate) fn transform(self, o: &IndoorObject) -> Transform {
        Transform::from_xyz(0., o.size.y * 0.5, 0.)
            .with_rotation(Quat::from_rotation_x(self.pitch_rad))
    }

    pub(crate) fn primary_lens(self, o: &IndoorObject) -> Vec3 {
        self.transform(o).transform_point(Vec3::new(
            self.lens_x_m,
            0.,
            mesh::lens_z(o, self.aperture_radius_m),
        ))
    }

    fn facing_label(self) -> &'static str {
        match (self.light_facing, self.alternate_grille) {
            (false, false) => "video_bar#finish480#uv_local",
            (true, false) => "video_bar#finish481#uv_local",
            (false, true) => "video_bar#finish483#uv_local",
            (true, true) => "video_bar#finish484#uv_local",
        }
    }
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject) {
    mesh::build(a, o, Program::fit(o));
}
