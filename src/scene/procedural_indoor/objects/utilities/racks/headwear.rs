//! Empty headwear rests on the free end of a coat stand. The crown has a
//! lining and an open underside, with the post carrying the weight inside.
use super::*;
use crate::scene::procedural_indoor::{
    geometry::{ProfileJoints, RevolvedOutline},
    materials::garment_stock,
};

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub(crate) enum Style {
    WatchCap,
    Bucket,
    Felt,
}

#[derive(Debug, serde::Serialize)]
pub(crate) struct Hat {
    pub style: Style,
    pub radius_m: f32,
    pub crown_m: f32,
    pub brim_m: f32,
    pub slope_m: f32,
    pub aspect: f32,
    pub yaw: f32,
    pub dye: usize,
    pub band: usize,
}

impl Hat {
    pub(crate) fn sample(o: &IndoorObject, p: &RackProgram, version: u32) -> Option<Self> {
        if version < PERSONAL_ITEMS_VERSION || p.rail {
            return None;
        }
        let mut rng = stream(o.seed, u64::from_le_bytes(*b"HatStand"));
        if !rng.random_bool(0.53) {
            return None;
        }
        let style = match rng.random_range(0..5) {
            0 | 1 => Style::WatchCap,
            2 | 3 => Style::Bucket,
            _ => Style::Felt,
        };
        let (brim_m, slope_m) = match style {
            Style::WatchCap => (0.010, 0.),
            Style::Bucket => (
                rng.random_range(0.032..0.056),
                rng.random_range(0.021..0.044),
            ),
            Style::Felt => (
                rng.random_range(0.041..0.075),
                rng.random_range(-0.008..0.011),
            ),
        };
        let crown_m = rng.random_range(0.085..0.122);
        let radius_m = rng.random_range(0.078..0.091);
        let aspect = rng.random_range(1.045..1.16);
        let low = p.height - crown_m - f32::max(slope_m, 0.) - 0.006;
        if (radius_m + brim_m) * aspect > o.size.x.min(o.size.z) * 0.49
            || p.height + 0.012 > o.size.y
            || p.upright > radius_m * 0.42
            || p.hooks
                .iter()
                .any(|h| h.root_height + h.rise + 1.05 * p.upright + 0.008 > low)
        {
            return None;
        }
        let mut dye_rng = stream(
            o.finish_seed.unwrap_or(o.seed),
            u64::from_le_bytes(*b"HatCloth"),
        );
        let dye = garment_stock::sample_slot(&mut dye_rng);
        let band = if dye_rng.random_bool(0.51) {
            garment_stock::contrasting_slot(dye, &mut dye_rng)
        } else {
            dye
        };
        Some(Self {
            style,
            radius_m,
            crown_m,
            brim_m,
            slope_m,
            aspect,
            yaw: rng.random_range(-PI..PI),
            dye,
            band,
        })
    }

    pub(super) fn build(&self, a: &mut Assembly, p: &RackProgram) {
        let r = self.radius_m;
        let y = -self.crown_m;
        let lip = r + self.brim_m;
        let edge = y - self.slope_m;
        let outline = RevolvedOutline::superellipse(24, 2., Vec2::new(1., self.aspect));
        let tf =
            Transform::from_xyz(0., p.height, 0.).with_rotation(Quat::from_rotation_y(self.yaw));
        let post = p.upright;
        // From the inner pole across the contact ring to the turned hem,
        // then back up the outside. The band owns its strip of this surface.
        let (profile, joints, band) = match self.style {
            Style::WatchCap => (
                [
                    (0., 0.002),
                    (post, 0.),
                    (r * 0.67, y * 0.14),
                    (r * 0.91, y * 0.46),
                    (r - 0.004, y * 0.75),
                    (r - 0.004, y + 0.006),
                    (r, y),
                    (lip - 0.003, y),
                    (lip, y + 0.004),
                    (lip, y * 0.71),
                    (lip - 0.003, y * 0.67),
                    (r, y * 0.67),
                    (r * 0.98, y * 0.44),
                    (r * 0.85, y * 0.23),
                    (r * 0.63, y * 0.075),
                    (r * 0.36, 0.003),
                    (0., 0.009),
                ],
                ProfileJoints::Smooth,
                7..11,
            ),
            Style::Felt | Style::Bucket => {
                let felt = matches!(self.style, Style::Felt);
                let top = r * if felt { 0.85 } else { 0.76 };
                (
                    [
                        (0., 0.0015),
                        (post, 0.),
                        (top * 0.84, -0.004),
                        (top - 0.004, -0.009),
                        (r - 0.004, y + 0.003),
                        (r, y),
                        (lip - 0.003, edge),
                        (lip, edge + 0.001),
                        (lip, edge + 0.004),
                        (r, y + 0.005),
                        (r + 0.002, y + 0.009),
                        (r - 0.001, y + 0.029),
                        (r - 0.005, y + 0.030),
                        (top, -0.006),
                        (top * 0.92, 0.002),
                        (top * 0.58, if felt { 0.011 } else { 0.004 }),
                        (0., 0.005),
                    ],
                    ProfileJoints::Creased,
                    10..12,
                )
            }
        };
        let fabric = if matches!(self.style, Style::Bucket) {
            Surface::Fabric
        } else {
            Surface::FabricAlt
        };
        let main = format!("clothes#finish{}", self.dye);
        let g = a.part(fabric, &main);
        if self.band == self.dye {
            outline.sweep(g, &profile, joints, tf);
        } else {
            outline.sweep_range(g, &profile, 0..band.start, joints, tf);
            outline.sweep_range(g, &profile, band.end..profile.len() - 1, joints, tf);
            let trim = a.part(fabric, &format!("clothes#finish{}", self.band));
            outline.sweep_range(trim, &profile, band, joints, tf);
        }
    }
}
