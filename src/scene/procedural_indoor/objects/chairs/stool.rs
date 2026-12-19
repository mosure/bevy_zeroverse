//! Counter, dining and low stools fitted to their support surface.
use super::*;
mod base;
mod fit;
mod sled;
mod step;
use super::seat::FITTED;
use crate::scene::procedural_indoor::geometry::{
    CushionProfile, CushionSurface, ProfileJoints, RevolvedOutline,
};
#[cfg(test)]
mod tests;
pub use fit::SeatedSupport;
pub(super) use fit::{clearance_boxes, seat};
pub(crate) use fit::{fitted_envelope, same_floor, FIT_VERSION};

#[derive(Debug, Clone, serde::Serialize)]
pub struct StoolProgram {
    pub seat_height_m: f32,
    pub back_gap_m: f32,
    pub back_height_m: f32,
    pub back_curve_m: f32,
    pub radius_fraction: f32,
    pub seat_aspect: f32,
    pub seat_roundness: f32,
    pub padding_m: f32,
    pub base: u8,
    pub legs: u32,
    pub foot_spread: f32,
    pub footrest_height_m: f32,
    pub phase: f32,
    pub cover: Surface,
    pub frame: Surface,
}

pub fn parameters(o: &IndoorObject) -> StoolProgram {
    parameters_at(o, bevy_zeroverse_capture::GENERATOR_VERSION)
}

pub(crate) fn parameters_at(o: &IndoorObject, version: u32) -> StoolProgram {
    let mut r = stream(o.seed, 6431);
    let base = r.random_range(0..3);
    let current = version >= FIT_VERSION;
    let height = if current { fit::seat(o) } else { 0.47 };
    let mut back = stream(o.seed, 0x5354_4241_434b);
    let gap = if current {
        back.random_range(0.066..0.15)
    } else {
        0.13
    };
    let mut p = StoolProgram {
        seat_height_m: height,
        back_gap_m: gap,
        back_height_m: if current {
            back.random_range(0.105..(0.305_f32 - gap).min(0.213))
        } else {
            0.14
        },
        back_curve_m: if current {
            back.random_range(0.025..0.060)
        } else {
            0.045
        },
        radius_fraction: r.random_range(0.30..0.38),
        seat_aspect: r.random_range(0.72..1.0),
        seat_roundness: r.random_range(2.0..7.0),
        padding_m: r.random_range(0.03..0.055),
        base,
        legs: r.random_range(3..=4),
        foot_spread: r.random_range(0.95..1.17),
        footrest_height_m: {
            let rise = r.random_range(0.15..0.24);
            if version >= fit::RIM_VERSION && step::needs_step(height) {
                // On a tall seat, sample the drop from the knee instead of
                // extending a low dining stretcher with the leg length.
                let drop = 0.402 - (rise - 0.15) * (0.068 / 0.09);
                (height - drop).max(0.09)
            } else {
                rise + (height - 0.47) * 0.88
            }
        },
        phase: r.random_range(0.0..TAU),
        cover: [
            Surface::Wood,
            Surface::Leather,
            Surface::FabricAlt,
            Surface::Plastic,
        ][r.random_range(0..4)],
        frame: if base == 0 && r.random_bool(0.55) {
            Surface::WoodEdge
        } else {
            [Surface::Chrome, Surface::Metal][r.random_range(0..2)]
        },
    };
    if current {
        let thickness = (p.padding_m - 0.030) / 0.025;
        p.padding_m = match p.cover {
            Surface::Wood => 0.019 + 0.017 * thickness,
            Surface::Plastic => 0.018 + 0.020 * thickness,
            _ => 0.039 + 0.028 * thickness,
        };
    }
    if version >= fit::RIM_VERSION && step::needs_step(height) && p.base == 0 {
        // Aim the open sector at the feet without locking the legs to an axis.
        p.phase = TAU * (0.75 + 0.5 / p.legs as f32) + (p.phase / TAU - 0.5) * 0.24;
    }
    p
}

impl StoolProgram {
    fn socket_height(&self, at: Vec2, bearing: Option<&CushionSurface>) -> f32 {
        let bottom = self.seat_height_m - self.padding_m;
        let rise = bearing.map_or(0., |surface| {
            (self.padding_m + 0.004) * 0.5 - surface.height(at).unwrap_or(0.)
        });
        bottom + rise + 0.002
    }
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, version: u32) {
    let p = parameters_at(o, version);
    let radius = o.size.x.min(o.size.z) * p.radius_fraction;
    let half = Vec3::new(radius, 0., radius * p.seat_aspect);
    let mut bearing = None;
    if matches!(p.cover, Surface::Wood | Surface::Plastic) && version >= FITTED {
        // Independent eased upper edge and underside tooling. A continuous
        // radial normal field avoids a row of mirror-like facets on plastic.
        let mut r = stream(o.seed, u64::from_le_bytes(*b"StoolRim"));
        let top = p.padding_m * r.random_range(0.15..0.34);
        let bottom = p.padding_m * r.random_range(0.08..0.29);
        let half_h = p.padding_m * 0.5;
        let g = a.part(p.cover, "chair");
        g.reserve_mesh(8 * 49, 48 * 24);
        RevolvedOutline::superellipse(48, p.seat_roundness, Vec2::new(1., p.seat_aspect)).sweep(
            g,
            &[
                (0., -half_h),
                (radius - bottom, -half_h),
                (radius, -half_h + bottom),
                (radius, half_h - top),
                (radius - top, half_h),
                (0., half_h),
            ],
            ProfileJoints::Smooth,
            Transform::from_xyz(0., p.seat_height_m - half_h, 0.),
        );
    } else if matches!(p.cover, Surface::Wood | Surface::Plastic) {
        let outline: Vec<_> = (0..48)
            .map(|i| {
                let t = i as f32 * TAU / 48.;
                Vec2::new(
                    t.cos().signum() * t.cos().abs().powf(2. / p.seat_roundness) * half.x,
                    t.sin().signum() * t.sin().abs().powf(2. / p.seat_roundness) * half.z,
                )
            })
            .collect();
        a.part(p.cover, "chair").profile_slab(
            &outline,
            p.padding_m,
            0.006,
            Transform::from_xyz(0., p.seat_height_m - p.padding_m * 0.5, 0.),
        );
    } else {
        // The compressed center stays on the human seating datum; increasing
        // the crown by the dish depth keeps its underside on the supports.
        let dish = 0.004;
        let size = Vec3::new(half.x * 2., p.padding_m + dish, half.z * 2.);
        let profile = CushionProfile {
            roundness: p.seat_roundness,
            crown: 3.5,
            dish,
        };
        let tf = Transform::from_xyz(0., p.seat_height_m - (p.padding_m - dish) * 0.5, 0.);
        let g = a.part(p.cover, "chair");
        if version >= FITTED {
            let mut r = stream(o.seed, u64::from_le_bytes(*b"SeatCuts"));
            g.cut_cushion(
                size,
                profile,
                tf,
                Vec2::new(r.random_range(0.0..2.4), r.random_range(0.0..2.4)),
                r.random_bool(0.32),
            );
            if p.base != 1 {
                // Only the top face is compressed. Reflect the undished profile
                // to obtain the actual lower triangle at each mounting point.
                bearing = Some(CushionSurface::new(
                    size,
                    CushionProfile {
                        dish: 0.,
                        ..profile
                    },
                ));
            }
        } else {
            g.cushion(size, profile, tf);
        }
    }
    let underside = p.seat_height_m - p.padding_m;
    let step = p.step(o, version);
    base::build(a, &p, radius, version, o.seed, bearing.as_ref(), step);
    if let Some(step) = step {
        step.build(a, &p);
    }

    if version >= back::FITTED_FRAME_VERSION && !is_backless(o) {
        let bottom = p.seat_height_m + p.back_gap_m;
        let g = a.part(p.cover, "chair");
        let panel = p.panel(o, version);
        let skin = g.chair_back_grid(
            panel.width,
            p.back_height_m,
            [p.back_curve_m, 0., panel.rake, panel.gauge, 0., 0.],
            Transform::from_xyz(0., bottom, panel.corners),
        );
        let sockets = [2, 10].map(|col| skin.point(g, 0, col, 0.5) + Vec3::Y * 0.003);
        let stock = (radius * 0.046).clamp(0.0065, 0.009);
        let bend = (half.z * 0.11).min(0.018);
        for socket in sockets {
            let root = Vec3::new(socket.x, underside - stock, half.z * 0.18);
            // A welded saddle picks up the underside, including a dished pad.
            a.box_part(
                p.frame,
                "chair",
                Vec3::new(root.x, underside, root.z),
                Vec3::new(3.2 * stock, 2. * stock, half.z * 0.27),
                stock * 0.25,
            );
            let mut rear = half.z + stock + 0.003 + bend;
            if version >= fit::RIM_VERSION {
                rear = rear
                    .max(socket.z + 0.014)
                    .min(0.5 * o.size.z - stock - 0.002);
            }
            let path = back_mount::rounded_stay(
                root,
                rear,
                p.seat_height_m + p.back_gap_m * 0.48,
                bend,
                socket,
            );
            a.part(p.frame, "chair").tube(&path, stock, 10);
        }
    } else if version >= FIT_VERSION && !is_backless(o) {
        let z = radius * p.seat_aspect * 0.70;
        let bottom = p.seat_height_m + p.back_gap_m;
        let h = p.back_height_m;
        let t = 0.70;
        let post_x = radius * 0.80 * t;
        // Terminate both posts inside the rear skin at panel mid-height.
        let socket_z = z + p.back_curve_m * (1. - t * t) + 0.5 * h * 0.045 + 0.014;
        for side in [-1., 1.] {
            a.part(p.frame, "chair").rod(
                Vec3::new(side * post_x, underside, z * 0.83),
                Vec3::new(side * post_x, bottom + h * 0.5, socket_z),
                0.012,
            );
        }
        a.part(p.cover, "chair").chair_back_contour(
            radius * 1.6,
            h,
            [p.back_curve_m, 0., 0.045, 0.025, 0., 0.],
            Transform::from_xyz(0., bottom, z),
        );
    } else if !is_backless(o) {
        for side in [-1., 1.] {
            a.part(p.frame, "chair").rod(
                Vec3::new(side * radius * 0.60, underside, radius * 0.55),
                Vec3::new(side * radius * 0.60, 0.68, radius * 0.76),
                0.012,
            );
        }
        a.part(p.cover, "chair").chair_back_contour(
            radius * 1.5,
            0.14,
            [0.045, 0., 0.03, 0.023, 0.006, 0.],
            Transform::from_xyz(0., 0.60, radius * 0.76),
        );
    }
}
