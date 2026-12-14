//! Upholstered seats. The frame bolts to the underside of the pan. Only the
//! upper face of the pan is allowed to engage the replaceable pads.
use super::*;
use crate::scene::procedural_indoor::geometry::CushionProfile;

pub(super) const FITTED: u32 = 474;
/// Centre shift of the upholstered pad relative to the support frame.
pub(super) const PAD_FORWARD: f32 = 0.015;

/// Side bearing for arm carriers. Both dimensions come from the installed pan.
#[derive(Clone, Copy)]
pub(super) struct Pan {
    pub half_span: f32,
    pub bottom: f32,
}

pub(super) fn build(
    a: &mut Assembly,
    p: &ChairProgram,
    size: Vec2,
    padding: f32,
    seed: u64,
    version: u32,
) -> Option<Pan> {
    let (width, depth) = (size.x, size.y);
    let mut cuts = (version >= FITTED).then(|| stream(seed, u64::from_le_bytes(*b"SeatCuts")));
    let pan = if let Some(r) = &mut cuts {
        // Fixed legs and runners need the corners of the original bearing
        // surface. A centre-mounted swivel can leave more of the lip free.
        let swivel = p.base_style < 4;
        let span = if swivel {
            r.random_range(0.835..0.936)
        } else {
            0.93
        };
        let nose: f32 = if swivel && p.seat_style == 1 {
            r.random_range(0.35..0.403)
        } else if swivel {
            r.random_range(0.416..0.47)
        } else {
            0.465
        };
        let rear = if swivel {
            r.random_range(0.399..0.446)
        } else {
            0.465
        };
        let engagement = (padding * r.random_range(0.055..0.095)).min(0.004);
        let height = 0.023 + engagement;
        let bevel = r.random_range(0.005..0.010);
        // Keep the narrowest split bolster over the *flat* pan, even on
        // shallow seats. Both pad centres sit 15 mm forward of the frame.
        let nose = if p.seat_style == 2 {
            let front_center =
                PAD_FORWARD + (depth * (1. - p.front_bolster_fraction) + 0.003) * 0.5;
            nose.max((front_center + bevel + 0.002) / depth)
        } else {
            nose
        };
        let bottom = p.seat_height_m - padding - 0.023;
        let g = a.part(Surface::Plastic, "chair");
        let first = g.positions.len();
        g.cuboid(
            Vec3::new(width * span, height, depth * (rear + nose)),
            bevel,
            Transform::from_xyz(0., bottom + height * 0.5, depth * (rear - nose) * 0.5),
        );
        if p.seat_style == 1 {
            // The thinnest pad at the sharpest drop can expose the plate
            // through a front corner. Clear the rolled equator by 2 mm.
            let t = (2. * (nose - PAD_FORWARD / depth)).max(0.);
            let relief = p.waterfall_drop_m * t.powi(3) + engagement + 0.002 - padding * 0.5;
            if relief > 0. {
                // Taper about the fixed lower face. Keep the centre bearing
                // and the hardware datum. Transform normals by the inverse transpose.
                let slope = relief / (nose * depth * height);
                for i in first..g.positions.len() {
                    let [_, y, z] = g.positions[i];
                    let scale = 1. + z * slope;
                    g.positions[i][1] = bottom + (y - bottom) * scale;
                    let [nx, ny, nz] = g.normals[i];
                    let ny = ny / scale;
                    g.normals[i] = Vec3::new(nx, ny, nz - ny * slope * (y - bottom))
                        .normalize()
                        .to_array();
                }
            }
        }
        Some(Pan {
            half_span: width * span * 0.5,
            bottom,
        })
    } else {
        a.box_part(
            Surface::Plastic,
            "chair",
            Vec3::new(0., p.seat_height_m - padding - 0.012, 0.),
            Vec3::new(width * 0.93, 0.022, depth * 0.93),
            0.009,
        );
        None
    };
    // Cut the faces at distinct positions along the same bolt. Keep the
    // grain direction coherent on the front bolster and the main pad.
    let across = cuts.as_mut().is_some_and(|r| r.random_bool(0.32));
    let mut panel = |g: &mut Geometry, size, profile, pose| {
        if let Some(r) = &mut cuts {
            let origin = Vec2::new(r.random_range(0.0..2.4), r.random_range(0.0..2.4));
            g.cut_cushion(size, profile, pose, origin, across);
        } else {
            g.cushion(size, profile, pose);
        }
    };
    let profile = CushionProfile {
        roundness: p.seat_roundness,
        crown: p.seat_crown,
        dish: p.seat_dish_m,
    };
    let center = Vec3::new(0., p.seat_height_m - padding * 0.5, -PAD_FORWARD);
    let g = a.part(p.seat_surface, "chair");
    if p.seat_style == 2 {
        // Replaceable front bolster, with a real seam and a common support pan.
        let front = depth * p.front_bolster_fraction;
        panel(
            g,
            Vec3::new(width, padding, depth - front - 0.003),
            profile,
            Transform::from_translation(center + Vec3::Z * (front + 0.003) * 0.5),
        );
        panel(
            g,
            Vec3::new(width, padding * 0.92, front - 0.003),
            CushionProfile {
                roundness: 3.0,
                dish: 0.,
                ..profile
            },
            Transform::from_translation(
                center - Vec3::Z * (depth - front + 0.003) * 0.5 - Vec3::Y * padding * 0.04,
            ),
        );
    } else {
        let first = g.positions.len();
        panel(
            g,
            Vec3::new(width, padding, depth),
            profile,
            Transform::from_translation(center),
        );
        if p.seat_style == 1 {
            // Continuous waterfall lip. Inverse-transpose normals follow the
            // same smooth deformation; no displaced surface or duplicate plane.
            for i in first..g.positions.len() {
                let v = Vec3::from_array(g.positions[i]);
                let t = ((center.z - v.z) / depth * 2.).max(0.);
                let slope = if t > 0. {
                    6. * p.waterfall_drop_m * t * t / depth
                } else {
                    0.
                };
                let normal = Vec3::from_array(g.normals[i]);
                g.positions[i][1] -= p.waterfall_drop_m * t * t * t;
                g.normals[i] = Vec3::new(normal.x, normal.y, normal.z - slope * normal.y)
                    .normalize()
                    .to_array();
            }
        }
    }
    pan
}

#[cfg(test)]
mod tests;
