//! Seated supports in sofa-local metres. A sofa opens toward -Z, unlike a
//! banquette. The number of back pads need not match the seat divisions.
use super::*;
use crate::scene::procedural_indoor::geometry::CushionSurface;

/// Which table forms a group with this sofa? Use the same installed
/// footprint for surface completion and for seated attention.
pub(crate) fn has_table(sofa: &IndoorObject, table: &IndoorObject) -> bool {
    if sofa.kind != ObjectKind::Sofa
        || table.neighbor
        || table.kind != ObjectKind::CoffeeTable
        || (table.position.y - sofa.position.y).abs() > 0.01
    {
        return false;
    }
    let local = Quat::from_rotation_y(sofa.yaw).inverse() * (table.position - sofa.position);
    local.x.abs() < (sofa.size.x + table.size.x) * 0.5
        && local.z < -sofa.size.z * 0.5
        && local.z > -sofa.size.z * 0.5 - table.size.z - 1.0
}

/// One pelvis position on a usable cushion. Continuous upholstery can have
/// several positions. A low split bolster never supports the pelvis.
pub(crate) struct Place {
    pub center: Vec3,
    pub width: f32,
    pub lip_z: f32,
}

pub(crate) struct Sofa {
    pub places: Vec<Place>,
    pub obstacles: Vec<(Vec3, Vec3)>,
}

impl Sofa {
    pub(crate) fn new(o: &IndoorObject, version: u32) -> Self {
        debug_assert_eq!(o.kind, ObjectKind::Sofa);
        let p = parameters_at(o, version);
        let widths = module_widths_for(o, &p);
        let mut obstacles = Vec::with_capacity(8);
        let mut places = Vec::with_capacity(p.modules);
        let half = o.size * 0.5;
        // A high corner return or an extended chaise is not an upright seat
        // with floor support. Keep its whole case out of adjacent leg paths.
        upholstery::seats(o, &p, &widths, |center, size| {
            let lip_z = center.z - size.z * 0.5;
            if p.chaise && lip_z < -half.z + 0.05 {
                let span = size * 0.5;
                obstacles.push(((center - span).with_y(0.), (center + span).with_y(o.size.y)));
                return;
            }
            let count = if p.seat_style == 1 { p.modules } else { 1 };
            let width = size.x / count as f32;
            if width < 0.43 {
                return;
            }
            let (pad, size, profile) = upholstery::main_pad(&p, center, size);
            let surface = CushionSurface::new(size, profile);
            for i in 0..count {
                let x = center.x + (i as f32 - (count - 1) as f32 * 0.5) * width;
                // Stay past the seam of a split lip. The pad can slope
                // sharply up behind this seam. Fit the underside to the
                // bearing patch under the pelvis, including its rear edge.
                let z =
                    (lip_z + (size.z * 0.245).clamp(0.155, 0.18)).max(pad.z - size.z * 0.5 + 0.043);
                if z > lip_z + 0.236 {
                    continue;
                }
                let at = Vec2::new(x, z) - pad.xz();
                if let Some(y) = surface.height(at) {
                    let rear = surface.height(at + Vec2::Y * 0.055).unwrap_or(y);
                    places.push(Place {
                        center: Vec3::new(x, pad.y + y.max(rear), z),
                        width,
                        lip_z,
                    });
                }
            }
        });
        if !places.is_empty() {
            // Reserve the case and the foremost point of every tilted back
            // pad. All modules share the back rail but can have different lips.
            let mut face = half.z - 0.115;
            tailoring::back_bays(o, &p, &widths, |x, width| {
                let top = upholstery::back_top(o, &p, x, p.seat_height - p.cushion);
                upholstery::back_pads(o, &p, x, width, top, |s, _, tf| {
                    let axis = tf.rotation.inverse() * Vec3::Z;
                    face = face.min(tf.translation.z - 0.5 * axis.abs().dot(s));
                });
            });
            obstacles.push((Vec3::new(-half.x, 0., face), half.with_y(o.size.y)));
            for (i, allowance) in p.end_allowances().into_iter().enumerate() {
                if allowance <= 0.025 || p.arm_style == 5 {
                    continue;
                }
                let x = if i == 0 { -half.x } else { half.x - allowance };
                let top = if p.return_on(i == 0) {
                    // A sectional can terminate in a tall corner back.
                    o.size.y
                } else {
                    p.arm_stock(o).0
                };
                obstacles.push((
                    Vec3::new(x, 0., -half.z),
                    Vec3::new(x + allowance, top, half.z),
                ));
            }
            pillows::bounds(o, &p, &widths, |lo, hi| obstacles.push((lo, hi)));
            // Only present a place to the attendance sampler when there is a
            // hip-width of clear padding. Check each actual body separately.
            places.retain(|seat| {
                !obstacles.iter().any(|&(lo, hi)| {
                    let hip = seat.center + Vec3::Y * 0.12;
                    (hip - hip.clamp(lo, hi)).length_squared() < 0.16_f32.powi(2)
                })
            });
        }
        Self { places, obstacles }
    }
}
