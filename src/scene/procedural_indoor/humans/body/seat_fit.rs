//! Resolve the seat contact against this person's skinned posterior. The
//! anatomical pelvis-to-seat distance varies with stature and body shape.
use super::*;

pub(super) fn fit(
    h: &IndoorHuman,
    seat_height_m: f32,
    joints: &mut [Vec3],
    probes: impl Iterator<Item = (bool, Vec3)>,
) -> bool {
    let pelvis = joints[0];
    let scale = h.stature / 1.75;
    let mut floor = f32::INFINITY;
    let mut underside = f32::INFINITY;
    for (foot, p) in probes {
        if foot {
            floor = floor.min(p.y);
        } else {
            let d = (p - pelvis) / scale;
            if d.x.abs() < 0.145 && (-0.15..0.12).contains(&d.z) && (-0.235..0.).contains(&d.y) {
                underside = underside.min(p.y);
            }
        }
    }
    let underside = underside - floor;
    if !underside.is_finite() {
        return false;
    }
    let ease = h
        .appearance
        .as_ref()
        .map_or(0.008, |a| a.garment.trouser_ease);
    let travel = super::super::poses::SEAT_FIT_TRAVEL_M;
    // The loose clearance of trousers around a standing thigh is not the
    // thickness bearing weight on an occupied pan. Upholstered and formed
    // chairs can also dish below the nominal height at the centre.
    let target = if h
        .pose_program
        .as_ref()
        .is_some_and(|p| p.chair_seat_height_m.is_some())
    {
        seat_height_m - 0.003 + ease * 0.70
    } else {
        seat_height_m + ease + 0.002
    };
    let offset = (target - underside).clamp(-travel, travel);
    if offset.abs() < 0.001 {
        return false;
    }
    for joint in &mut joints[..13] {
        joint.y += offset;
    }
    for (hip, side) in [(13, -1.), (17, 1.)] {
        let root = joints[hip];
        let knee = joints[hip + 1];
        let ankle = joints[hip + 2];
        joints[hip].y += offset;
        (joints[hip + 1], _) = super::super::poses::two_bone(
            joints[hip],
            ankle,
            Vec3::new(side * 0.12, 0., -1.),
            knee.distance(root),
            knee.distance(ankle),
        );
    }
    true
}

/// Settle the dressed contact patch after cloth ease and folds are known.
/// Only soft tissue and clothing immediately below the hips deform. Both
/// ankles, the skeleton and the rest of the garment retain their positions.
pub(super) fn settle_clothing(
    pan: f32,
    pelvis: Vec3,
    rest_pelvis: Vec3,
    scale: f32,
    rest: &[Vec3],
    dressed: &mut [Vec3],
) {
    let weight = |rest: Vec3, p: Vec3| {
        let body = (rest - rest_pelvis) * scale;
        if body.x.abs() > 0.24 || body.y.abs() > 0.25 {
            return 0.;
        }
        let q = p - pelvis;
        // Keep full contact in the middle of the pan. Blend out over the
        // outer hip, forward thigh and upper part of the garment.
        let across = ((0.195 - q.x.abs()) / 0.045).clamp(0., 1.);
        let fore_aft = ((0.19 - (q.z + 0.015).abs()) / 0.045).clamp(0., 1.);
        let above = ((pan + 0.10 - p.y) / 0.05).clamp(0., 1.);
        let w = across.min(fore_aft).min(above);
        w * w * (3. - 2. * w)
    };
    let bottom = rest
        .iter()
        .zip(dressed.iter())
        .filter(|(r, p)| weight(**r, **p) >= 0.999)
        .map(|(_, p)| p.y)
        .fold(f32::INFINITY, f32::min);
    if !bottom.is_finite() {
        return;
    }
    // The pan's central dish lies a few millimetres below its nominal
    // elevation. Bound the residual deformation independently of leg IK.
    let correction = (pan - 0.004 - bottom).clamp(-0.018, 0.018);
    if correction.abs() > 0.0005 {
        for (&r, p) in rest.iter().zip(dressed) {
            p.y += correction * weight(r, *p);
        }
    }
}
