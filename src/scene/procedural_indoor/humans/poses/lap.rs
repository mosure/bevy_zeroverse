//! Repair free seated arms whose palm or fingers would enter a clothed thigh.
//! Resolve during placement so admission, fitted meshes and temporal poses
//! all start from the same wrists. Installed worktop contacts are fitted later.
use super::*;

/// Distance above the femur, from hip (0) to knee (1), before fitting
/// the palm against the particular trouser mesh.
pub(in super::super) fn height(t: f32, girth: f32, scale: f32) -> f32 {
    (0.122 - 0.022 * t) * girth + 0.044 * scale
}

pub(super) fn fit(joints: &mut [Vec3], scale: f32, build: f32, across: Option<Vec3>) {
    let girth = scale * build.sqrt();
    let legs = [(joints[13], joints[14]), (joints[17], joints[18])];
    for (i, side) in [-1., 1.].into_iter().enumerate() {
        let k = 5 + i * 4;
        let (shoulder, elbow, wrist, palm) =
            (joints[k], joints[k + 1], joints[k + 2], joints[k + 3]);
        let hand = palm - wrist;
        let samples = [wrist.lerp(elbow, 0.34), wrist, palm, palm + 0.84 * hand];
        let overlaps = legs.iter().any(|&(hip, knee)| {
            let axis = knee.xz() - hip.xz();
            let length2 = axis.length_squared().max(1e-6);
            samples.iter().any(|p| {
                let t = ((p.xz() - hip.xz()).dot(axis) / length2).clamp(0., 1.);
                let at = hip.lerp(knee, t);
                let half_width = (0.160 - 0.042 * t) * girth;
                p.y < at.y + (0.132 - 0.024 * t) * girth + 0.052 * scale
                    && p.xz().distance_squared(at.xz()) < (half_width + 0.066 * scale).powi(2)
            })
        });
        if !overlaps {
            continue;
        }
        let (hip, knee) = legs[i];
        let axis = knee.xz() - hip.xz();
        let reach = (wrist.xz() - hip.xz()).dot(axis) / axis.length_squared().max(1e-6);
        let t = 0.59 + 0.24 * ((reach - 0.36) * 2.4).tanh();
        let on_leg = hip.lerp(knee, t);
        let goal = on_leg
            + Vec3::new(
                0.055 * scale * ((wrist.x - on_leg.x) / (0.13 * scale)).tanh(),
                height(t, girth, scale),
                0.,
            );
        // On a turned torso the wrist can be near the shirt centreline
        // even though it's above the correct thigh. Turn the bent elbow
        // out as it crosses the stomach. Keep the supported goal in place.
        let tuck = across.map_or(0., |right| {
            let gap = (goal - joints[0]).dot(right) * side;
            (1. - gap / (0.105 * girth)).clamp(0., 1.)
        });
        let (new_elbow, new_wrist) = super::two_bone(
            shoulder,
            goal,
            Vec3::new((0.29 + 0.61 * tuck) * side, -1., 0.18),
            elbow.distance(shoulder),
            wrist.distance(elbow),
        );
        let lateral = (axis.x * 0.65 - 0.05 * side * scale).clamp(-0.15 * scale, 0.15 * scale);
        let along =
            Vec3::new(lateral, -0.012 * scale, axis.y.min(-0.16 * scale)).normalize_or(Vec3::NEG_Z);
        joints[k + 1] = new_elbow;
        joints[k + 2] = new_wrist;
        joints[k + 3] = new_wrist + along * hand.length();
    }
}

pub(in super::super) fn palm_down(h: &IndoorHuman, joints: &[Vec3], arm: usize) -> bool {
    if !h.pose.seated()
        || !h.pose_program.as_ref().is_some_and(|p| {
            p.free_hands.is_some() && p.exercise.is_none()
                // A low writing pad can put the wrist near the thigh. Its
                // fitted height and palm turn already account for the pad.
                && p.tablet_arm.is_none_or(|support| support.index() != arm)
        })
    {
        return false;
    }
    let wrist = joints[7 + 4 * arm];
    let hand = joints[8 + 4 * arm] - wrist;
    let d = (wrist - joints[13 + 4 * arm]) / (h.stature / 1.75);
    hand.z < -0.5 * hand.length()
        && hand.y.abs() < 0.15 * hand.length()
        && (0.065..0.28).contains(&d.y)
        && (-0.47..-0.095).contains(&d.z)
        && d.x.abs() < 0.195
}
