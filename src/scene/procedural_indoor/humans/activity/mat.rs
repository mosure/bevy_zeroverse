//! Mat movements use the fitted stance and both original shoe contacts.
use super::{pose::Frame, *};

/// Ease into the effort, hold, then ease out. The first and last keys meet at rest.
fn effort(phase: f32) -> f32 {
    let enter = (phase / 0.42).clamp(0., 1.);
    let leave = ((1. - phase) / 0.40).clamp(0., 1.);
    let t = enter.min(leave);
    t * t * (3. - 2. * t)
}

impl MatFlow {
    pub(super) fn apply(
        self,
        frame: &mut Frame,
        rest: &[Vec3; 21],
        activity: &SupportedActivity,
        phase: f32,
        sin: f32,
        cos: f32,
    ) {
        use MatFlow::*;
        let amp = activity.amplitude;
        let lead = activity.lead;
        let (rotation, shift) = match self {
            OverheadReach => (Quat::from_rotation_x(0.085 * (1. - cos) * amp), Vec3::ZERO),
            SideBend => (Quat::from_rotation_z(0.25 * lead * sin * amp), Vec3::ZERO),
            TrunkTurn => (Quat::from_rotation_y(0.36 * lead * sin * amp), Vec3::ZERO),
            ChairPose | HipHinge => {
                let leg = standing_leg_height(rest);
                let load = amp * effort(phase / TAU);
                let (pitch, drop) = if self == ChairPose {
                    (0.40, 0.24)
                } else {
                    (0.81, 0.095)
                };
                (
                    Quat::from_rotation_x(-pitch * load),
                    leg * load * Vec3::new(0., -drop, 0.14),
                )
            }
            LateralWeightShift => {
                // Shift toward each foot in turn. The pelvis stays inside the
                // lateral support even when the fitted feet are close together.
                let half_cycle = phase / PI;
                let load = amp * effort(half_cycle.fract());
                let side = if half_cycle < 1. { lead } else { -lead };
                let foot = rest[if side < 0. { 15 } else { 19 }];
                let shift = Vec3::new(
                    0.45 * (foot.x - rest[0].x),
                    -0.11 * standing_leg_height(rest),
                    0.,
                );
                (Quat::from_rotation_z(0.16 * side * load), shift * load)
            }
        };
        if shift != Vec3::ZERO {
            for k in [13, 17] {
                let hip = rest[k] + shift;
                let ankle = rest[k + 2];
                let old_axis = (ankle - rest[k]).normalize();
                let new_axis = (ankle - hip).normalize();
                let bend = (rest[k + 1] - rest[k])
                    .reject_from_normalized(old_axis)
                    .normalize_or(Vec3::NEG_Z);
                let pole = Quat::from_rotation_arc(old_axis, new_axis) * bend;
                let (knee, _) = poses::two_bone(
                    hip,
                    ankle,
                    pole,
                    rest[k].distance(rest[k + 1]),
                    rest[k + 1].distance(ankle),
                );
                frame.joints[k] = hip;
                frame.joints[k + 1] = knee;
                pose::align_segments(frame, rest, k);
            }
        }
        let torso = pose::around(rotation, rest[0], rest[0] + shift);
        for n in 0..13 {
            frame.bones[n] = torso * frame.bones[n];
            frame.joints[n] = torso.transform_point3(frame.joints[n]);
        }
        frame.head = rotation * frame.head;
    }
}

fn standing_leg_height(rest: &[Vec3; 21]) -> f32 {
    0.5 * (rest[13].y - rest[15].y + rest[17].y - rest[19].y)
}
