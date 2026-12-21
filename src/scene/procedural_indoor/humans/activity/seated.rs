//! Seated gestures relative to the fitted pose. All rotations go through
//! identity at the cycle seam. Admission can shorten either arm independently.
use super::*;
use rand::seq::IndexedRandom;
mod attention;
mod forearm;
mod sweep;
pub use attention::TableAttention;
pub(crate) use sweep::ArmSweep;

/// A gesture can extend a lowered arm into the thigh. Raise the whole arm at
/// the shoulder, retaining the gesture's elbow bend and wrist articulation.
/// This runs while forming clip keys and uses the fitted resting hand as datum.
pub(super) fn lift_from_lap(f: &mut pose::Frame, rest: &[Vec3], k: usize, scale: f32) {
    let wrist = k + 2;
    let m = f.bones[wrist];
    let vertical_change = Vec3::new(m.x_axis.y, m.y_axis.y, m.z_axis.y) - Vec3::Y;
    let forward = (rest[k + 3] - rest[wrist]).normalize_or(Vec3::NEG_Z);
    let displacement = f.joints[wrist] - rest[wrist];
    // Bound the downward change at the palm and the far fingers. Moving
    // laterally across a rounded thigh also requires a little clearance.
    let drop = -displacement.y - (vertical_change.dot(forward) * 0.165 * scale).min(0.)
        + 0.058 * scale * vertical_change.length()
        + 0.32 * displacement.xz().length();
    raise_arm(f, k, drop);
}

// The lifted palm can still be clear while fingers curl through the
// trousers. Check the actual finger pads after composing the gestures,
// elbow motion and seated turn. The skin fit already measured their rest
// height. Use that datum so a resting hand keeps its individual shape.
pub(super) fn clear_fingers(clip: &mut pose::Clip, h: &IndoorHuman, body: &HumanAssembly) {
    let Some(hands) = body.hand_rig.as_deref() else {
        return;
    };
    let scale = h.stature / 1.75;
    for (side, hand) in hands.iter().enumerate() {
        if h.worktop_contact.as_ref().is_some_and(|c| c.palms[side])
            || !poses::lap::palm_down(h, &body.local_joints, side)
        {
            continue;
        }
        let k = 5 + 4 * side;
        let rest = hand.resting_tips();
        for f in &mut clip.0 {
            if f.bones[k + 2] == Mat4::IDENTITY && f.fingers[side].is_none() {
                continue;
            }
            let mut drop = 0_f32;
            for (old, tip) in rest.into_iter().zip(hand.fingertips(f, side)) {
                drop = drop.max(old.y - tip.y + 0.3 * old.xz().distance(tip.xz()));
            }
            if drop <= 0.0001 {
                continue;
            }
            // Keep stationary elbows planted on their support. A wrist-only
            // gesture can roll up off the lap without lifting the forearm.
            if f.bones[k + 1] == Mat4::IDENTITY {
                let wrist = f.joints[k + 2];
                let hand = f.joints[k + 3] - wrist;
                let axis = hand.cross(Vec3::Y).normalize_or(Vec3::X);
                let angle = (drop / (0.16 * scale)).clamp(0., 0.28);
                let lift = pose::around(Quat::from_axis_angle(axis, angle), wrist, wrist);
                lift_chain(f, k, k + 2, lift);
            } else {
                raise_arm(f, k, (0.76 * drop).min(0.11 * scale));
            }
        }
    }
}

fn raise_arm(f: &mut pose::Frame, k: usize, drop: f32) {
    if drop <= 0.0001 {
        return;
    }
    let wrist = k + 2;
    let shoulder = f.joints[k];
    let d = f.joints[wrist] - shoulder;
    let reach = d.length().max(0.001);
    let elevation = (d.y / reach).clamp(-1., 1.).asin();
    let goal = ((d.y + drop) / reach).clamp(-1., 1.).asin();
    let axis = d.cross(Vec3::Y).normalize_or(Vec3::X);
    let q = Quat::from_axis_angle(axis, (goal - elevation).clamp(0., 0.45));
    let lift = pose::around(q, shoulder, shoulder);
    lift_chain(f, k, k, lift);
}

fn lift_chain(f: &mut pose::Frame, k: usize, pivot: usize, lift: Mat4) {
    for b in &mut f.bones[pivot..=k + 2] {
        *b = lift * *b;
    }
    for p in &mut f.joints[pivot + 1..=k + 3] {
        *p = lift.transform_point3(*p);
    }
    if let Some(digits) = &mut f.fingers[(k - 5) / 4] {
        for bone in digits.iter_mut() {
            *bone = lift * *bone;
        }
    }
}

pub(super) struct ElbowHinge {
    axis: Vec3,
    extend: f32,
    flex: f32,
}
impl ElbowHinge {
    pub(super) fn fitted(shoulder: Vec3, elbow: Vec3, wrist: Vec3) -> Self {
        let upper = (elbow - shoulder).normalize_or(Vec3::NEG_Y);
        let lower = (wrist - elbow).normalize_or(Vec3::NEG_Z);
        let angle = upper.dot(lower).clamp(-1., 1.).acos();
        Self {
            axis: upper
                .cross(lower)
                .normalize_or(upper.any_orthonormal_vector()),
            extend: (angle - 8_f32.to_radians()).max(0.),
            flex: (145_f32.to_radians() - angle).max(0.),
        }
    }
    pub(super) fn rotation(&self, delta: f32) -> Quat {
        Quat::from_axis_angle(self.axis, delta.clamp(-self.extend, self.flex))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeatedGesture {
    Nod,
    DeskGlance,
    Explain,
    Indicate,
}

impl SeatedGesture {
    pub(super) fn sample(pose: HumanPoseKind, rng: &mut impl Rng) -> Self {
        use SeatedGesture::*;
        let choices = match pose {
            HumanPoseKind::SeatedWorking => {
                [(Nod, 20), (DeskGlance, 56), (Explain, 14), (Indicate, 10)]
            }
            HumanPoseKind::SeatedTalking => {
                [(Nod, 14), (DeskGlance, 8), (Explain, 49), (Indicate, 29)]
            }
            _ => [(Nod, 47), (DeskGlance, 18), (Explain, 22), (Indicate, 13)],
        };
        choices
            .choose_weighted(rng, |(_, weight)| *weight)
            .unwrap()
            .0
    }

    pub(super) fn gaze(self, s: f32, c: f32, lead: f32, amp: f32) -> Quat {
        let beat = 0.5 * (1. - c);
        let (yaw, pitch, roll) = match self {
            Self::Nod => (0.11 * s, -0.23 * s * s * (0.60 + 0.40 * c), 0.025 * s),
            Self::DeskGlance => (0.18 * s, -0.32 * beat, 0.045 * s * beat),
            Self::Explain => (0.33 * s, 0.095 * s * c, -0.070 * s),
            Self::Indicate => (0.46 * beat, 0.09 * s * beat, -0.055 * beat),
        };
        Quat::from_euler(
            EulerRot::YXZ,
            lead * amp * yaw,
            amp * pitch,
            lead * amp * roll,
        )
    }

    pub(super) fn arm(self, s: f32, c: f32, side: f32, lead: f32, amp: f32) -> (Quat, f32) {
        let dominant = side == lead;
        let beat = 0.5 * (1. - c);
        let strength = amp * if dominant { 1. } else { 0.46 };
        let (outward, forward, bend) = match self {
            Self::Nod => (0.045 * beat, 0., 0.15 * s * s),
            Self::DeskGlance => (0.065 * s * beat, -0.12 * beat, 0.20 * beat),
            Self::Explain => {
                // The second hand answers the first half a beat later.
                let accent = beat * (1. + if dominant { 0.48 * s } else { -0.48 * s });
                (0.18 * accent, 0.08 * s * beat, 0.48 * accent)
            }
            Self::Indicate => (0.27 * beat, 0.22 * beat, -0.26 * beat),
        };
        (
            Quat::from_rotation_z(side * outward * strength)
                * Quat::from_rotation_x(forward * strength),
            bend * strength,
        )
    }

    /// Rotate about the actual wrist and the axis that raises this fitted hand.
    pub(super) fn wrist(self, s: f32, c: f32, side: f32, lead: f32, amp: f32, lift: Vec3) -> Quat {
        let beat = 0.5 * (1. - c);
        let (turn, flex) = match self {
            Self::Nod => (0.09 * s, 0.14 * beat),
            Self::DeskGlance => (0.17 * s, 0.22 * s * s),
            Self::Explain => (0.33 * s * beat, 0.39 * beat),
            Self::Indicate => (0.28 * beat, 0.22 * beat),
        };
        let strength = amp * if side == lead { 1. } else { 0.64 };
        Quat::from_rotation_y(side * turn * strength) * Quat::from_axis_angle(lift, flex * strength)
    }
}
