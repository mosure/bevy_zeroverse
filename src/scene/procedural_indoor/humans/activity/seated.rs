//! Seated gestures relative to the fitted pose. All rotations go through
//! identity at the cycle seam. Admission can shorten either arm independently.
use super::*;
use rand::seq::IndexedRandom;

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
