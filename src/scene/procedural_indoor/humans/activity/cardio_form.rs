//! Upper-body movement is driven by the feet of the fitted participant. Bike
//! grips are fixed in the station frame; the treadmill leaves both arms free.
use super::{pose::Frame, seated::ElbowHinge, *};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CardioAttention {
    Ahead,
    LookDown,
    LookAside,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CardioForm {
    pub effort: f32,
    pub attention: CardioAttention,
}

impl CardioForm {
    pub(super) fn sample(
        action: SupportedAction,
        energetic: f32,
        rng: &mut impl Rng,
    ) -> (Self, f32) {
        let effort = if rng.random_bool(energetic.into()) {
            rng.random_range(0.45..0.95)
        } else {
            rng.random_range(0.12..0.62)
        };
        let cadence = match action {
            SupportedAction::Pedal { .. } => 0.68 + 0.72 * effort + rng.random_range(-0.055..0.055),
            SupportedAction::BeltWalk => 0.66 + 0.41 * effort + rng.random_range(-0.035..0.035),
            _ => unreachable!("cardio cadence requires a fitted station"),
        };
        let attention = match rng.random_range(0..100) {
            0..54 => CardioAttention::Ahead,
            54..84 => CardioAttention::LookDown,
            _ => CardioAttention::LookAside,
        };
        (Self { effort, attention }, cadence)
    }
}

struct Arm {
    upper: f32,
    lower: f32,
    axis: Vec3,
    pole: Vec3,
    reach_squared: std::ops::RangeInclusive<f32>,
    hinge: ElbowHinge,
}
impl Arm {
    fn new(shoulder: Vec3, elbow: Vec3, wrist: Vec3) -> Self {
        let axis = (wrist - shoulder).normalize_or(Vec3::NEG_Y);
        let upper = shoulder.distance(elbow);
        let lower = elbow.distance(wrist);
        let fitted = shoulder.distance_squared(wrist);
        let reach_at = |degrees: f32| {
            upper * upper + lower * lower + 2. * upper * lower * degrees.to_radians().cos()
        };
        Self {
            upper,
            lower,
            axis,
            pole: (elbow - shoulder)
                .reject_from_normalized(axis)
                .normalize_or(axis.any_orthonormal_vector()),
            reach_squared: reach_at(145.).min(fitted)..=reach_at(8.).max(fitted),
            hinge: ElbowHinge::fitted(shoulder, elbow, wrist),
        }
    }
}

pub(super) struct FittedForm {
    effort: f32,
    eye_line: Quat,
    arms: [Arm; 2],
}
impl FittedForm {
    pub(super) fn new(form: CardioForm, lead: f32, j: &[Vec3; 21]) -> Self {
        let eye_line = match form.attention {
            CardioAttention::Ahead => Quat::IDENTITY,
            CardioAttention::LookDown => Quat::from_rotation_x(-0.105 - 0.09 * (1. - form.effort)),
            CardioAttention::LookAside => Quat::from_euler(
                EulerRot::YXZ,
                lead * (0.135 + 0.10 * (1. - form.effort)),
                -0.025,
                0.,
            ),
        };
        Self {
            effort: form.effort,
            eye_line,
            arms: [5, 9].map(|k| Arm::new(j[k], j[k + 1], j[k + 2])),
        }
    }

    fn reachable_lean(&self, desired: Quat, rest: &[Vec3; 21]) -> Quat {
        let grips_in_reach = |q: Quat| {
            self.arms.iter().zip([5, 9]).all(|(arm, k)| {
                let shoulder = rest[0] + q * (rest[k] - rest[0]);
                arm.reach_squared
                    .contains(&shoulder.distance_squared(rest[k + 2]))
            })
        };
        if grips_in_reach(desired) {
            return desired;
        }
        let (mut low, mut high) = (0., 1.);
        for _ in 0..8 {
            let mid = (low + high) * 0.5;
            if grips_in_reach(Quat::IDENTITY.slerp(desired, mid)) {
                low = mid;
            } else {
                high = mid;
            }
        }
        Quat::IDENTITY.slerp(desired, low)
    }

    /// Hold a sightline across revolutions, including the bind key. The neck
    /// travels with the torso while the head counters most of its rotation.
    pub(super) fn orient_head(&self, frame: &mut Frame, neck: Vec3, torso: Quat) {
        let gaze = Quat::IDENTITY.slerp(torso, 0.36) * self.eye_line;
        frame.bones[4] = pose::around(gaze, neck, frame.bones[0].transform_point3(neck));
        frame.joints[4] = frame.bones[4].transform_point3(frame.joints[4]);
        frame.head = gaze * frame.head;
    }

    pub(super) fn apply(
        &self,
        f: &mut Frame,
        rest: &[Vec3; 21],
        a: &SupportedActivity,
        neck: Vec3,
    ) {
        let cycling = matches!(a.action, SupportedAction::Pedal { .. });
        let strength = a.amplitude * (0.40 + 0.60 * self.effort);
        let step = f.joints[15] - rest[15];
        let stride = (rest[19].z - rest[15].z).abs().max(0.10);
        // A short rocking stroke naturally produces less lean than a full revolution.
        let (transfer, drive) = if cycling {
            (
                (step.y / 0.25).clamp(-1., 1.),
                (step.z / 0.25).clamp(-1., 1.),
            )
        } else {
            (
                (step.z / stride).clamp(-1., 1.),
                (step.y / 0.065).clamp(0., 1.),
            )
        };
        let desired = Quat::from_euler(
            EulerRot::YXZ,
            -0.105 * transfer * strength,
            -0.077 * (drive * drive) * strength,
            0.060 * transfer * strength,
        );
        let q = if cycling {
            self.reachable_lean(desired, rest)
        } else {
            desired
        };
        let torso = pose::around(q, rest[0], rest[0]);
        f.bones[0] = torso;
        for (i, &point) in rest.iter().enumerate().take(4).skip(1) {
            f.joints[i] = torso.transform_point3(point);
            f.bones[i] = torso;
        }
        self.orient_head(f, neck, q);

        for (i, arm) in self.arms.iter().enumerate() {
            let k = 5 + i * 4;
            f.joints[k] = torso.transform_point3(rest[k]);
            if cycling {
                let wrist = rest[k + 2];
                let axis = (wrist - f.joints[k]).normalize_or(arm.axis);
                let pole = Quat::from_rotation_arc(arm.axis, axis) * arm.pole;
                (f.joints[k + 1], _) =
                    poses::two_bone(f.joints[k], wrist, pole, arm.upper, arm.lower);
                f.joints[k + 2] = wrist;
                f.joints[k + 3] = rest[k + 3];
                pose::align_segments(f, rest, k);
                f.bones[k + 2] = Mat4::IDENTITY;
            } else {
                let foot = 15 + i * 4;
                let heel_travel = f.joints[foot].z - rest[foot].z;
                let swing = (heel_travel / (arm.upper + arm.lower) * (0.53 + 0.60 * strength))
                    .clamp(-0.72, 0.72);
                let upper = q * Quat::from_rotation_x(swing);
                let forearm = upper * arm.hinge.rotation(0.42 * swing);
                f.bones[k] = pose::around(upper, rest[k], f.joints[k]);
                f.joints[k + 1] = f.bones[k].transform_point3(rest[k + 1]);
                f.bones[k + 1] = pose::around(forearm, rest[k + 1], f.joints[k + 1]);
                f.bones[k + 2] = f.bones[k + 1];
                for n in [k + 2, k + 3] {
                    f.joints[n] = f.bones[k + 2].transform_point3(rest[n]);
                }
            }
        }
    }
}
