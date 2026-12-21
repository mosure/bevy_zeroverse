//! Extra skin transforms for the fingers of an actively gesturing hand. The
//! public 21 body landmarks keep their anatomical meaning. A digit with no
//! active stroke inherits its fitted wrist exactly.
use super::{fast::StrokeKind, pose::around};
use bevy::prelude::*;

pub(crate) const BODY_BONES: usize = 21;
pub(crate) const HAND_BONES: usize = 10;
pub(crate) const SKIN_BONES: usize = super::facial::START + super::facial::COUNT;
pub(crate) type HandMatrices = [Mat4; HAND_BONES];

pub(super) fn source_bone(label: &str) -> Option<u8> {
    let (finger, side) = label.strip_prefix("finger")?.split_once('.')?;
    let (digit, joint) = finger.split_once('-')?;
    let digit = digit.parse::<usize>().ok()?.checked_sub(1)?;
    let joint = joint.parse::<usize>().ok()?.checked_sub(1)?;
    if digit >= 5 || joint >= 3 || !matches!(side, "L" | "R") {
        return None;
    }
    Some((BODY_BONES + usize::from(side == "R") * HAND_BONES + 2 * digit + joint.min(1)) as u8)
}

pub(crate) fn body_bone(index: usize) -> usize {
    if index >= super::facial::START {
        4
    } else if index < BODY_BONES {
        index
    } else {
        7 + 4 * ((index - BODY_BONES) / HAND_BONES)
    }
}

#[derive(Clone)]
pub(crate) struct FittedHand {
    fingers: [Finger; 5],
    pub(super) dorsal: Vec3,
}
#[derive(Clone)]
struct Finger {
    knuckle: Vec3,
    middle: Vec3,
    tip: Vec3,
    open: [Quat; 2],
    curled: [Quat; 2],
    count_open: [Quat; 2],
}

impl Finger {
    fn flexed(&self, curl: f32) -> [Quat; 2] {
        std::array::from_fn(|k| self.open[k].lerp(self.curled[k], curl))
    }

    fn counting_shape(&self, digit: usize, width: f32, phase: f32) -> [Quat; 2] {
        let extension = match digit {
            1 => return self.count_open,
            2 => ((phase - 0.36) / 0.14).clamp(0., 1.),
            3 if width >= 0.44 => ((phase - 0.56) / 0.14).clamp(0., 1.),
            _ => 0.,
        };
        let closed = self
            .curled
            .map(|q| Quat::IDENTITY.lerp(q, if digit == 0 { 0.66 } else { 0.95 }));
        if extension == 0. {
            return closed;
        }
        if extension == 1. {
            return self.count_open;
        }
        // Unfold directly from the closed shape, even when the actor's
        // original resting hand is pinched or already partly open.
        let u = extension * extension * (3. - 2. * extension);
        std::array::from_fn(|k| closed[k].lerp(self.count_open[k], u))
    }
}

fn limited_arc(from: Vec3, to: Vec3, limit: f32) -> Quat {
    let q = Quat::from_rotation_arc(from, to.normalize_or(from));
    let angle = q.angle_between(Quat::IDENTITY);
    if angle > limit {
        Quat::IDENTITY.slerp(q, limit / angle)
    } else {
        q
    }
}

impl FittedHand {
    /// Posed finger pads before the optional seated elbow bend. A thumb
    /// can move several centimetres inside the wrist path during pronation.
    pub(super) fn fingertips(&self, frame: &super::pose::Frame, side: usize) -> [Vec3; 5] {
        std::array::from_fn(|i| {
            let m = frame.fingers[side]
                .as_ref()
                .map_or(frame.bones[7 + 4 * side], |f| f[2 * i + 1]);
            m.transform_point3(self.fingers[i].tip)
        })
    }

    pub(super) fn resting_tips(&self) -> [Vec3; 5] {
        self.fingers.each_ref().map(|finger| finger.tip)
    }

    #[cfg(test)]
    pub(crate) fn anchors(&self) -> [[Vec3; 2]; 5] {
        self.fingers.each_ref().map(|f| [f.knuckle, f.middle])
    }

    /// Fitted joint positions are in actor space, after the individual's static
    /// finger pose. Neutral directions and the palm axes follow the fitted wrist.
    pub(crate) fn new(
        points: [[Vec3; 3]; 5],
        neutral: [Vec3; 5],
        dorsal: Vec3,
        ulnar: Vec3,
    ) -> Self {
        let fingers = std::array::from_fn(|digit| {
            let [knuckle, middle, distal] = points[digit];
            let proximal = (middle - knuckle).normalize_or(neutral[digit]);
            let second = (distal - middle).normalize_or(proximal);
            let flat = neutral[digit]
                .reject_from_normalized(dorsal)
                .normalize_or(proximal);
            let fit = |aim: Vec3, bend: Vec3, limits: [f32; 2]| {
                let base = limited_arc(proximal, aim, limits[0]);
                let curl = limited_arc(base * second, bend, limits[1]);
                [base, base.inverse() * curl * base]
            };
            // In an open palm the fingers fan from their own metacarpals. The
            // thumb opposes the index on closure and has its own bending plane.
            let fan = [-0.12, -0.14, -0.025, 0.055, 0.15][digit];
            let open = flat + ulnar * fan;
            let (aim, bend) = if digit == 0 {
                (
                    0.72 * flat + 0.65 * ulnar - 0.40 * dorsal,
                    0.48 * flat + 0.85 * ulnar - 0.62 * dorsal,
                )
            } else {
                let angle = 0.94 + 0.055 * digit as f32;
                let (sin, cos) = angle.sin_cos();
                let (sin2, cos2) = (angle + 1.04).sin_cos();
                (cos * flat - sin * dorsal, cos2 * flat - sin2 * dorsal)
            };
            let count_direction = flat + ulnar * [-0.12, -0.32, 0.015, 0.23, 0.31][digit];
            Finger {
                knuckle,
                middle,
                // Distal skin follows the same transform as the last joint.
                // Include the pad past its pivot in the bend envelope.
                tip: distal + (distal - middle) * if digit == 0 { 0.66 } else { 0.8 },
                open: fit(open - 0.055 * dorsal, open - 0.095 * dorsal, [1.15, 0.95]),
                curled: fit(aim, bend, [1.45, 1.30]),
                count_open: fit(
                    count_direction,
                    count_direction - 0.05 * dorsal,
                    [1.52, 1.30],
                ),
            }
        });
        Self { fingers, dorsal }
    }

    pub(crate) fn pose(
        &self,
        wrist: Mat4,
        kind: StrokeKind,
        amount: f32,
        width: f32,
        phase: f32,
        wave_curls: Option<[f32; 4]>,
    ) -> Option<Box<HandMatrices>> {
        if amount <= 0.001 {
            return None;
        }
        // Even a modest indicating motion makes a legible pointing hand.
        // Full extension of the arm is independent of forming the hand shape.
        let amount = if matches!(
            kind,
            StrokeKind::Point | StrokeKind::TraceLoop | StrokeKind::Count
        ) {
            let u = (amount / 0.72).min(1.);
            u * u * (3. - 2. * u)
        } else {
            amount
        };
        let mut result = Box::new([Mat4::IDENTITY; HAND_BONES]);
        for (i, finger) in self.fingers.iter().enumerate() {
            let (target, t) = if kind == StrokeKind::Beckon {
                // Draw the fingers toward the palm as a group, with the
                // index leading the little finger. Keep the thumb open.
                let curl = if i == 0 {
                    0.12
                } else {
                    phase + (0.30 - 0.16 * i as f32) * phase * (1. - phase)
                };
                (finger.flexed(curl), amount)
            } else if let (Some(curls), 1..) = (wave_curls, i) {
                (finger.flexed(curls[i - 1]), amount * (0.82 + 0.18 * width))
            } else if kind == StrokeKind::Count {
                (finger.counting_shape(i, width, phase), amount)
            } else {
                let expression = match kind {
                    StrokeKind::Point | StrokeKind::TraceLoop => {
                        [-0.76, 1., -0.90, -0.94, -0.98][i]
                    }
                    StrokeKind::Reach => [0.40, 0.82, 0.62, -0.27, -0.35][i],
                    StrokeKind::Beat => 0.70 * (2. * width - 1.),
                    StrokeKind::Measure => 0.60 + 0.25 * width,
                    _ => 0.82 + 0.18 * width,
                };
                (
                    if expression < 0. {
                        finger.curled
                    } else {
                        finger.open
                    },
                    amount * expression.abs(),
                )
            };
            // The index leads a point; the outer fingers gather in sequence.
            // Flex the second joint a little later, with identical endpoints.
            let lead = [0.01, 0.24, 0.06, -0.05, -0.14][i];
            let progress = t * (1. - t);
            let base = Quat::IDENTITY.lerp(target[0], t + lead * progress);
            let distal = base * Quat::IDENTITY.lerp(target[1], t + (lead - 0.22) * progress);
            let pivot = finger.knuckle + base * (finger.middle - finger.knuckle);
            result[2 * i] = wrist * around(base, finger.knuckle, finger.knuckle);
            result[2 * i + 1] = wrist * around(distal, finger.middle, pivot);
        }
        Some(result)
    }
}
