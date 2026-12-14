//! FK for the torso and gaze, two-link IK for feet and hands. All targets are
//! in the fitted actor frame, in metres, with local -Z forward and Y up.
use super::super::pose::{around, Frame};
use super::*;
use crate::scene::procedural_indoor::humans::rig::cranial_rotation;
mod gesture;
mod lowering;
mod rhythm;
mod seated;
mod walking;

fn direction(from: Vec3, to: Vec3) -> Quat {
    Quat::from_rotation_arc(from.normalize_or(Vec3::NEG_Y), to.normalize_or(Vec3::NEG_Y))
}
fn grasp_direction(side: f32) -> Vec3 {
    Vec3::new(-side * 0.82, -0.50, -0.28).normalize()
}
pub(super) fn speech_pivot(head: Vec3, rotation: Quat, stature: f32) -> Vec3 {
    head - rotation * Vec3::Y * (0.055 * stature / 1.75)
}

pub(super) struct Rig<'a> {
    joints: &'a [Vec3; 21],
    head: Quat,
    lengths: [f32; 21],
    hand_radii: [f32; 2],
    hands: Option<&'a [digits::FittedHand; 2]>,
}
impl<'a> Rig<'a> {
    pub(super) fn fit(body: &'a HumanAssembly) -> Self {
        let joints: &[Vec3; 21] = body
            .local_joints
            .as_slice()
            .try_into()
            .expect("fitted Anny skeleton");
        let mut lengths = [0.; 21];
        for limb in [5, 9, 13, 17] {
            for i in limb..limb + 3 {
                lengths[i] = joints[i].distance(joints[i + 1]);
            }
        }
        Self {
            joints,
            lengths,
            head: body.local_head_rotation,
            hand_radii: body.hand_radii,
            hands: body.hand_rig.as_deref(),
        }
    }

    /// Lower the hips only as far as needed to reach both shoe targets.
    fn fit_pelvis(
        &self,
        mut pelvis: Vec3,
        rotation: Quat,
        feet: &[(Vec3, Quat); 2],
        margin: f32,
    ) -> Vec3 {
        let j = self.joints;
        for (i, (foot, _)) in feet.iter().enumerate() {
            let k = 13 + 4 * i;
            let hip = pelvis + rotation * (j[k] - j[0]);
            let reach = self.lengths[k] + self.lengths[k + 1] - margin;
            let dy = (reach * reach - hip.xz().distance_squared(foot.xz()))
                .max(0.)
                .sqrt();
            pelvis.y -= (hip.y - foot.y - dy).max(0.);
        }
        pelvis
    }
}
/// The fitted elbow plane fixes axial roll as well as the two segment
/// directions. Independent shortest arcs become ambiguous when a raised
/// forearm points back along its original bind axis.
struct ArmPlane {
    upper_from_bind: Quat,
    lower_from_bind: Quat,
}

impl ArmPlane {
    fn basis(axis: Vec3, normal: Vec3) -> Quat {
        let along = axis.normalize_or(Vec3::NEG_Y);
        let across = normal
            .cross(along)
            .normalize_or(along.any_orthonormal_vector());
        Quat::from_mat3(&Mat3::from_cols(along, across, along.cross(across)))
    }

    fn fit(j: &[Vec3; 21], k: usize) -> Self {
        let upper = j[k + 1] - j[k];
        let lower = j[k + 2] - j[k + 1];
        let normal = upper.cross(lower);
        Self {
            upper_from_bind: Self::basis(upper, normal).inverse(),
            lower_from_bind: Self::basis(lower, normal).inverse(),
        }
    }

    fn rotations(&self, upper: Vec3, lower: Vec3, pole: Vec3) -> (Quat, Quat) {
        let normal = pole.cross(upper + lower);
        (
            Self::basis(upper, normal) * self.upper_from_bind,
            Self::basis(lower, normal) * self.lower_from_bind,
        )
    }
}

struct Limb {
    root: Vec3,
    target: Vec3,
    pole: Vec3,
    basis: Quat,
    end: Quat,
}
fn limb(f: &mut Frame, rig: &Rig, k: usize, l: Limb) {
    fit_limb(f, rig, k, l, None);
}

fn fit_limb(f: &mut Frame, rig: &Rig, k: usize, l: Limb, arm: Option<&ArmPlane>) {
    let j = rig.joints;
    let (middle, end) =
        poses::two_bone(l.root, l.target, l.pole, rig.lengths[k], rig.lengths[k + 1]);
    f.joints[k] = l.root;
    f.joints[k + 1] = middle;
    f.joints[k + 2] = end;
    let (upper, lower) = if let Some(arm) = arm {
        arm.rotations(middle - l.root, end - middle, l.pole)
    } else {
        (
            direction(l.basis * (j[k + 1] - j[k]), middle - l.root) * l.basis,
            direction(l.basis * (j[k + 2] - j[k + 1]), end - middle) * l.basis,
        )
    };
    f.bones[k] = around(upper, j[k], l.root);
    f.bones[k + 1] = around(lower, j[k + 1], middle);
    let end_rotation = if k < 13 {
        // A waving hand inherits the forearm before flexing at the wrist.
        lower * l.end
    } else {
        l.end
    };
    f.bones[k + 2] = around(end_rotation, j[k + 2], end);
    f.joints[k + 3] = f.bones[k + 2].transform_point3(j[k + 3]);
}

pub(super) fn frame(
    take: &Take,
    h: &IndoorHuman,
    rig: &Rig,
    walk: Option<&gait::Walk>,
    holds: &[usize],
    index: usize,
    version: u32,
) -> Frame {
    let j = rig.joints;
    let head = rig.head;
    let t = index as f32 / 20.;
    let beat_time = TAU * t * take.frequency_hz;
    // Slow variation in intensity and timing breaks up repeated gestures on
    // long takes. Contact timing for walking and pickups has its own clock.
    let p =
        beat_time + take.phase + 0.29 * ((0.37 * beat_time + take.phase).sin() - take.phase.sin());
    let emphasis = 0.90 + 0.10 * (0.39 * beat_time + take.phase).cos();
    let amp = take.amplitude * emphasis;
    let s = h.stature / 1.75;
    let side = take.lead;
    let beat = 0.5 - 0.5 * p.cos();
    if take.action == Action::Look {
        let q = Quat::from_euler(
            EulerRot::YXZ,
            side * amp * (0.42 * p.sin() + 0.12 * (p * 0.62).sin()),
            0.12 * amp * (p * 0.83).sin(),
            0.04 * p.cos(),
        );
        let pivot = j[4] - head * Vec3::Y * (0.055 * s);
        let mut f = Frame {
            joints: *j,
            face: None,
            fingers: Default::default(),
            bones: [Mat4::IDENTITY; 21],
            head: q * head,
        };
        f.bones[4] = around(q, pivot, pivot);
        f.joints[4] = f.bones[4].transform_point3(j[4]);
        return f;
    }
    let (grip, stoop, lift) = take
        .pickup
        .map_or((0., 0., 0.), |p| p.movement(t, take.frequency_hz));
    let bend = match take.action {
        Action::PickUp => stoop,
        Action::Bend | Action::FloorReach => beat * beat * (3. - 2. * beat) * amp,
        _ => 0.,
    };
    let gait = (take.action == Action::Walk).then(|| match walk {
        Some(walk) => walk.sample(take, h, index),
        None => gait::sample(take, h, j, index, holds),
    });
    let yaw = gait.as_ref().map_or(Quat::IDENTITY, |g| g.yaw);
    let root = gait.as_ref().map_or(Vec3::ZERO, |g| g.root);
    let stride = gait.as_ref().map_or(0., |g| g.phase.sin());
    let rhythm = if take.action == Action::Sway {
        0.095
    } else {
        0.014
    };
    let lean = rhythm * amp * p.sin();
    let trunk = yaw
        * Quat::from_euler(
            EulerRot::YXZ,
            if let Some(g) = gait.as_ref().filter(|_| walk.is_some()) {
                -0.095 * g.arm_swing
            } else if gait.is_some() {
                -0.082 * stride
            } else {
                side * 0.11 * amp * p.sin()
            },
            -bend
                * (if matches!(take.action, Action::PickUp | Action::FloorReach) {
                    1.15
                } else {
                    0.85
                })
                - 0.025 * stride.abs(),
            lean,
        );
    let mut pelvis = root
        + yaw
            * (j[0]
                + s * Vec3::new(
                    if gait.is_some() {
                        0.024 * stride
                    } else {
                        0.38 * lean
                    },
                    -bend
                        * (if matches!(take.action, Action::PickUp | Action::FloorReach) {
                            0.41
                        } else {
                            0.22
                        })
                        - if gait.is_some() {
                            0.034 + 0.028 * stride * stride
                        } else {
                            0.008 * beat
                        },
                    bend * 0.115,
                ));
    if let Some(walk) = walk {
        pelvis.y = root.y + walk.rest_pelvis_y + 0.017 * s * stride * stride;
    }
    let mut feet = gait
        .as_ref()
        .map_or([(j[15], Quat::IDENTITY), (j[19], Quat::IDENTITY)], |g| {
            g.feet
        });
    if take.action == Action::PickUp {
        // Start a two-handed squat with planted feet on either side of the
        // load. Fit the stance to the shoulder span so the knees can pass
        // beside the clothed torso as the hips fold over the ball.
        let half_span = (0.90 * h.shoulder_width).clamp(0.25 * s, 0.33 * s);
        for (i, (foot, _)) in feet.iter_mut().enumerate() {
            let side = if i == 0 { -1. } else { 1. };
            foot.x = side * foot.x.abs().max(half_span);
            foot.z = foot.z.clamp(-0.09 * s, 0.09 * s);
        }
    }
    // Lower the hips by the smallest extra amount that keeps both soles on
    // their intended paths, including broad stances and longer strides.
    pelvis = rig.fit_pelvis(
        pelvis,
        trunk,
        &feet,
        if walk.is_some() { 0.003 * s } else { 0.001 },
    );
    if let Some(prop) = take.pickup {
        // The ball has a fixed world-space height. Fit the squat to this
        // person's arm lengths so short-armed actors can finish the grasp.
        let mut drop = 0.0_f32;
        for (k, side) in [(5, -1.), (9, 1.)] {
            let shoulder = pelvis + trunk * (j[k] - j[0]);
            let contact = prop.center + Vec3::Y * lift + Vec3::X * (side * prop.radius);
            let wrist = contact - grasp_direction(side) * rig.lengths[k + 2];
            let span = rig.lengths[k] + rig.lengths[k + 1] - 0.004;
            let rise = (span * span - shoulder.xz().distance_squared(wrist.xz()))
                .max(0.)
                .sqrt();
            drop = drop.max(shoulder.y - wrist.y - rise);
        }
        pelvis.y -= grip * drop.min(0.16 * s);
    }
    let torso = around(trunk, j[0], pelvis);
    let mut bones = [torso; 21];
    let upper_rotation = if let Some(walk) = walk {
        bones[1..13].fill(torso * walk.chest_bind);
        trunk * walk.chest_turn
    } else {
        trunk
    };
    // IK writes all four joints of each limb. Only torso joints and limb
    // origins need a forward transform here; the gaze solver writes the head.
    let mut joints = *j;
    for i in [0, 1, 2, 3, 5, 9, 13, 17] {
        joints[i] = bones[i].transform_point3(j[i]);
    }
    let mut f = Frame {
        joints,
        bones,
        head: upper_rotation * head,
        face: None,
        fingers: [None, None],
    };
    // At a corner, the gaze can lead the trunk. The person's independent
    // glance remains present on a straight or held segment.
    let scan = side * amp * (0.25 * (p * 0.73).sin() + 0.09 * (p * 1.31).cos());
    let gaze = Quat::from_euler(
        EulerRot::YXZ,
        gait.as_ref()
            .map_or(scan, |g| g.gaze_yaw + scan * (1. - g.gaze_yaw.abs())),
        0.11 * (p * 0.89).sin() - 0.20 * bend,
        0.048 * (p * 1.17).sin(),
    );
    let neck = j[4] - head * Vec3::Y * (0.055 * s);
    f.head = upper_rotation * gaze * head;
    f.bones[4] = around(
        upper_rotation * gaze,
        neck,
        f.bones[3].transform_point3(neck),
    );
    f.joints[4] = f.bones[4].transform_point3(j[4]);
    let pickup = take.pickup.map(|p| (p, cranial_rotation(&f.joints, 0.)));
    for (i, (foot, rot)) in feet.into_iter().enumerate() {
        let k = 13 + i * 4;
        let sign = if i == 0 { -1. } else { 1. };
        let hip = f.joints[k];
        limb(
            &mut f,
            rig,
            k,
            Limb {
                root: hip,
                target: foot,
                pole: yaw * Vec3::new(sign * 2.0 * stoop, 0., -1.),
                basis: yaw,
                end: rot,
            },
        );
        let k = 5 + i * 4;
        let active = if sign == side { 1. } else { 0.36 };
        let e = beat * amp * active;
        let shoulder = f.joints[k];
        let offset = match take.action {
            Action::Walk => {
                let g = gait.as_ref().expect("walking has a floor route");
                let gesture = g.pause_gesture * active * amp;
                let elbow_lift = if walk.is_some() {
                    0.052 * (-sign * g.arm_swing).max(0.).powi(2)
                } else {
                    0.
                };
                Vec3::new(
                    sign * (0.045 + 0.09 * gesture),
                    -0.47 + 0.23 * gesture + elbow_lift,
                    -0.13 + sign * 0.20 * g.arm_swing - 0.16 * gesture,
                )
            }
            Action::Look => Vec3::new(sign * 0.04, -0.50, -0.07 - 0.04 * e),
            Action::Converse => Vec3::new(
                sign * (0.035 + 0.12 * e),
                -0.32 + 0.23 * e,
                -0.20 - 0.14 * e,
            ),
            Action::Wave => Vec3::new(
                sign * (0.14 + active * 0.13 * (1.7 * p).sin()),
                -0.34
                    + active
                        * amp
                        * (0.44 + 0.17 * beat)
                        * (0.55 + 0.45 * (0.32 * beat_time + take.phase).cos()),
                -0.20,
            ),
            Action::Reach => Vec3::new(
                sign * (0.035 + e * 0.10),
                -0.39 + 0.41 * e,
                -0.12 - 0.45 * e,
            ),
            Action::Stretch => Vec3::new(
                sign * (0.17 + 0.18 * beat),
                -0.28 + 0.76 * beat * amp,
                -0.08 - 0.13 * beat,
            ),
            Action::Sway => Vec3::new(
                sign * (0.12 + 0.13 * beat),
                -0.31 + 0.11 * (p * 1.5 + sign).sin(),
                -0.20,
            ),
            Action::Bend | Action::FloorReach | Action::PickUp => Vec3::new(
                sign * 0.025,
                -0.42 - 0.21 * bend * active,
                -0.12 - 0.13 * bend * active,
            ),
        };
        let mut wrist_goal = shoulder + yaw * offset * s;
        let mut elbow_pole = yaw * Vec3::new(sign * 0.8, -0.28, 0.45);
        // Hands approach the two sides. During the lift the wrist is one
        // fitted hand length outside the contact, with the fingers aimed in.
        let hand_dir = grasp_direction(sign);
        if let Some((prop, chest)) = pickup {
            // Let both elbows open around the bent torso. A pole in the
            // room frame can pull a forearm through the ribs as a twisted
            // actor starts to fold over the ball.
            let outward = chest * (sign * Vec3::X);
            wrist_goal += (0.048 * s - (wrist_goal - shoulder).dot(outward)).max(0.) * outward;
            elbow_pole = chest * Vec3::new(sign, -0.18, -0.24);
            let target = prop.center + Vec3::Y * lift + Vec3::X * (sign * prop.radius);
            wrist_goal = wrist_goal.lerp(target - hand_dir * rig.lengths[k + 2], grip);
            if version >= PICKUP_ARC_VERSION && grip > 0. && grip < 1. {
                // During approach and release the hips have only partially
                // lowered. Reaching straight at a floor prop locks the elbow
                // against the ribs, especially with a rotated trunk. Arc
                // out and reserve a little flexion until both palms close.
                // Keep the solved contacts and the loaded lift exact.
                let arc = 4. * grip * (1. - grip);
                let limit = rig.lengths[k] + rig.lengths[k + 1] - 0.019 * s * arc;
                let reach = wrist_goal - shoulder + outward * (0.026 * s * arc);
                wrist_goal = shoulder + reach.clamp_length_max(limit);
            }
        }
        let end = Quat::from_euler(
            EulerRot::YXZ,
            sign * 0.18 * e,
            if matches!(take.action, Action::PickUp | Action::FloorReach) {
                0.7 * bend * active
            } else {
                0.18 * (p + sign).sin() * amp
            },
            sign * (if take.action == Action::Wave {
                0.56
            } else {
                0.18
            }) * amp
                * (1.7 * p).sin(),
        );
        limb(
            &mut f,
            rig,
            k,
            Limb {
                root: shoulder,
                target: wrist_goal,
                pole: elbow_pole,
                basis: yaw,
                end,
            },
        );
        if take.pickup.is_some() && grip > 0. {
            let wrist = f.joints[k + 2];
            let contact = direction(j[k + 3] - j[k + 2], hand_dir);
            let (_, previous, _) = f.bones[k + 2].to_scale_rotation_translation();
            f.bones[k + 2] = around(previous.slerp(contact, grip), j[k + 2], wrist);
            f.joints[k + 3] = f.bones[k + 2].transform_point3(j[k + 3]);
        }
    }
    f
}
