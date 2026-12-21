use super::*;

#[derive(Clone)]
pub(crate) struct Frame {
    pub joints: [Vec3; 21],
    pub bones: [Mat4; 21],
    pub fingers: [Option<Box<digits::HandMatrices>>; 2],
    pub face: Option<Box<facial::Matrices>>,
    pub head: Quat,
}

impl Frame {
    #[inline]
    pub(crate) fn skin_bone(&self, i: usize) -> Mat4 {
        if i < digits::BODY_BONES {
            return self.bones[i];
        }
        if i >= facial::START {
            return self
                .face
                .as_ref()
                .map_or(self.bones[4], |face| face[i - facial::START]);
        }
        let digit = i - digits::BODY_BONES;
        let side = digit / digits::HAND_BONES;
        self.fingers[side]
            .as_ref()
            .map_or(self.bones[7 + 4 * side], |hand| {
                hand[digit % digits::HAND_BONES]
            })
    }
}

pub(super) fn around(q: Quat, from: Vec3, to: Vec3) -> Mat4 {
    Mat4::from_rotation_translation(q, to - q * from)
}

#[derive(Clone)]
pub(crate) struct Clip(pub Vec<Frame>);
impl Clip {
    pub fn new(a: &SupportedActivity, h: &IndoorHuman, body: &HumanAssembly) -> Self {
        let mut clip = Self::fitted_cycle(a, h, body);
        if let SupportedAction::Seated { hands } = a.action {
            for (side, hand) in hands.into_iter().enumerate() {
                if hand == SeatedHandMotion::Forearm {
                    a.elbow_gesture(&mut clip, h, body, side);
                }
            }
        }
        if let Some(attention) = a.table_attention {
            attention.fit(body).apply(&mut clip, h, body);
        }
        if matches!(a.action, SupportedAction::Seated { .. }) {
            seated::clear_fingers(&mut clip, h, body);
        }
        if a.head_still {
            for f in &mut clip.0 {
                f.bones[4] = Mat4::IDENTITY;
                f.joints[4] = body.local_joints[4];
                f.head = body.local_head_rotation;
            }
        }
        if let Some(face) = a.facial_motion.filter(|_| a.take_rig(body).is_none()) {
            face.animate(&mut clip, body, None);
        }
        clip
    }
    fn fitted_cycle(a: &SupportedActivity, h: &IndoorHuman, body: &HumanAssembly) -> Self {
        if let (Some(phrases), SupportedAction::Seated { hands }) = (&a.seated_phrases, a.action) {
            return phrases.clip(hands, a.amplitude, h, body);
        }
        let rest: &[Vec3; 21] = body
            .local_joints
            .as_slice()
            .try_into()
            .expect("fitted Anny skeleton");
        let head = body.local_head_rotation;
        let seated = a.seated_gesture.map(|gesture| {
            (
                gesture,
                [5, 9].map(|k| seated::ElbowHinge::fitted(rest[k], rest[k + 1], rest[k + 2])),
            )
        });
        let cardio = a
            .cardio_form
            .map(|form| cardio_form::FittedForm::new(form, a.lead, rest));
        // Preserve the original contact samples, including on slow mat flows.
        let steps = a
            .facial_motion
            .filter(|f| matches!(a.action, SupportedAction::Seated { .. }) && f.valid())
            .map_or(STEPS, |f| {
                STEPS.max((f.seconds * crate::human_motion::POSE_HZ).ceil() as usize)
            });
        let mut frames: Vec<_> = (0..steps)
            .map(|i| {
                frame(
                    a,
                    h,
                    rest,
                    head,
                    TAU * i as f32 / steps as f32,
                    seated.as_ref(),
                    cardio.as_ref(),
                )
            })
            .collect();
        frames.push(frames[0].clone());
        Self(frames)
    }
    pub fn moving_bones(&self) -> [bool; digits::SKIN_BONES] {
        let mut moving = [false; digits::SKIN_BONES];
        for (i, v) in moving.iter_mut().take(digits::BODY_BONES).enumerate() {
            *v = self.0.iter().any(|f| f.bones[i] != Mat4::IDENTITY);
        }
        for side in 0..2 {
            let active = moving[7 + side * 4] || self.0.iter().any(|f| f.fingers[side].is_some());
            let start = digits::BODY_BONES + side * digits::HAND_BONES;
            moving[start..start + digits::HAND_BONES].fill(active);
        }
        let face = moving[4] || self.0.iter().any(|f| f.face.is_some());
        moving[facial::START..].fill(face);
        moving
    }
    #[cfg(test)]
    pub fn at(&self, phase: f32) -> Frame {
        self.normalized(phase / TAU)
    }
    #[cfg(test)]
    pub fn normalized(&self, progress: f32) -> Frame {
        let mut frame = self.0[0].clone();
        self.sample_into(progress, &mut frame);
        frame
    }
    fn interval(&self, progress: f32) -> (&Frame, &Frame, f32) {
        let last = self.0.len() - 1;
        let t = progress.clamp(0., 1.) * last as f32;
        let i = (t as usize).min(last - 1);
        let (a, b) = (&self.0[i], &self.0[i + 1]);
        let f = t - i as f32;
        (a, b, f)
    }

    pub(super) fn head_at(&self, progress: f32) -> Quat {
        let (a, b, f) = self.interval(progress);
        a.head.slerp(b.head, f)
    }

    /// Keep the participant's palette storage across seeks. A channel can
    /// disappear during a hold, in which case skin_bone inherits its parent.
    pub(super) fn sample_into(&self, progress: f32, out: &mut Frame) {
        let (a, b, f) = self.interval(progress);
        out.joints = std::array::from_fn(|j| a.joints[j] + (b.joints[j] - a.joints[j]) * f);
        out.bones = std::array::from_fn(|j| a.bones[j] + (b.bones[j] - a.bones[j]) * f);
        out.head = a.head.slerp(b.head, f);
        let fill = |matrices: &mut [Mat4], start: usize| {
            for (i, dst) in matrices.iter_mut().enumerate() {
                let m = a.skin_bone(start + i);
                *dst = m + (b.skin_bone(start + i) - m) * f;
            }
        };
        for (side, hand) in out.fingers.iter_mut().enumerate() {
            if a.fingers[side].is_some() || b.fingers[side].is_some() {
                let matrices =
                    hand.get_or_insert_with(|| Box::new([Mat4::IDENTITY; digits::HAND_BONES]));
                fill(
                    matrices.as_mut(),
                    digits::BODY_BONES + side * digits::HAND_BONES,
                );
            } else if let Some(matrices) = hand {
                matrices.fill(out.bones[7 + 4 * side]);
            }
        }
        if a.face.is_some() || b.face.is_some() {
            let matrices = out
                .face
                .get_or_insert_with(|| Box::new([Mat4::IDENTITY; facial::COUNT]));
            fill(matrices.as_mut(), facial::START);
        } else if let Some(matrices) = &mut out.face {
            matrices.fill(out.bones[4]);
        }
    }
}

/// The Euclidean distance to the farthest point on the ankle's circular orbit.
/// Tight saddles can admit the fitted still pose yet prevent a complete turn.
pub(crate) fn fit_pedals(a: &mut SupportedActivity, h: &IndoorHuman, j: &[Vec3]) -> bool {
    let Some(exercise::ExerciseSupport::Cycle { contacts, .. }) = h.exercise_support() else {
        return true;
    };
    let center = (contacts.pedals[0] + contacts.pedals[1]) * 0.5;
    // A fully extended knee turns around its pole very quickly. Retain a
    // slight bend throughout the revolution, including the extension peak.
    let reserve = if h.fitted_rider() { 0.036 } else { 0.001 };
    let feasible = |end: f32| {
        (0..2).all(|i| {
            let k = 13 + 4 * i;
            let radial = (contacts.pedals[i] - center).with_x(0.);
            let d = j[k + 2] - radial - j[k];
            let (upper, lower) = (j[k].distance(j[k + 1]), j[k + 1].distance(j[k + 2]));
            // Squared hip-to-ankle reach is a sinusoid in crank angle. Check both
            // endpoints and each interior extremum, including when turning backwards.
            let peak = (d.y * radial.z - d.z * radial.y).atan2(d.dot(radial));
            let limit = (upper + lower - reserve).max(j[k].distance(j[k + 2]) + 1e-6);
            let minimum = (upper - lower).abs() + 0.0001;
            [0., end, peak, peak + PI]
                .into_iter()
                .enumerate()
                .all(|(n, angle)| {
                    let progress = if end < 0. { -angle } else { angle };
                    if n >= 2 && progress.rem_euclid(TAU) > end.abs() {
                        return true;
                    }
                    let distance = (d + Quat::from_rotation_x(-angle) * radial).length();
                    distance <= limit && distance >= minimum
                })
        })
    };
    if feasible(TAU) {
        a.action = SupportedAction::Pedal { rocking_angle: 0. };
        return true;
    }
    let extent = |sign: f32| {
        let (mut low, mut high) = (0., TAU);
        for _ in 0..12 {
            let mid = (low + high) * 0.5;
            if feasible(sign * mid) {
                low = mid
            } else {
                high = mid
            }
        }
        low.min(PI * 1.45) * sign
    };
    let positive = extent(1.);
    let negative = extent(-1.);
    let angle = if positive >= 0.38 && positive >= -negative * 0.68 {
        positive
    } else {
        negative
    };
    if angle.abs() < 0.20 {
        return false;
    }
    a.action = SupportedAction::Pedal {
        rocking_angle: angle,
    };
    true
}

fn frame(
    a: &SupportedActivity,
    h: &IndoorHuman,
    j: &[Vec3; 21],
    head: Quat,
    p: f32,
    seated: Option<&(SeatedGesture, [seated::ElbowHinge; 2])>,
    cardio: Option<&cardio_form::FittedForm>,
) -> Frame {
    let mut f = Frame {
        joints: *j,
        face: None,
        fingers: Default::default(),
        bones: [Mat4::IDENTITY; 21],
        head,
    };
    let pivot = j[4] - head * Vec3::Y * (0.055 * h.stature / 1.75);
    if p == 0. {
        if let Some(form) = cardio {
            form.orient_head(&mut f, pivot, Quat::IDENTITY);
        }
        return f;
    }
    let (s, c) = p.sin_cos();
    let amp = a.amplitude;
    if cardio.is_none() {
        let gaze = match a.action {
            SupportedAction::Seated { .. } => 0.31,
            SupportedAction::Stretch => 0.12,
            _ => 0.045,
        };
        let q = a.seated_gesture.map_or_else(
            || {
                Quat::from_euler(
                    EulerRot::YXZ,
                    a.lead * gaze * s * amp,
                    0.19 * gaze * (2. * p).sin(),
                    0.,
                )
            },
            |gesture| gesture.gaze(s, c, a.lead, amp),
        );
        f.bones[4] = around(q, pivot, pivot);
        f.joints[4] = f.bones[4].transform_point3(j[4]);
        f.head = q * head;
    }
    for i in 0..2 {
        let k = 5 + i * 4;
        let side = if i == 0 { -1. } else { 1. };
        let (shoulder, elbow) = match a.action {
            SupportedAction::Seated { hands } if hands[i] == SeatedHandMotion::Arm => {
                let strength = if side == a.lead { 1. } else { 0.55 };
                // Lift a free forearm away from its rest. A supported palm stays planted.
                seated.map_or_else(
                    || {
                        (
                            Quat::from_rotation_z(side * 0.075 * (1. - c) * amp * strength),
                            Quat::from_rotation_x(0.22 * (1. - c) * amp * strength),
                        )
                    },
                    |(gesture, hinges)| {
                        let (shoulder, bend) = gesture.arm(s, c, side, a.lead, amp);
                        (shoulder, hinges[i].rotation(bend))
                    },
                )
            }
            SupportedAction::Stretch => (
                Quat::from_euler(
                    EulerRot::ZXY,
                    side * 0.19 * s * amp,
                    -0.10 * (1. - c) * amp,
                    0.,
                ),
                Quat::from_rotation_x(-0.10 * (1. - c) * amp),
            ),
            SupportedAction::BeltWalk if cardio.is_none() => (
                Quat::from_rotation_x(-side * 0.30 * (1. - c) * amp),
                Quat::IDENTITY,
            ),
            _ => (Quat::IDENTITY, Quat::IDENTITY),
        };
        if shoulder != Quat::IDENTITY || elbow != Quat::IDENTITY {
            f.bones[k] = around(shoulder, j[k], j[k]);
            f.joints[k + 1] = f.bones[k].transform_point3(j[k + 1]);
            f.bones[k + 1] = around(shoulder * elbow, j[k + 1], f.joints[k + 1]);
            f.bones[k + 2] = f.bones[k + 1];
            for n in [k + 2, k + 3] {
                f.joints[n] = f.bones[k + 1].transform_point3(j[n]);
            }
        }
        if matches!(a.action,SupportedAction::Seated {hands} if hands[i] == SeatedHandMotion::Wrist
            || hands[i] == SeatedHandMotion::Forearm && !poses::lap::palm_down(h, j, i)
            || a.seated_gesture.is_some() && hands[i] == SeatedHandMotion::Arm)
        {
            // An arm can rest on an armrest while the wrist lifts and waves.
            let tip = (j[k + 3] - j[k + 2]).normalize_or(Vec3::NEG_Z);
            let lift = tip.cross(Vec3::Y).normalize_or(Vec3::X);
            let q = a.seated_gesture.map_or_else(
                || {
                    Quat::from_rotation_y(side * 0.16 * s * amp)
                        * Quat::from_axis_angle(lift, 0.28 * (1. - c) * amp)
                },
                |gesture| gesture.wrist(s, c, side, a.lead, amp, lift),
            );
            f.bones[k + 2] = f.bones[k + 1] * around(q, j[k + 2], j[k + 2]);
            f.joints[k + 3] = f.bones[k + 2].transform_point3(j[k + 3]);
        }
        if matches!(a.action, SupportedAction::Seated { hands } if hands[i] == SeatedHandMotion::Arm)
            && !h.worktop_contact.as_ref().is_some_and(|c| c.palms[i])
            && poses::lap::palm_down(h, j, i)
        {
            seated::lift_from_lap(&mut f, j, k, h.stature / 1.75);
        }
        let k = 13 + 4 * i;
        let ankle = j[k + 2];
        let delta = match (a.action, h.exercise_support()) {
            (
                SupportedAction::Pedal { .. },
                Some(exercise::ExerciseSupport::Cycle { contacts, .. }),
            ) => {
                let v = (contacts.pedals[i] - (contacts.pedals[0] + contacts.pedals[1]) * 0.5)
                    .with_x(0.);
                Quat::from_rotation_x(-a.crank_angle(p)) * v - v
            }
            (SupportedAction::BeltWalk, _) => {
                // The motor has constant belt speed. A planted foot recedes
                // linearly; the airborne foot smoothly reverses with the same
                // horizontal velocity at liftoff and touchdown.
                let front = j[15].z.min(j[19].z);
                let stride = (j[15].z - j[19].z).abs();
                let u = (p / TAU + if ankle.z > front { 0.5 } else { 0. }).fract() * 2.;
                let (travel, lift) = if u <= 1. {
                    (u, 0.)
                } else {
                    let swing = u - 1.;
                    let smooth = swing * swing * (3. - 2. * swing);
                    (1. + swing - 2. * smooth, (PI * swing).sin().powi(2))
                };
                Vec3::new(0., 0.064 * amp * lift, front + travel * stride - ankle.z)
            }
            _ => continue,
        };
        let goal = ankle + delta;
        let new_axis = (goal - j[k]).normalize();
        let pole =
            if let Some(program) = h.pose_program.as_ref().filter(|p| {
                matches!(a.action, SupportedAction::Pedal { .. }) && p.palm_pose.is_some()
            }) {
                poses::pedal_pole(new_axis, side, program.foot_splay[i])
            } else {
                // Transport the fitted knee plane as the ankle travels. Re-projecting
                // the original downhill thigh vector can reverse the knee at mid-stride.
                let old_axis = (ankle - j[k]).normalize();
                let bend = (j[k + 1] - j[k])
                    .reject_from_normalized(old_axis)
                    .normalize_or(Vec3::NEG_Z);
                Quat::from_rotation_arc(old_axis, new_axis) * bend
            };
        let (knee, foot) = poses::two_bone(
            j[k],
            goal,
            pole,
            j[k].distance(j[k + 1]),
            j[k + 1].distance(ankle),
        );
        f.joints[k + 1] = knee;
        f.joints[k + 2] = foot;
        f.joints[k + 3] = j[k + 3] + (foot - ankle);
        align_segments(&mut f, j, k);
        f.bones[k + 2] = Mat4::from_translation(foot - ankle);
    }
    if let Some(form) = cardio {
        form.apply(&mut f, j, a, pivot);
        if matches!(a.action, SupportedAction::Pedal { .. }) && h.fitted_rider() {
            // Move the spine and shoulders, but keep the loaded pelvis
            // on the pad. The root joint itself never leaves this pivot.
            f.bones[0] = Mat4::IDENTITY;
        }
    }
    if let Some(flow) = a.mat_flow {
        flow.apply(&mut f, j, a, p, s, c);
    }
    f
}

pub(super) fn align_segments(f: &mut Frame, j: &[Vec3; 21], root: usize) {
    for n in root..root + 2 {
        let q = Quat::from_rotation_arc(
            (j[n + 1] - j[n]).normalize(),
            (f.joints[n + 1] - f.joints[n]).normalize(),
        );
        f.bones[n] = around(q, j[n], f.joints[n]);
    }
}

#[test]
fn reused_pose_storage_handles_missing_fingers_and_face_in_both_seek_directions() {
    let key = |i: usize| {
        let m = Mat4::from_translation(Vec3::new(i as f32 * 0.04, 0.2, 0.1));
        let detail = Mat4::from_rotation_x(i as f32 * 0.07);
        Frame {
            joints: [Vec3::Y; 21],
            bones: [m; 21],
            head: Quat::IDENTITY,
            fingers: std::array::from_fn(|side| {
                (i == side + 2).then(|| Box::new([detail; digits::HAND_BONES]))
            }),
            face: (i == 2).then(|| Box::new([detail; facial::COUNT])),
        }
    };
    let clip = Clip((0..6).map(key).collect());
    let mut scratch = key(0);
    clip.sample_into(0.5, &mut scratch);
    let pointers = |f: &Frame| {
        (
            f.fingers
                .each_ref()
                .map(|hand| std::ptr::from_ref(hand.as_deref().unwrap())),
            std::ptr::from_ref(f.face.as_deref().unwrap()),
        )
    };
    let allocations = pointers(&scratch);
    for t in [0.3, 0.8, 0., 1., 0.56, 0.23, 0.74, 0.5] {
        clip.sample_into(t, &mut scratch);
        assert_eq!(allocations, pointers(&scratch));
        let (a, b, frac) = clip.interval(t);
        for i in 0..digits::SKIN_BONES {
            let start = a.skin_bone(i);
            assert_eq!(
                scratch.skin_bone(i),
                start + (b.skin_bone(i) - start) * frac
            );
        }
    }
}
