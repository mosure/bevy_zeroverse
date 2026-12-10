//! Seated conversation starts from the actual lap, armrest or desk posture.
//! The seat and legs remain the reference; each arm can be shortened separately.
use super::*;

impl SeatedPhrases {
    pub(crate) fn clip(
        &self,
        hands: [SeatedHandMotion; 2],
        amplitude: f32,
        h: &IndoorHuman,
        body: &HumanAssembly,
    ) -> Clip {
        let rig = Rig::fit(body);
        let j = rig.joints;
        let rest = Frame {
            joints: *j,
            head: rig.head,
            bones: [Mat4::IDENTITY; 21],
            face: None,
            fingers: Default::default(),
        };
        let chest = cranial_rotation(j, 0.);
        let neck = j[4] - rig.head * Vec3::Y * (0.055 * h.stature / 1.75);
        let arms = [5, 9].map(|k| walking::ArmPlane::fit(j, k));
        let forearms = [5, 9].map(|k| (j[k + 2] - j[k + 1]).normalize_or(Vec3::NEG_Y));
        let palms = [5, 9].map(|k| (j[k + 3] - j[k + 2]).normalize_or(Vec3::NEG_Z));
        let lift = palms.map(|p| p.cross(Vec3::Y).normalize_or(Vec3::X));
        let neutral = [0, 1].map(|i| direction(palms[i], forearms[i]));
        let lap = [0, 1].map(|i| poses::lap::palm_down(h, j, i));
        let steps = (self.period_s * crate::human_motion::POSE_HZ).ceil() as usize;
        let mut frames = Vec::with_capacity(steps + 1);
        for index in 0..steps {
            let phase = index as f32 / steps as f32;
            let t = self.period_s * phase;
            let mut f = rest.clone();
            let stroke = self
                .strokes
                .iter()
                .find(|s| s.start_s < t && t < s.start_s + s.duration_s)
                .map(|s| (s, (t - s.start_s) / s.duration_s));
            // The hands can come completely to rest between two remarks.
            // Let attention continue across that gap and through the loop seam.
            let (sin, cos) = (TAU * phase).sin_cos();
            let yaw = self.resting_gaze_rad.x * sin * (0.76 + 0.24 * cos);
            let mut look = Vec3::new(yaw, self.resting_gaze_rad.y * (2. * sin * cos), -0.12 * yaw);
            if let Some((s, u)) = stroke {
                let focus = gesture::smooth(u, 0., 0.24) * (1. - gesture::smooth(u, 0.74, 1.));
                let side = if s.right_lead { 1. } else { -1. };
                look += Vec3::new(
                    -side * (0.06 + 0.19 * s.width),
                    0.10 * s.height - 0.035,
                    -0.034 * side,
                ) * focus;
            }
            if look != Vec3::ZERO {
                let head = chest
                    * Quat::from_euler(EulerRot::YXZ, look.x, look.y, look.z)
                    * chest.inverse();
                f.head = head * rig.head;
                f.bones[4] = around(head, neck, neck);
                f.joints[4] = f.bones[4].transform_point3(j[4]);
            }
            if let Some((s, u)) = stroke {
                let flourish = s.flourish(u);
                for (i, &mode) in hands.iter().enumerate() {
                    if mode == SeatedHandMotion::Still
                        || (mode == SeatedHandMotion::Forearm && lap[i])
                    {
                        continue;
                    }
                    let k = 5 + 4 * i;
                    let hand = s.hand(i, u, amplitude, flourish);
                    if hand.weight <= 0. {
                        continue;
                    }
                    let sign = [-1., 1.][i];
                    let wrist = k + 2;
                    if matches!(mode, SeatedHandMotion::Wrist | SeatedHandMotion::Forearm) {
                        let q = Quat::from_rotation_y(0.52 * hand.turn)
                            * Quat::from_axis_angle(
                                lift[i],
                                hand.weight * (0.16 + 0.10 * flourish),
                            );
                        f.bones[wrist] = around(q, j[wrist], j[wrist]);
                        f.joints[wrist + 1] = f.bones[wrist].transform_point3(j[wrist + 1]);
                        if let Some(rigs) = rig.hands {
                            s.pose_fingers(
                                &mut f,
                                &rigs[i],
                                i,
                                u,
                                0.64 * hand.weight * self.finger_expression,
                            );
                        }
                        continue;
                    }
                    let span = rig.lengths[k] + rig.lengths[k + 1];
                    let root = j[k];
                    let target = root + chest * (span * hand.offset);
                    let pole = chest * Vec3::new(sign * 0.82, -0.65, 0.18);
                    let (e, w) =
                        poses::two_bone(root, target, pole, rig.lengths[k], rig.lengths[k + 1]);
                    let (upper, lower) = arms[i].rotations(e - root, w - e, pole);
                    // Ease the upper arm and the elbow in their own frames.
                    // At zero reach both exactly recover this person's bind pose.
                    let shoulder = Quat::IDENTITY.slerp(upper, hand.weight);
                    let elbow =
                        shoulder * Quat::IDENTITY.slerp(upper.inverse() * lower, hand.weight);
                    f.bones[k] = around(shoulder, root, root);
                    f.joints[k + 1] = f.bones[k].transform_point3(j[k + 1]);
                    f.bones[k + 1] = around(elbow, j[k + 1], f.joints[k + 1]);
                    f.joints[wrist] = f.bones[k + 1].transform_point3(j[wrist]);
                    let palm = Quat::IDENTITY.slerp(neutral[i], 0.75 * hand.weight);
                    let end = elbow
                        * Quat::from_axis_angle(forearms[i], hand.turn)
                        * Quat::from_axis_angle(lift[i], hand.flex)
                        * palm;
                    f.bones[wrist] = around(end, j[wrist], f.joints[wrist]);
                    f.joints[wrist + 1] = f.bones[wrist].transform_point3(j[wrist + 1]);
                    if lap[i] {
                        super::super::super::seated::lift_from_lap(&mut f, j, k, h.stature / 1.75);
                    }
                    s.finish_hand(
                        &mut f,
                        &rig,
                        i,
                        u,
                        hand.weight,
                        Some(self.finger_expression),
                    );
                }
            }
            frames.push(f);
        }
        frames.push(rest);
        Clip(frames)
    }
}
