//! A walker's still frame is supported by a planted foot and a trailing
//! forefoot. Travel clips supply their own foot targets and timing.
use super::*;

#[derive(Clone, Copy)]
pub(in super::super) enum RestLane {
    Beside,
    Ahead,
    Gather,
    FoldBoth,
}

impl PoseProgram {
    /// A hand passes beside the trousers before it can swing inward again.
    /// Fit both bearings simultaneously in the torso frame. This keeps
    /// the fore/aft swing, arm length, and the sampled elbow bend.
    pub(in super::super) fn free_joints(&mut self, h: &IndoorHuman, lane: RestLane) -> Vec<Vec3> {
        let joints = self.solve(h.stature, h.build, h.shoulder_width, false);
        if self.fit_hands(h, &joints, lane) {
            self.solve(h.stature, h.build, h.shoulder_width, false)
        } else {
            joints
        }
    }
    pub(in super::super) fn fit_hands(
        &mut self,
        h: &IndoorHuman,
        joints: &[Vec3],
        lane: RestLane,
    ) -> bool {
        let s = h.stature / 1.75;
        let breadth = s * (1. + 0.32 * (h.build - 1.));
        let inverse = self.torso_rotation().inverse();
        let mut r = stream(h.seed, u64::from_le_bytes(*b"WalkHips"));
        let fold = matches!(lane, RestLane::FoldBoth);
        let mut rerun = false;
        for (index, side) in [-1., 1.].into_iter().enumerate() {
            let k = 5 + 4 * index;
            let wrist = joints[k + 2];
            let across = wrist - joints[0];
            let mut arm = wrist - joints[k];
            let margin = if h.pose == HumanPoseKind::StandingWalking {
                r.random_range(0.297..0.313)
            } else {
                r.random_range(0.303..0.327)
            };
            if !fold && arm.y > -0.30 * s {
                continue;
            }
            // A trailing palm returns to the hip sooner than a leading
            // one. Leave more room in front for the thigh and fingers.
            // A bent thigh can pass under the heel of the hand even
            // when the knee is far ahead. Keep the low hand outside
            // until it has cleared the entire upper half of the thigh.
            let along = if self.push_off_rad.is_some() {
                across.z / breadth
            } else {
                let hip = joints[13 + index * 4].z;
                let thigh = hip.midpoint(joints[14 + index * 4].z);
                let nearest = wrist.z.clamp(hip.min(thigh), hip.max(thigh));
                (wrist.z - nearest) / breadth
            };
            let swing = if along >= 0.0 {
                (along - 0.093) / 0.142
            } else {
                (-along - 0.092) / 0.205
            }
            .clamp(0., 1.);
            let min_width = (margin - 0.104 * swing * swing * (3. - 2. * swing)) * breadth;
            let add = min_width - side * across.x;
            if !fold && add <= 0. {
                continue;
            }
            let reach = arm.length_squared();
            if fold || matches!(lane, RestLane::Gather) {
                // Bring the low hand in front of the waist. Near a physical
                // obstruction both elbows may need to tuck forward together.
                let across = r.random_range(0.106..0.174) * breadth;
                let down = r.random_range(0.185..0.271) * s;
                let front = r.random_range(0.299..0.344) * s;
                let target = Vec3::new(side * (across - 0.5 * h.shoulder_width), -down, -front);
                self.aim_wrist(index, target, h.stature);
                rerun = true;
                continue;
            }
            if matches!(lane, RestLane::Ahead) {
                let z = -(0.264 + 0.047 * r.random::<f32>()) * breadth;
                arm.z += z - across.z;
                arm.x += side * (0.186 * breadth - side * across.x).max(0.);
            } else {
                arm.x += side * add;
            }
            let vertical = reach - arm.xz().length_squared();
            if vertical < 0.0 {
                continue;
            }
            arm.y = -vertical.sqrt();
            let local = inverse * arm;
            self.arm_elevation[index] = local.y.atan2(local.xz().length());
            self.arm_sweep[index] = (side * local.x).atan2(-local.z);
            rerun = true;
        }
        rerun
    }

    pub(in super::super) fn set_step(&mut self, h: &IndoorHuman, short: bool) {
        let mut r = stream(h.seed, u64::from_le_bytes(*b"WalkStep"));
        let scale = h.stature / 1.75;
        let leg = scale * self.limb_proportions.reference_leg_length_m() / 0.86;
        let cautious = short || r.random_bool(0.17);
        // A step length is the separation of consecutive footfalls. The
        // stored stride is the excursion of ONE ankle from the midline.
        self.stride = leg
            * if cautious {
                r.random_range(0.125..0.245)
            } else {
                r.random_range(0.238..0.352)
            };
        let phase = self.phase.sin();
        let step = self.stride * phase / leg;
        let transfer = (step.abs() * 3.5).min(1.);
        self.stance =
            (r.random_range(0.147..0.211) + 0.026 * (1. - transfer)) * (scale * h.build).sqrt();
        self.weight_shift = 0.57 * self.weight_shift - 0.018 * phase * scale;
        self.lean.y = self.lean.y * 0.48 - 0.037 * transfer;
        self.torso_twist = self.torso_twist * 0.31 + 0.105 * phase;
        self.push_off_rad = Some(r.random_range(0.14..0.40) * transfer * transfer);
        self.fit_free_arms(h.seed, HumanPoseKind::StandingWalking);
    }

    pub(in super::super) fn heel_roll(&self, foot: usize) -> f32 {
        self.pan_posture.map_or_else(
            || {
                if foot == usize::from(self.phase.sin() > 0.) {
                    self.push_off_rad.unwrap_or(0.)
                } else {
                    0.
                }
            },
            |p| p.heel_pitch_rad,
        )
    }
}
