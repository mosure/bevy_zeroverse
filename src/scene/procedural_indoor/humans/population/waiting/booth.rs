//! A booth has a fixed front edge, unlike a chair that can slide back.
//! Fit the diner within the assigned cushion. All the usual person, garment,
//! sole, table structure and reservation tests still follow this proposal.
use super::*;

impl Place {
    pub(super) fn booth_pose(
        &self,
        bank: &IndoorObject,
        table: &IndoorObject,
        h: &mut IndoorHuman,
        mut pose: poses::PoseProgram,
        rng: &mut ChaCha8Rng,
    ) -> bool {
        let scale = h.stature / 1.75;
        let to_table = bank.transform().rotation.inverse() * (table.position - bank.position);
        let slack = self.width * 0.5 - 0.155 * h.build * scale - 0.002;
        if slack < 0. {
            return false;
        }
        // Offset within a cushion. Let diners near the ends turn inwards
        // slightly, and vary the knee spacing to miss legs and pedestal feet.
        let hip_x = self.x + slack.min(0.102) * rng.random_range(-1.0..1.0);
        let turn = ((to_table.x - hip_x).atan2(to_table.z) * rng.random_range(0.08..0.34)
            + rng.random_range(-0.107..0.107))
        .clamp(-0.16, 0.16);
        h.yaw = bank.yaw + PI + turn;
        let rot = Quat::from_rotation_y(PI + turn);
        pose.stride *= rng.random_range(0.06..0.32);
        pose.stance = rng.random_range(0.178..0.304) * scale;
        h.joints = pose.solve(h.stature, h.build, h.shoulder_width, true);
        let hip = rot * h.joints[0];

        // Compute the usable depth after solving legs, including yaw,
        // actual stature, foot stagger and the projection of each heel.
        let min = 0.157 * scale;
        let mut max = (self.front - self.back - 0.142 * scale).min(0.276 * scale);
        for (heel, _, _) in footwear::seated_soles(h) {
            max = max.min((rot * heel).z - hip.z - 0.026);
        }
        if max < min {
            return false;
        }
        let inset = min.lerp(max, rng.random_range(0.40..1.0));
        let root = Vec3::new(hip_x - hip.x, 0., self.front - inset - hip.z);
        h.position = bank.transform().transform_point(root);

        // Fit an idle hand to its own thigh. Hip height is a poor proxy
        // for the lap when one knee drops below the other. Keep the near
        // edge in mind when choosing how far along the leg to reach.
        let gap = to_table.z - 0.5 * table.size.z - self.front + inset;
        let reach = ((gap / scale - 0.359) / 0.41).clamp(0.035, 0.56);
        let gesture = (h.pose == HumanPoseKind::SeatedTalking && rng.random_bool(0.83))
            .then(|| rng.random_range(0..2));
        let to_chest = pose.torso_rotation().inverse();
        for (arm, shoulder) in [5, 9].into_iter().enumerate() {
            if Some(arm) == gesture {
                continue;
            }
            let side = if arm == 0 { -1. } else { 1. };
            let thigh = 13 + arm * 4;
            let wrist = h.joints[thigh].lerp(h.joints[thigh + 1], rng.random_range(-0.014..reach))
                + scale
                    * Vec3::new(
                        side * rng.random_range(-0.022..0.048),
                        rng.random_range(0.099..0.129) * h.build.sqrt(),
                        0.,
                    );
            pose.aim_wrist(arm, to_chest * (wrist - h.joints[shoulder]), h.stature);
        }
        h.joints = pose.solve(h.stature, h.build, h.shoulder_width, true);
        h.pose_program = Some(pose);
        true
    }
}
