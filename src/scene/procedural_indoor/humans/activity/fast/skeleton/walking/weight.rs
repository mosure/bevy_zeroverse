//! Fit a walker's vertical motion to the feet before solving the limbs.
use super::*;

/// One source instant. The height after fitting both planted shoes is an
/// upper bound. A lower pose lets the knees flex without moving a contact.
pub(super) struct Support {
    pub gait: gait::Gait,
    pub load: f32,
    pub hip: Quat,
    pub pelvis: Vec3,
    limit: f32,
}
impl Rig<'_> {
    pub(super) fn support(
        &self,
        gait: gait::Gait,
        form: WalkingCarriage,
        stature: f32,
        rest_y: f32,
    ) -> Support {
        let load = gait.phase.sin() * gait.engagement;
        let transfer = form
            .balance
            .map_or(0., |b| b.shift * stature * gait.transfer.x);
        // The knee accepts body weight just after the heel lands.
        let drop = form.response.map_or(0., |r| {
            r.loading_drop * (gait.phase - 0.12 * PI).cos().powi(4) * gait.engagement
        });
        let hip = gait.yaw
            * Quat::from_euler(
                EulerRot::YXZ,
                form.hip_turn_rad * gait.arm_swing,
                0.,
                0.051 * load,
            );
        let mut pelvis = gait.root
            + gait.yaw * (self.joints[0] + Vec3::X * (stature * form.weight_shift * load));
        pelvis.y = gait.root.y + rest_y + stature * 0.010 * load * load - stature * drop;
        if form.balance.is_some() {
            pelvis += gait.yaw
                * Vec3::new(
                    transfer,
                    -0.16 * transfer.abs(),
                    -0.012 * stature * gait.transfer.y,
                );
        }
        let pelvis = self.fit_pelvis(pelvis, hip, &gait.feet, 0.003 * stature / 1.75);
        Support {
            gait,
            load,
            hip,
            pelvis,
            limit: pelvis.y,
        }
    }
}
/// Begin bending before the front heel lands and let the hips rise
/// gradually afterwards. Work in source time and preserve the route, the
/// placement of each shoe and the frame-specific leg extension bound.
pub(super) fn settle(steps: &mut [Support], stature: f32) {
    if steps.len() < 3 {
        return;
    }
    let hz = crate::human_motion::POSE_HZ;
    // Two source frames on either side of contact span 200 ms.
    let response = 0.5 * 5.8 * (stature / 1.75) / (hz * hz);
    let last = steps.len() - 1;
    for i in 0..steps.len() {
        let mut height = steps[i].limit;
        for n in [1usize, 2] {
            let near = steps[i.saturating_sub(n)]
                .limit
                .min(steps[(i + n).min(last)].limit);
            height = height.min(near + response * (n * n) as f32);
        }
        steps[i].pelvis.y = height;
    }
    // Smooth only the vertical response. Use the original neighbour on
    // each side, so a reversed clip gets the same result in reverse.
    for _ in 0..2 {
        let mut before = steps[0].pelvis.y;
        for i in 1..last {
            let after = steps[i + 1].pelvis.y;
            let step = &mut steps[i];
            let y = step.pelvis.y;
            step.pelvis.y = (y + 0.55 * (before.midpoint(after) - y)).min(step.limit);
            before = y;
        }
    }
}
