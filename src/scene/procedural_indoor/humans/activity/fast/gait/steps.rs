//! Plan footsteps once per moving bout. Source frames address the original
//! route clock directly and each foot stays at its last plant until toe-off.
use super::{sole::Sole, *};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WalkingForm {
    pub step_variation: f32,
    /// Fraction of each step spent rolling off or accepting weight at each end.
    pub contact_fraction: f32,
    pub toe_off_rad: f32,
    pub heel_strike_rad: f32,
    /// Airborne clearance as a fraction of the actor's stature.
    pub clearance_fraction: f32,
    pub arm_swing_scale: f32,
    /// Centre-to-centre walking track as a fraction of stature.
    pub track_fraction: f32,
}
impl WalkingForm {
    pub(in super::super) fn sample(brisk: bool, rng: &mut impl Rng) -> Self {
        let drive = if brisk {
            rng.random_range(0.45..1.)
        } else {
            rng.random_range(0.0..0.64)
        };
        Self {
            step_variation: rng.random_range(0.035..0.14),
            contact_fraction: 0.15 - 0.05 * drive + rng.random_range(-0.017..0.017),
            toe_off_rad: 0.20 + 0.23 * drive + rng.random_range(-0.045..0.045),
            heel_strike_rad: 0.11 + 0.17 * drive + rng.random_range(-0.04..0.04),
            clearance_fraction: 0.025 + 0.019 * drive + rng.random_range(-0.005..0.005),
            track_fraction: rng.random_range(0.057..0.089),
            arm_swing_scale: 0.64 + 0.48 * drive + rng.random_range(-0.12..0.12),
        }
    }
    pub(in super::super) fn valid(self) -> bool {
        (0.0..=0.25).contains(&self.step_variation)
            && (0.05..=0.22).contains(&self.contact_fraction)
            && (0.0..=0.55).contains(&self.toe_off_rad)
            && (0.0..=0.40).contains(&self.heel_strike_rad)
            && (0.01..=0.06).contains(&self.clearance_fraction)
            && (0.04..=0.12).contains(&self.track_fraction)
            && (0.3..=1.4).contains(&self.arm_swing_scale)
    }
}
#[derive(Clone, Copy)]
struct Plant {
    position: Vec3,
    rotation: Quat,
}
impl Plant {
    fn foot(self, sole: &Sole, pitch: f32, lift: f32) -> (Vec3, Quat) {
        let (offset, pitch) = sole.roll(pitch);
        (
            self.position + self.rotation * offset + Vec3::Y * lift,
            self.rotation * pitch,
        )
    }
}
struct Step {
    start: f32,
    end: f32,
    feet: [Plant; 2],
    landing: Plant,
    side: usize,
    excursion: f32,
}
struct Bout {
    start_frame: usize,
    end_frame: usize,
    keys: std::ops::RangeInclusive<usize>,
    ramps: [f32; 2],
    plants: [Plant; 2],
    steps: Vec<Step>,
}
pub(in super::super) struct Walk {
    form: WalkingForm,
    soles: [Sole; 2],
    bouts: Vec<Bout>,
    inverse: Quat,
    pub(in super::super) chest_turn: Quat,
    pub(in super::super) chest_bind: Mat4,
    pub(in super::super) rest_pelvis_y: f32,
}
fn smooth(x: f32) -> f32 {
    let x = x.clamp(0., 1.);
    x * x * (3. - 2. * x)
}

impl Bout {
    // A handoff must occur on a source frame. Then one sole is stationary
    // across every interpolation interval, even for a randomly timed capture.
    fn snap_handoffs(&self, take: &Take, edges: &mut [f32]) {
        let count = edges.len() - 1;
        if self.end_frame - self.start_frame < count {
            return;
        }
        let keys = &take.route[self.keys.clone()];
        let mut previous = self.start_frame;
        for (step, edge) in edges.iter_mut().enumerate().take(count).skip(1) {
            let i = keys
                .partition_point(|k| k.distance_m < *edge)
                .clamp(1, keys.len() - 1);
            let (a, b) = (keys[i - 1], keys[i]);
            let t = (*edge - a.distance_m) / (b.distance_m - a.distance_m);
            let frame = a.frame + (t * (b.frame - a.frame) as f32).round() as usize;
            previous = frame.clamp(previous + 1, self.end_frame - (count - step));
            *edge = self.route_pose(take, previous).2;
        }
    }
    fn route_pose(&self, take: &Take, frame: usize) -> (Vec2, f32, f32) {
        let keys = &take.route[self.keys.clone()];
        let pose = at(keys, frame as f32, |k| k.frame as f32);
        let first = keys[0].distance_m;
        let last = keys[keys.len() - 1].distance_m;
        let eased = |d: f32, ramp: f32| {
            let u = d / ramp;
            d * u * (2. - u)
        };
        // Zero speed at rest; rejoin the room path at its authored speed
        // before the first corner and preserve every waypoint time.
        let d = if pose.2 - first < self.ramps[0] {
            first + eased(pose.2 - first, self.ramps[0])
        } else if last - pose.2 < self.ramps[1] {
            last - eased(last - pose.2, self.ramps[1])
        } else {
            return pose;
        };
        at(keys, d, |k| k.distance_m)
    }
}

impl Walk {
    pub(in super::super) fn fit(
        take: &Take,
        form: WalkingForm,
        h: &IndoorHuman,
        body: &HumanAssembly,
    ) -> Self {
        let inverse = Quat::from_rotation_y(-h.yaw);
        let soles = Sole::fit_pair(body);
        let rest_width = |side: usize| body.local_joints[15 + 4 * side].x.abs().clamp(0.075, 0.155);
        let plant = |p: Vec2, y: f32, side: usize, width: f32| {
            let rotation = Quat::from_rotation_y(y - h.yaw);
            let lateral = [-1., 1.][side] * width.max(soles[side].medial_width + 0.009);
            Plant {
                position: inverse * (Vec3::new(p.x, 0., p.y) - h.position.with_y(0.))
                    + rotation * (Vec3::X * lateral),
                rotation,
            }
        };
        let all = &take.route;
        let mut feet =
            std::array::from_fn(|i| plant(all[0].position, all[0].yaw, i, rest_width(i)));
        let mut side = usize::from(take.lead > 0.);
        let mut rng = stream(
            u64::from(take.phase.to_bits()),
            u64::from_le_bytes(*b"Footstep"),
        );
        let mut bouts = Vec::new();
        let mut first = 0;
        while first + 1 < all.len() {
            let mut last = first + 1;
            let moving = all[last].distance_m > all[first].distance_m;
            while last + 1 < all.len()
                && (all[last + 1].distance_m > all[last].distance_m) == moving
            {
                last += 1;
            }
            let route = &all[first..=last];
            let start_frame = all[first].frame;
            let end_frame = all[last].frame;
            let mut bout = Bout {
                start_frame,
                end_frame,
                keys: first..=last,
                ramps: [0.; 2],
                plants: feet,
                steps: Vec::new(),
            };
            if moving {
                let origin = all[first].distance_m;
                let total = all[last].distance_m - origin;
                let ramp = (0.83 * take.step_m).min(0.4 * total);
                bout.ramps = [
                    ramp.min(all[first + 1].distance_m - origin),
                    ramp.min(all[last].distance_m - all[last - 1].distance_m),
                ];
                let count = ((total / take.step_m).ceil() as usize)
                    .clamp(2, (end_frame - start_frame).max(2));
                // Normalize after sampling so every bout lands precisely at
                // its authored stop, including the final gathering step.
                let mut edges = Vec::with_capacity(count + 1);
                edges.push(0.);
                let mut sum = 0.;
                for k in 0..count {
                    let end_step = k == 0 || k + 1 == count;
                    let weight = rng.random_range(-1.0..1.) * form.step_variation + 1.;
                    sum += weight * if end_step { 0.79 } else { 1. };
                    edges.push(sum);
                }
                for d in &mut edges {
                    *d = origin + total * (*d / sum);
                }
                *edges.last_mut().unwrap() = all[last].distance_m;
                bout.snap_handoffs(take, &mut edges);
                bout.steps.reserve(count);
                for k in 0..count {
                    let next = if k + 2 >= count {
                        all[last].distance_m
                    } else {
                        edges[k + 1] + 0.43 * (edges[k + 2] - edges[k + 1])
                    };
                    let (p, y, _) = at(route, next, |v| v.distance_m);
                    let width = if k + 2 >= count {
                        rest_width(side)
                    } else {
                        let turn = feet[side]
                            .rotation
                            .angle_between(Quat::from_rotation_y(y - h.yaw));
                        0.5 * h.stature * form.track_fraction + 0.028 * turn.min(1.)
                    };
                    let landing = plant(p, y, side, width);
                    let excursion = (feet[side].position.distance(landing.position)
                        / (2. * take.step_m))
                        .clamp(0., 1.15);
                    bout.steps.push(Step {
                        start: edges[k],
                        end: edges[k + 1],
                        feet,
                        landing,
                        side,
                        excursion,
                    });
                    feet[side] = landing;
                    side ^= 1;
                }
            }
            bouts.push(bout);
            first = last;
        }
        // The original still pose may have staggered feet and bent knees.
        // Fit a relaxed double-support height to these feet and leg lengths.
        let j = &body.local_joints;
        let rest_pelvis_y = (0..2)
            .map(|i| {
                let k = 13 + 4 * i;
                let hip = j[k];
                let reach = 0.986 * (hip.distance(j[k + 1]) + j[k + 1].distance(j[k + 2]));
                let x = [-1., 1.][i] * rest_width(i).max(soles[i].medial_width + 0.009);
                let horizontal = hip.xz().distance_squared(Vec2::new(x, 0.));
                soles[i].roll(0.).0.y + (reach * reach - horizontal).max(0.).sqrt()
                    - (hip.y - j[0].y)
            })
            .fold(f32::INFINITY, f32::min);
        // A fitted standing person can be turned towards a conversation. Keep
        // some of that asymmetry while bringing the shoulders along the route.
        let shoulders = body.local_joints[9] - body.local_joints[5];
        let twist = (-shoulders.z).atan2(shoulders.x);
        let chest_turn = Quat::from_rotation_y(twist.clamp(-0.14, 0.14) - twist);
        let waist = body.local_joints[1];
        let chest_bind = Mat4::from_rotation_translation(chest_turn, waist - chest_turn * waist);
        Self {
            chest_turn,
            chest_bind,
            rest_pelvis_y,
            form,
            soles,
            bouts,
            inverse,
        }
    }
    pub(in super::super) fn sample(&self, take: &Take, h: &IndoorHuman, frame: usize) -> Gait {
        let bout = &self.bouts[self.bouts.partition_point(|b| b.end_frame < frame)];
        let (p, yaw, d) = bout.route_pose(take, frame);
        let mut g = Gait {
            root: self.inverse * (Vec3::new(p.x, 0., p.y) - h.position.with_y(0.)),
            yaw: Quat::from_rotation_y(yaw - h.yaw),
            gaze_yaw: sightline(take, frame, yaw),
            feet: [(Vec3::ZERO, Quat::IDENTITY); 2],
            phase: 0.,
            arm_swing: 0.,
            pause_gesture: 0.,
        };
        if bout.steps.is_empty() {
            g.feet = std::array::from_fn(|i| bout.plants[i].foot(&self.soles[i], 0., 0.));
            g.pause_gesture = (PI * (frame - bout.start_frame) as f32
                / (bout.end_frame - bout.start_frame) as f32)
                .sin()
                .powi(2);
            return g;
        }
        let count = bout.steps.len();
        let k = bout.steps.partition_point(|s| s.end <= d).min(count - 1);
        let step = &bout.steps[k];
        let f = ((d - step.start) / (step.end - step.start).max(f32::EPSILON)).clamp(0., 1.);
        let i = step.side;
        g.feet[1 - i] = step.feet[1 - i].foot(&self.soles[1 - i], 0., 0.);
        let support = self.form.contact_fraction;
        let swing = ((f - support) / (1. - 2. * support)).clamp(0., 1.);
        let blend = smooth(swing);
        let plant = Plant {
            position: step.feet[i].position.lerp(step.landing.position, blend),
            rotation: step.feet[i].rotation.slerp(step.landing.rotation, blend),
        };
        let toe = self.form.toe_off_rad * step.excursion;
        let heel = self.form.heel_strike_rad * step.excursion;
        let pitch = if f < support {
            -toe * smooth(f / support)
        } else if f > 1. - support {
            heel * smooth((1. - f) / support)
        } else {
            -toe + (toe + heel) * smooth(swing / 0.83)
        };
        let lift =
            (PI * swing).sin().powi(2) * h.stature * self.form.clearance_fraction * step.excursion;
        g.feet[i] = plant.foot(&self.soles[i], pitch, lift);
        g.phase = (i as f32 + f) * PI;
        let envelope = (k as f32 + f).min((count - k) as f32 - f).clamp(0., 1.);
        let foot_lead = (g.yaw.inverse() * (g.feet[0].0 - g.feet[1].0)).z / take.step_m;
        g.arm_swing = (0.72 * foot_lead.clamp(-1.15, 1.15) + 0.28 * g.phase.cos())
            * smooth(envelope)
            * self.form.arm_swing_scale;
        g
    }
}
