//! Plan footsteps once per moving bout. Source frames address the original
//! route clock directly and each foot stays at its last plant until toe-off.
use super::{sole::Sole, *};
mod clearance;
mod rhythm;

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
    /// Pelvis, chest and arm carriage while following these foot plants.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub carriage: Option<WalkingCarriage>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WalkingCarriage {
    pub hip_turn_rad: f32,
    pub shoulder_turn_rad: f32,
    /// Lateral weight transfer as a fraction of stature.
    pub weight_shift: f32,
    /// Relaxed through bent-elbow carriage, independent of step length.
    pub elbow_flexion: f32,
    /// Small signed difference between the left and right arm excursions.
    pub arm_asymmetry: f32,
    /// Response to landing, reversing an arm swing and rounding a corner.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response: Option<StrideResponse>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub footwork: Option<Footwork>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub balance: Option<WalkingBalance>,
    /// Shoulder excursion and elbow carriage of the unoccupied arms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pace_response: Option<PaceResponse>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StrideResponse {
    /// Hip lowering during weight acceptance, as a fraction of stature.
    pub loading_drop: f32,
    /// Time constant of the passive arm swing.
    pub arm_lag_seconds: f32,
    /// Inward trunk tilt at one radian per second of turning.
    pub turn_lean: f32,
    /// Left and right tendency to carry a flexed arm near the waist between gestures.
    #[serde(default)]
    pub arm_hold: [f32; 2],
}

impl WalkingForm {
    pub(in super::super) fn sample(brisk: bool, version: u32, rng: &mut impl Rng) -> Self {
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
            carriage: (version >= 398).then(|| WalkingCarriage {
                hip_turn_rad: rng.random_range(0.045..0.11) + 0.04 * drive,
                shoulder_turn_rad: rng.random_range(0.05..0.13) + 0.045 * drive,
                weight_shift: rng.random_range(0.009..0.021),
                elbow_flexion: rng.random_range(0.04..0.83) + 0.16 * drive,
                arm_asymmetry: rng.random_range(-0.21..0.21),
                response: (version >= 399).then(|| StrideResponse {
                    loading_drop: rng.random_range(0.005..0.023),
                    arm_lag_seconds: rng.random_range(0.045..0.135),
                    turn_lean: rng.random_range(0.035..0.105),
                    arm_hold: {
                        let mut hold = [0.; 2];
                        if rng.random_bool(0.30) {
                            let side = usize::from(rng.random_bool(0.50));
                            hold[side] = rng.random_range(0.48..0.96);
                            if rng.random_bool(0.16) {
                                hold[1 - side] = rng.random_range(0.24..0.65);
                            }
                        }
                        hold
                    },
                }),
                footwork: (version >= 400).then(|| Footwork::sample(drive, rng)),
                balance: (version >= 401).then(|| WalkingBalance::sample(rng)),
                pace_response: (version >= 402).then(|| PaceResponse::sample(drive, rng)),
            }),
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
            && self.carriage.is_none_or(|c| {
                (0.0..=0.18).contains(&c.hip_turn_rad)
                    && (0.0..=0.20).contains(&c.shoulder_turn_rad)
                    && (0.0..=0.028).contains(&c.weight_shift)
                    && (0.0..=1.).contains(&c.elbow_flexion)
                    && c.arm_asymmetry.abs() <= 0.25
                    && c.footwork.is_none_or(Footwork::valid)
                    && c.balance.is_none_or(WalkingBalance::valid)
                    && c.pace_response.is_none_or(PaceResponse::valid)
                    && c.response.is_none_or(|r| {
                        (0.0..=0.026).contains(&r.loading_drop)
                            && (0.035..=0.16).contains(&r.arm_lag_seconds)
                            && (0.0..=0.12).contains(&r.turn_lean)
                            && r.arm_hold.iter().all(|v| (0.0..=1.).contains(v))
                    })
            })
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
    offset: Vec3,
}
struct Bout {
    start_frame: usize,
    end_frame: usize,
    keys: std::ops::RangeInclusive<usize>,
    ramps: [f32; 2],
    plants: [Plant; 2],
    transfer: balance::Transfer,
    steps: Vec<Step>,
}
pub(in super::super) struct Walk {
    form: WalkingForm,
    // New steps use the source clock even when translation is negligible.
    frame_clock: bool,
    // Amount of phase warp needed to reach the sampled lift apex.
    lift_skew: f32,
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
        mut form: WalkingForm,
        h: &IndoorHuman,
        body: &HumanAssembly,
        version: u32,
    ) -> Self {
        let inverse = Quat::from_rotation_y(-h.yaw);
        let footwork = form.carriage.and_then(|c| c.footwork);
        let reach = footwork
            .filter(|_| {
                version >= crate::scene::procedural_indoor::humans::population::circulation::VERSION
            })
            .map(|style| rhythm::Reach::new(body, h.stature, take.step_m, style));
        let mut rhythm = rhythm::Rhythm::default();
        if reach.is_some() {
            // With more, shorter steps keep some time for the airborne shoe.
            form.contact_fraction *= 0.61;
            if let Some(f) = form.carriage.as_mut().and_then(|c| c.footwork.as_mut()) {
                f.heel_recovery *= 0.59;
            }
        }
        let shoe_yaws = footwork.map(|f| f.shoe_yaws(&body.local_joints));
        let soles = Sole::fit_pair(body, shoe_yaws);
        let shoe_turn = shoe_yaws.map(|v| v.map(Quat::from_rotation_y));
        let pair = shoe_turn
            .filter(|_| reach.is_some())
            .map(|yaw| clearance::Pair::fit(body, yaw, h.stature));
        let rest_width = |side: usize| body.local_joints[15 + 4 * side].x.abs().clamp(0.075, 0.155);
        let plant = |p: Vec2, y: f32, side: usize, width: f32| {
            let rotation = Quat::from_rotation_y(y - h.yaw);
            let lateral = [-1., 1.][side] * width.max(soles[side].medial_width + 0.009);
            Plant {
                position: inverse * (Vec3::new(p.x, 0., p.y) - h.position.with_y(0.))
                    + rotation * (Vec3::X * lateral),
                rotation: shoe_turn.map_or(rotation, |q| rotation * q[side]),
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
                transfer: balance::Transfer::default(),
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
                if let Some(reach) = reach {
                    rhythm.plan(&bout, take, form.step_variation, reach, &mut rng);
                } else {
                    // Previously authored takes use translation as their clock.
                    let count = (footwork.map_or_else(
                        || (total / take.step_m).ceil(),
                        |f| {
                            let speed = total * crate::human_motion::POSE_HZ
                                / (end_frame - start_frame) as f32;
                            (total / f.step_length(speed, take.step_m, h.stature)).round()
                        },
                    ) as usize)
                        .clamp(2, (end_frame - start_frame).max(2));
                    // Normalize after sampling so every bout lands precisely at
                    // its authored stop, including the final gathering step.
                    rhythm.clock.clear();
                    rhythm::beat_times(
                        &mut rhythm.clock,
                        count,
                        origin,
                        total,
                        form.step_variation,
                        0.79,
                        &mut rng,
                    );
                    rhythm.clock[count] = all[last].distance_m;
                    bout.snap_handoffs(take, &mut rhythm.clock);
                }
                let edges = &rhythm.clock;
                let count = edges.len() - 1;
                bout.steps.reserve(count);
                for k in 0..count {
                    let (p, y, _) = if reach.is_some() {
                        rhythm.plant(k)
                    } else {
                        let next = if k + 2 >= count {
                            all[last].distance_m
                        } else {
                            edges[k + 1] + 0.43 * (edges[k + 2] - edges[k + 1])
                        };
                        at(route, next, |v| v.distance_m)
                    };
                    let width = if k + 2 >= count {
                        rest_width(side)
                    } else {
                        let heading = Quat::from_rotation_y(y - h.yaw);
                        let turn = feet[side]
                            .rotation
                            .angle_between(shoe_turn.map_or(heading, |q| heading * q[side]));
                        0.5 * h.stature * form.track_fraction
                            + (if reach.is_some() { 0.048 } else { 0.028 }) * turn.min(1.)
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
                        offset: Vec3::ZERO,
                    });
                    feet[side] = landing;
                    side ^= 1;
                }
                if let Some(pair) = &pair {
                    pair.fit_steps(&mut bout.steps, &soles, take.step_m);
                }
            }
            bouts.push(bout);
            first = last;
        }
        // Match the supporting shoe on both sides of a stop or departure.
        if form.carriage.is_some_and(|c| c.balance.is_some()) {
            for i in 0..bouts.len() {
                if !bouts[i].steps.is_empty() {
                    continue;
                }
                let strength =
                    balance::Transfer::strength(bouts[i].end_frame - bouts[i].start_frame);
                let stance = |s: &Step| if s.side == 0 { strength } else { -strength };
                if i > 0 {
                    let weight = bouts[i - 1].steps.last().map_or(0., stance);
                    bouts[i].transfer.arrival = weight;
                    bouts[i - 1].transfer.departure = weight;
                }
                if i + 1 < bouts.len() {
                    let weight = bouts[i + 1].steps.first().map_or(0., stance);
                    bouts[i].transfer.departure = weight;
                    bouts[i + 1].transfer.arrival = weight;
                }
            }
        }
        // Fit a relaxed double-support height to this person's stagger and leg lengths.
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
            frame_clock: reach.is_some(),
            lift_skew: footwork.map_or(0., |f| {
                (0.5 - f.lift_peak) / (f.lift_peak * (1. - f.lift_peak))
            }),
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
            engagement: 0.,
            arm_swing: 0.,
            pause_gesture: 0.,
            transfer: self
                .form
                .carriage
                .and_then(|c| c.balance)
                .map_or(Vec2::ZERO, |b| {
                    let hz = crate::human_motion::POSE_HZ;
                    bout.transfer.sample(
                        b,
                        bout.steps.is_empty(),
                        (frame - bout.start_frame) as f32 / hz,
                        (bout.end_frame - frame) as f32 / hz,
                        take.phase,
                    )
                }),
        };
        if bout.steps.is_empty() {
            g.feet = std::array::from_fn(|i| bout.plants[i].foot(&self.soles[i], 0., 0.));
            g.pause_gesture = (PI * (frame - bout.start_frame) as f32
                / (bout.end_frame - bout.start_frame) as f32)
                .sin()
                .powi(2);
            return g;
        }
        let d = if self.frame_clock { frame as f32 } else { d };
        let count = bout.steps.len();
        let k = bout.steps.partition_point(|s| s.end <= d).min(count - 1);
        let step = &bout.steps[k];
        let f = ((d - step.start) / (step.end - step.start).max(f32::EPSILON)).clamp(0., 1.);
        let i = step.side;
        g.feet[1 - i] = step.feet[1 - i].foot(&self.soles[1 - i], 0., 0.);
        let support = self.form.contact_fraction;
        let swing = ((f - support) / (1. - 2. * support)).clamp(0., 1.);
        let mut blend = if self.frame_clock {
            rhythm::swing(swing)
        } else {
            smooth(swing)
        };
        let mut lift_phase = swing;
        if let Some(f) = self.form.carriage.and_then(|c| c.footwork) {
            // Fold the heel behind the knee before sending the foot forward.
            // Both position and velocity still meet the planted contacts.
            let lobe = swing * (1. - swing);
            blend -= f.heel_recovery * 16. * lobe * lobe;
            lift_phase += self.lift_skew * lobe;
        }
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
        let lift = (PI * lift_phase).sin().powi(2)
            * h.stature
            * self.form.clearance_fraction
            * step.excursion;
        g.feet[i] = plant.foot(&self.soles[i], pitch, lift);
        if let Some(carriage) = self.form.carriage {
            // Pass around the stance ankle on the airborne part of the
            // stride. The offset and its derivative vanish at both contacts.
            let outward = [-1., 1.][i] * lift * (0.12 + 4. * carriage.weight_shift);
            g.feet[i].0 += plant.rotation * (Vec3::X * outward);
        }
        if self.frame_clock {
            let t = blend.clamp(0., 1.);
            let w = 4. * t * (1. - t);
            g.feet[i].0 += step.offset * (w + 0.62 * w * (1. - w));
        }
        g.phase = (i as f32 + f) * PI;
        let envelope = (k as f32 + f).min((count - k) as f32 - f).clamp(0., 1.);
        let foot_lead = (g.yaw.inverse() * (g.feet[0].0 - g.feet[1].0)).z / take.step_m;
        g.engagement = smooth(envelope);
        g.arm_swing = (0.72 * foot_lead.clamp(-1.15, 1.15) + 0.28 * g.phase.cos())
            * g.engagement
            * self.form.arm_swing_scale;
        g
    }
}
