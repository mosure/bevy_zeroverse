//! Contact-driven pelvic motion and counter-rotation above the waist. A
//! gesturing hand shares the same arm solve as the swing it interrupts.
use super::*;
mod weight;

impl Rig<'_> {
    pub(in super::super) fn walk_clip(
        &self,
        take: &Take,
        walk: &gait::Walk,
        form: WalkingCarriage,
        h: &IndoorHuman,
        frames: usize,
        version: u32,
    ) -> Clip {
        let room = (version
            >= crate::scene::procedural_indoor::humans::population::circulation::VERSION)
            .then_some(SwingRoom(h.stature / 1.75 * (1. + 0.32 * (h.build - 1.))));
        let j = self.joints;
        let stature = h.stature;
        let rest_chest = cranial_rotation(j, 0.);
        let inverse_head = self.head.inverse();
        let neck = j[4] - self.head * Vec3::Y * (0.055 * stature / 1.75);
        let forearms = [5, 9].map(|k| (j[k + 2] - j[k + 1]).normalize_or(Vec3::NEG_Y));
        let arms = [5, 9].map(|k| ArmPlane::fit(j, k));
        let free_arms = form.pace_response.map(|s| {
            std::array::from_fn::<_, 2, _>(|i| {
                let k = 5 + 4 * i;
                gait::FittedSwing::new(s, i, self.lengths[k], self.lengths[k + 1], form)
            })
        });
        // A still pose can have flexed wrists or hands turned toward a desk.
        // Relax each wrist toward its own forearm before applying swing or greeting.
        let neutral = [0, 1].map(|i| {
            let k = 5 + i * 4;
            Quat::IDENTITY.slerp(direction(j[k + 3] - j[k + 2], forearms[i]), 0.78)
        });
        let (rest_yaw, rest_pitch, rest_roll) =
            (walk.chest_turn * self.head).to_euler(EulerRot::YXZ);
        let sightline = take
            .gestures
            .as_ref()
            .map_or(Vec2::ZERO, |g| g.gaze_yaw_pitch);
        let mut clip = Vec::with_capacity(frames);
        let hz = crate::human_motion::POSE_HZ;
        let arm_follow = form
            .response
            .map_or(1., |r| 1. - (-1. / (hz * r.arm_lag_seconds)).exp());
        let mut pendulum = 0.;
        let mut bank = 0.;
        let mut last_heading = None;
        let mut previous_root = None;
        let mut pace = 0.;
        let mut acceleration = 0.;
        let finger_expression = take.gestures.as_ref().and_then(|g| g.finger_expression);
        let passing = take.gestures.as_ref().and_then(|g| {
            let target = g.passing_greeting.as_ref()?;
            Some((target, g.strokes.get(target.stroke)?))
        });
        let mut support_track: Vec<_> = (0..frames)
            .map(|index| {
                self.support(
                    walk.sample(take, h, index),
                    form,
                    stature,
                    walk.rest_pelvis_y,
                )
            })
            .collect();
        if room.is_some() {
            weight::settle(&mut support_track, stature);
        }
        for (index, stance) in support_track.into_iter().enumerate() {
            let weight::Support {
                gait: g,
                load: support,
                hip,
                pelvis,
                ..
            } = stance;
            let pace_pitch = if let Some(response) = form.pace_response {
                // Measure translation on the actual eased route. A brief change
                // in speed takes a few source keys to reach the swinging arms.
                let speed = g.root.distance(previous_root.unwrap_or(g.root)) * hz / stature;
                let change = ((speed - 0.13) / 0.77).clamp(0., 1.) - pace;
                acceleration += 0.35 * (change - acceleration);
                pace += 0.28 * change;
                previous_root = Some(g.root);
                -response.lean_rad * (0.45 * pace + 1.1 * acceleration)
            } else {
                0.
            };
            let t = index as f32 / crate::human_motion::POSE_HZ;
            let lead = g.arm_swing;
            let drive = lead + 0.17 * support;
            let swing_drive = if let Some(response) = form.response {
                // The hand continues its arc briefly as the hips reverse.
                pendulum += arm_follow * (drive - pendulum);
                let delta = last_heading.unwrap_or(g.yaw).inverse() * g.yaw;
                let yaw_rate = (2. * delta.y.atan2(delta.w) + PI).rem_euclid(TAU) - PI;
                let target = (yaw_rate * hz * response.turn_lean).clamp(-0.115, 0.115);
                bank += 0.25 * (g.engagement * target - bank);
                last_heading = Some(g.yaw);
                pendulum
            } else {
                drive
            };
            let turn_ahead = form
                .balance
                .map_or(0., |b| b.turn_anticipation * g.gaze_yaw * g.engagement);
            let gait_lean =
                -(0.012 + 0.045 * form.elbow_flexion) * g.engagement - 0.073 * g.transfer.y;
            let hips = around(hip, j[0], pelvis);
            let (peer_angles, attention_weight) = passing.map_or((Vec2::ZERO, 0.), |(peer, s)| {
                peer.attention(s, t, hips.transform_point3(j[4]), g.yaw)
            });
            let upper = g.yaw
                * Quat::from_euler(
                    EulerRot::YXZ,
                    -form.shoulder_turn_rad * lead
                        + turn_ahead
                        + 0.19 * attention_weight * peer_angles.x,
                    gait_lean + pace_pitch,
                    -0.029 * support + bank,
                )
                * walk.chest_turn;
            let waist = hips.transform_point3(j[1]);
            let chest = around(upper, j[1], waist);
            let mut frame = Frame {
                face: None,
                fingers: Default::default(),
                bones: [chest; 21],
                joints: *j,
                head: self.head,
            };
            frame.bones[0] = hips;
            frame.bones[1] = around(hip.slerp(upper, 0.5), j[1], waist);
            frame.joints[0] = pelvis;
            frame.joints[1] = waist;
            for k in [2, 3, 5, 9] {
                frame.joints[k] = chest.transform_point3(j[k]);
            }
            let phrase = take
                .gestures
                .as_ref()
                .and_then(|g| g.at(t))
                .map(|(s, u)| (s, u, s.flourish(u)));
            let glance = phrase
                .filter(|(s, _, _)| s.kind != StrokeKind::HandStretch)
                .map_or(Vec2::ZERO, |(s, u, _)| {
                    let sign = if s.right_lead { -1. } else { 1. };
                    Vec2::new(sign * (0.12 + 0.50 * sightline.x.abs()), sightline.y)
                        * gesture::smooth(u, 0., 0.20)
                        * (1. - gesture::smooth(u, 0.68, 0.98))
                });
            // Keep the horizon relatively stable while the rib cage rolls. The
            // look-ahead through corners still comes from the authored route.
            let attention = take.phase + t * take.frequency_hz * TAU;
            let route_gaze = Vec2::new(
                (rest_yaw.clamp(-0.30, 0.30) + g.gaze_yaw + glance.x + 0.10 * attention.sin())
                    .clamp(-0.9, 0.9),
                rest_pitch.clamp(-0.20, 0.18)
                    + glance.y
                    + 0.022 * (2. * support * support - g.engagement)
                    + 0.031 * (0.73 * attention).cos(),
            );
            let gaze = if attention_weight > 0. {
                route_gaze.lerp(peer_angles, attention_weight)
            } else {
                route_gaze
            };
            let orient = |frame: &mut Frame, gaze: Vec2| {
                frame.head = g.yaw
                    * Quat::from_euler(
                        EulerRot::YXZ,
                        gaze.x,
                        gaze.y,
                        rest_roll.clamp(-0.12, 0.12) - 0.012 * support,
                    );
                frame.bones[4] = around(
                    frame.head * inverse_head,
                    neck,
                    chest.transform_point3(neck),
                );
                frame.joints[4] = frame.bones[4].transform_point3(j[4]);
            };
            orient(&mut frame, gaze);
            let chest_axes = upper * rest_chest;
            for (i, (foot, rot)) in g.feet.into_iter().enumerate() {
                let sign = if i == 0 { -1. } else { 1. };
                let k = 13 + 4 * i;
                limb(
                    &mut frame,
                    self,
                    k,
                    Limb {
                        root: hips.transform_point3(j[k]),
                        target: foot,
                        pole: g.yaw * Vec3::new(0.07 * sign, 0., -1.),
                        basis: g.yaw,
                        end: rot,
                    },
                );

                let k = 5 + 4 * i;
                let shoulder = frame.joints[k];
                let span = self.lengths[k] + self.lengths[k + 1];
                let swing = -sign * swing_drive * (1. + sign * form.arm_asymmetry);
                let flex = form.elbow_flexion;
                let (mut offset, mut pole) = if let Some(swings) = &free_arms {
                    swings[i].pose(swing, pace)
                } else {
                    let mut offset = Vec3::new(
                        sign * (0.09 + 0.055 * swing.abs() + 0.035 * flex),
                        -0.90 + 0.13 * flex + 0.14 * swing.max(0.).powi(2),
                        -0.10 - 0.20 * flex - (0.29 + 0.11 * flex) * swing,
                    );
                    if let Some(response) = form.response {
                        offset = offset.lerp(
                            Vec3::new(
                                sign * (0.13 + 0.03 * flex),
                                -0.47 - 0.06 * swing,
                                -0.41 - 0.10 * flex - 0.07 * swing,
                            ),
                            response.arm_hold[i],
                        );
                    }
                    (offset, Vec3::new(sign * (0.24 + 0.14 * flex), -0.52, 0.83))
                };
                let mut turn = sign * (0.08 * swing + 0.06 * flex);
                if let Some(response) = form.response {
                    turn += sign * 0.23 * response.arm_hold[i];
                }
                // The forearm finishes a swing after the shoulder reverses.
                // A raised gesturing hand gradually takes over wrist orientation.
                let mut follow = form
                    .balance
                    .map_or(0., |b| b.wrist_inertia * sign * (drive - swing_drive));
                if form.balance.is_some() && free_arms.is_none() {
                    offset.y += 0.050 * swing + 0.11 * follow;
                    offset.z += 0.16 * follow;
                }
                let mut wrist_flex = sign * 0.09 * support;
                // In a relaxed swing the elbow trails the hand. As the
                // person greets or indicates, lower and open that elbow.
                let mut digit_weight = 0.;
                if let Some((s, u, flourish)) = phrase {
                    // Take over the arm gradually, starting before the swing
                    // reverses. Give short reaches enough lift to see the fingers.
                    let hand = if s.kind == StrokeKind::HandStretch {
                        let raised = u + 0.12 * (1. - u / s.peak_fraction).max(0.);
                        s.hand(i, raised, 0.82 + 0.18 * take.amplitude, flourish)
                    } else {
                        s.hand(i, u, take.amplitude, flourish)
                    };
                    digit_weight = hand.weight;
                    follow *= 1. - hand.weight;
                    let target = if attention_weight > 0. && i == usize::from(s.right_lead) {
                        Quat::from_rotation_y(0.30 * attention_weight * peer_angles.x) * hand.offset
                    } else {
                        hand.offset
                    };
                    offset = offset.lerp(target, hand.weight);
                    // Pass in front of the ribs while raising the hand.
                    // Interpolating straight from a backswing to a greeting
                    // can fold the wrist almost onto the shoulder.
                    let arc = if matches!(s.kind, StrokeKind::Greeting | StrokeKind::RaiseHand) {
                        0.37
                    } else if s.wave_arc.is_some()
                        || matches!(s.kind, StrokeKind::Count | StrokeKind::Beckon)
                    {
                        0.27
                    } else {
                        0.09
                    };
                    offset.z -= arc * (4. * hand.weight * (1. - hand.weight));
                    turn = turn * (1. - hand.weight) + hand.turn;
                    wrist_flex = wrist_flex * (1. - hand.weight) + hand.flex;
                    pole = pole.lerp(Vec3::new(sign * 0.72, -0.92, 0.06), hand.weight);
                }
                let end = Quat::from_axis_angle(forearms[i], turn)
                    * Quat::from_axis_angle(rest_chest * Vec3::Z, wrist_flex)
                    * neutral[i];
                let end = if form.balance.is_some() {
                    Quat::from_axis_angle(rest_chest * Vec3::X, follow) * end
                } else {
                    end
                };
                let target = shoulder
                    + chest_axes
                        * (span
                            * offset.clamp_length_max(if free_arms.is_some() {
                                0.998
                            } else {
                                0.96
                            }));
                let target = if let Some(sw) = room {
                    sw.correct(
                        shoulder,
                        target,
                        pelvis,
                        hip,
                        sign,
                        frame.joints[14 + 4 * i],
                    )
                } else {
                    target
                };
                fit_limb(
                    &mut frame,
                    self,
                    k,
                    Limb {
                        root: shoulder,
                        target,
                        pole: chest_axes * pole,
                        basis: upper,
                        end,
                    },
                    Some(&arms[i]),
                );
                if let Some((s, u, _)) = phrase {
                    s.finish_hand(&mut frame, self, i, u, digit_weight, finger_expression);
                }
            }
            if let Some((s, u, _)) = phrase.filter(|(s, _, _)| s.kind == StrokeKind::HandStretch) {
                // The fitted hand can be well below an average arm's target.
                // Aim once the wrist rises and return to the route before it drops.
                let wrist = 7 + usize::from(s.right_lead) * 4;
                let palm = frame.joints[wrist].midpoint(frame.joints[wrist + 1]);
                let d = g.yaw.inverse() * (palm - frame.joints[4]);
                let aim = Vec2::new(
                    (-d.x).atan2((-d.z).max(0.15)).clamp(-0.78, 0.78),
                    d.y.atan2(d.xz().length()).clamp(-0.56, 0.08),
                );
                let focus = gesture::smooth(u, 0.10, 0.45) * (1. - gesture::smooth(u, 0.55, 0.89));
                orient(
                    &mut frame,
                    gaze.lerp(aim, focus * (0.96 - 0.28 * g.gaze_yaw.abs())),
                );
            }
            clip.push(frame);
        }
        Clip(clip)
    }
}

// Keep the low part of an arm swing clear of the hip and the moving
// thigh. Work in pelvic coordinates so a turning chest cannot take the
// palm through the leg. Change the arm's bearing without changing reach,
// elbow bend or its phase relative to the opposite foot.
#[derive(Clone, Copy)]
struct SwingRoom(f32);
impl SwingRoom {
    fn correct(
        self,
        shoulder: Vec3,
        target: Vec3,
        pelvis: Vec3,
        hip: Quat,
        sign: f32,
        knee: Vec3,
    ) -> Vec3 {
        let width = self.0;
        let inverse = hip.inverse();
        let across = inverse * (target - pelvis) / width;
        // All distances are metres on a nominal 1.75 m body. Only a low
        // swing close to the thigh needs adjusting. Leave high waves alone.
        const SIDE: f32 = 0.314;
        const MAX_EXTRA: f32 = 0.11;
        const LIFT: f32 = 0.34;
        if across.y >= LIFT || sign * across.x >= SIDE + MAX_EXTRA {
            return target;
        }
        // The planted foot can take the thigh out to the side as the
        // walker turns. Make space only alongside that section of the leg.
        let knee = inverse * (knee - pelvis) / width;
        let beside = 1. - gesture::smooth((knee.z * 0.56 - across.z).abs(), 0.10, 0.33);
        let extra = ((sign * knee.x - 0.164) * 0.625).clamp(0., MAX_EXTRA);
        // Let the hand swing back in past the hip sooner than it can
        // cross the front of an advancing knee.
        let over = if across.z > 0. { 0.216 } else { 0.346 };
        let incline = gesture::smooth(across.z.abs(), 0.105, over);
        let space = SIDE + extra * beside - 0.08 * incline - sign * across.x;
        if space <= 0. {
            return target;
        }
        let delta = space * gesture::smooth(LIFT - across.y, 0., 0.18);
        let mut arm = inverse * (target - shoulder);
        if arm.y >= 0. {
            return target;
        }
        let r = arm.xy().length_squared();
        let x = arm.x + sign * width * delta;
        arm.x = if x * x > r { sign * r.sqrt() } else { x };
        arm.y = -(r - arm.x * arm.x).max(0.).sqrt();
        shoulder + hip * arm
    }
}
