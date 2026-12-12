//! Fit an unloaded reach to a spot beside the shoe. The other arm balances
//! the descent. Both shoes keep their fitted translations and rotations.
use super::*;
use crate::scene::procedural_indoor::humans::{
    activity::pose::align_segments, rig::cranial_rotation,
};

mod clearance;

fn ease(x: f32) -> f32 {
    let u = x.clamp(0., 1.);
    u * u * (3. - 2. * u)
}

/// Closest points of the short fitted forearm and thigh segments.
fn closest_segments(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> (Vec3, Vec3) {
    let (u, v, w) = (b - a, d - c, a - c);
    let (uu, uv, vv) = (u.length_squared(), u.dot(v), v.length_squared());
    let (uw, vw) = (u.dot(w), v.dot(w));
    let det = uu * vv - uv * uv;
    let s = if det > 1e-10 {
        ((uv * vw - vv * uw) / det).clamp(0., 1.)
    } else {
        0.
    };
    let t = ((uv * s + vw) / vv).clamp(0., 1.);
    let s = ((uv * t - uw) / uu).clamp(0., 1.);
    (a + u * s, c + v * t)
}

struct Stance {
    right: Vec3,
    forward: Vec3,
    chest: Quat,
    rest_head: Quat,
    knee_poles: [Vec3; 2],
    feet: [Vec3; 2],
    stature: f32,
    clearance: clearance::Clearance,
}

struct FittedReach {
    lead: usize,
    goal: Vec3,
    finger: Vec3,
    hip_shift: Vec3,
    angles: Vec3,
    balance: f32,
}

impl Stance {
    fn fit(rig: &Rig, person: &IndoorHuman, body: &HumanAssembly, floor: bool) -> Self {
        let stature = person.stature;
        let j = rig.joints;
        let right = (j[9] - j[5]).with_y(0.).normalize_or(Vec3::X);
        let forward = Vec3::Y.cross(right);
        let knee_poles = [13, 17].map(|k| {
            let axis = (j[k + 2] - j[k]).normalize_or(Vec3::NEG_Y);
            (j[k + 1] - j[k])
                .reject_from_normalized(axis)
                .normalize_or(forward)
        });
        // A narrow still pose is a poor base for folding the hips. Set a
        // stable stance for the whole clip, retaining the fitted foot stagger
        // and sole rotations. Scene admission checks this footprint as well.
        let ankle_span = (j[19] - j[15]).dot(right);
        let ready_width = if floor { 0.26 } else { 0.15 } * stature;
        let widen = (0.5 * (ready_width - ankle_span)).clamp(0., 0.11 * stature);
        let feet = [j[15] - widen * right, j[19] + widen * right];
        let chest = cranial_rotation(j, 0.);
        let (yaw, pitch, roll) = (chest.inverse() * rig.head).to_euler(EulerRot::YXZ);
        Self {
            right,
            forward,
            chest,
            rest_head: chest
                * Quat::from_euler(
                    EulerRot::YXZ,
                    yaw.clamp(-0.58, 0.58),
                    pitch.clamp(-0.23, 0.16),
                    roll.clamp(-0.14, 0.14),
                ),
            knee_poles,
            feet,
            stature,
            clearance: clearance::Clearance::fit(body, j, chest, person),
        }
    }

    fn rotation(&self, angles: Vec3, load: f32) -> Quat {
        Quat::from_rotation_y(angles.y * load)
            * Quat::from_axis_angle(self.right, angles.x * load)
            * Quat::from_axis_angle(-self.forward, angles.z * load)
    }

    fn reach(&self, rig: &Rig, take: &Take, e: &Lowering) -> FittedReach {
        let j = rig.joints;
        let lead = usize::from(e.right_hand);
        let side = if e.right_hand { 1. } else { -1. };
        let hip = 13 + lead * 4;
        let shoulder = 5 + lead * 4;
        let outward = side * self.right;
        let leg_height = j[0].y - 0.5 * (j[15].y + j[19].y);
        let mut goal = j[hip + 3]
            + (self.feet[lead] - j[hip + 2])
            + self.stature
                * ((e.forward_fraction
                    + if take.action == Action::FloorReach {
                        0.085
                    } else {
                        0.
                    })
                    * self.forward
                    + e.outward_fraction * outward);
        // Wide or staggered feet must not send the reaching hand through the
        // shin. Measure outward from the fitted leg as well as from the shoe.
        let outer_leg = j[hip..hip + 3]
            .iter()
            .map(|p| p.dot(outward))
            .fold(f32::NEG_INFINITY, f32::max);
        goal += outward * (outer_leg + 0.072 * self.stature - goal.dot(outward)).max(0.);
        goal.y = self.stature * e.height_fraction;
        let finger = (0.12 * outward + 0.28 * self.forward - Vec3::Y).normalize();
        // The exported hand landmark is at the knuckles. Extended fingers
        // project farther; curled hands can safely get closer with the wrist.
        goal.y = goal
            .y
            .max(rig.hand_radii[lead] + 0.004 + finger.y * rig.lengths[shoulder + 2]);
        let floor = take.action == Action::FloorReach;
        let pitch = if floor {
            1.40 - 0.65 * e.knee_share
        } else {
            1.06 - 0.53 * e.knee_share
        };
        let angles = Vec3::new(
            -pitch,
            -side * (0.08 + 0.14 * e.counterbalance),
            -side * 0.07,
        );
        let transfer = 0.18 * (j[hip + 2] - j[0]).dot(self.right) * self.right;
        let flex = if floor {
            0.24 + 0.29 * e.knee_share
        } else {
            0.10 + 0.26 * e.knee_share
        };
        let wrist = goal - finger * rig.lengths[shoulder + 2];
        let span = 0.955 * (rig.lengths[shoulder] + rig.lengths[shoulder + 1]);
        let mut best = (f32::INFINITY, -0.07 * leg_height * Vec3::Y, angles * 0.28);
        // Start with the sampled posture. A short-armed actor can shift the
        // hips back and hinge farther to reach around the knees without
        // compressing the thighs into the rib cage.
        for (extra_pitch, extra_back, side_bend, counter_shift) in [
            (0., 0., 0., 0.),
            (0.20, 0.07, 0., 0.),
            (0.32, 0.02, 0.20, 0.),
            (0.34, -0.09, 0.30, 0.),
            (0.05, -0.08, 0.42, 0.),
            (-0.42, 0.09, 0.12, 0.),
            (-0.78, 0.07, 0.18, 0.),
            (-1.05, 0.10, 0.05, 0.),
            (0.20, 0.24, 0.32, 0.),
            // For a low target, transfer weight onto the opposite planted
            // foot so the lead shoulder can pass beside the bent thigh.
            (0.08, 0.04, 0.38, 0.13),
            (0.22, 0.11, 0.48, 0.22),
            (-0.22, 0.10, 0.53, 0.17),
            (0.05, 0.22, 0.58, 0.24),
        ] {
            if counter_shift > 0. && !floor {
                continue;
            }
            let mut turn = angles;
            turn.x = (turn.x - extra_pitch).clamp(-1.48, -0.14);
            turn.z -= side * side_bend;
            let mut shift = transfer + (0.18 * side_bend - counter_shift) * leg_height * outward
                - (0.095 + 0.12 * (1. - e.knee_share) + extra_back) * leg_height * self.forward;
            let shoulder_offset = self.rotation(turn, 1.) * (j[shoulder] - j[0]);
            if counter_shift > 0. {
                // Keep the shoulder over the leading foot as the hips transfer
                // onto the opposite foot. Bound the shift by the wearer's leg length.
                let to_hand = (wrist - (j[0] + shift + shoulder_offset)).with_y(0.);
                shift += to_hand.clamp_length_max(0.26 * leg_height) * 0.78;
            }
            let peak = j[0] + shift + shoulder_offset;
            let rise = (span * span - wrist.xz().distance_squared(peak.xz()))
                .max(0.)
                .sqrt();
            let drop = (peak.y - wrist.y - rise).max(leg_height * flex);
            shift.y = -drop.clamp(0., 0.74 * leg_height);
            let Some(depth) = self.fitted_depth(rig, turn, shift) else {
                continue;
            };
            shift.y = depth;
            let candidate = FittedReach {
                lead,
                goal,
                finger,
                hip_shift: shift,
                angles: turn,
                balance: e.counterbalance,
            };
            // Include the actual elbow and knee constraints when comparing
            // feasible stances. Shoulder-to-target distance alone can select
            // a nominally reachable hand position inside the bent knee.
            let achieved = self.frame(rig, &candidate, 1., 1.).joints[shoulder + 3];
            let miss = achieved.distance(goal);
            let score = miss + 0.018 * (extra_pitch.abs() + side_bend) * self.stature;
            if score < best.0 {
                best = (score, shift, turn);
            }
            if miss < 0.012 * self.stature {
                break;
            }
        }
        let (_, hip_shift, angles) = best;
        FittedReach {
            lead,
            goal,
            finger,
            hip_shift,
            angles,
            balance: e.counterbalance,
        }
    }

    fn pelvis(&self, rig: &Rig, shift: Vec3, turn: Quat) -> Vec3 {
        let j = rig.joints;
        let mut root = j[0] + shift;
        for k in [13, 17] {
            let hip = root + turn * (j[k] - j[0]);
            let ankle = self.feet[(k - 13) / 4];
            let length = rig.lengths[k] + rig.lengths[k + 1] - 0.00015;
            let rise = (length * length - hip.xz().distance_squared(ankle.xz()))
                .max(0.)
                .sqrt();
            root.y -= (hip.y - ankle.y - rise).max(0.);
        }
        root
    }

    fn fitted_depth(&self, rig: &Rig, angles: Vec3, shift: Vec3) -> Option<f32> {
        let j = rig.joints;
        let checkpoints = [0.40, 0.62, 0.82, 1.].map(|load| {
            (
                load,
                self.rotation(angles, 0.70 * load),
                (self.rotation(angles, load) * self.chest).inverse(),
            )
        });
        let clears = |y: f32| {
            checkpoints.iter().all(|&(load, pelvis, into_chest)| {
                let root = self.pelvis(rig, shift.with_y(y) * load, pelvis);
                (0..2).all(|i| {
                    let k = 13 + 4 * i;
                    let hip = root + pelvis * (j[k] - j[0]);
                    let knee = self.knee(rig, i, hip, load);
                    let thigh = knee - hip;
                    let shin = self.feet[i] - knee;
                    if (-thigh).dot(shin) > 0.83 * rig.lengths[k] * rig.lengths[k + 1] {
                        return false;
                    }
                    let femur = into_chest * direction(j[k + 1] - j[k], thigh);
                    self.clearance.clears(
                        i,
                        into_chest * (hip - root),
                        into_chest * (knee - root),
                        femur,
                    )
                })
            })
        };
        if clears(shift.y) {
            return Some(shift.y);
        }
        if !clears(0.) {
            return None;
        }
        let (mut low, mut high) = (shift.y, 0.);
        for _ in 0..7 {
            let mid = 0.5 * (low + high);
            if clears(mid) {
                high = mid;
            } else {
                low = mid;
            }
        }
        Some(high)
    }

    fn knee(&self, rig: &Rig, i: usize, hip: Vec3, load: f32) -> Vec3 {
        let k = 13 + 4 * i;
        let outward = if i == 0 { -self.right } else { self.right };
        let pole = self.knee_poles[i].lerp(self.forward + 0.94 * outward, ease(1.55 * load));
        let ankle = self.feet[i];
        let knee = poses::two_bone(hip, ankle, pole, rig.lengths[k], rig.lengths[k + 1]).0;
        let limit = 0.073 * self.stature;
        if (knee - ankle).dot(outward) <= limit {
            return knee;
        }
        // Swivel the knee on the two-link solution circle. Its shank tracks
        // the foot without shortening the femur or straightening the squat.
        let axis = (ankle - hip).normalize();
        let center = hip + axis * (knee - hip).dot(axis);
        let across = outward.reject_from_normalized(axis);
        let projected = across.length();
        if projected < 1e-4 {
            return knee;
        }
        let n = across / projected;
        let v = knee - center;
        let l = v.length();
        let x = ((limit - (center - ankle).dot(outward)) / projected).clamp(-l, l);
        center
            + x * n
            + v.reject_from_normalized(n).normalize_or(self.forward)
                * (l * l - x * x).max(0.).sqrt()
    }

    fn frame(&self, rig: &Rig, reach: &FittedReach, load: f32, attention: f32) -> Frame {
        let j = rig.joints;
        let turn = self.rotation(reach.angles, load);
        // The pelvis tips into a hip hinge. Its two hip sockets carry the
        // thighs, while the upper spine and shoulder girdle follow the chest.
        let pelvis_turn = self.rotation(reach.angles, load * 0.70);
        let root = self.pelvis(rig, reach.hip_shift * load, pelvis_turn);
        let torso = around(turn, j[0], root);
        let mut f = Frame {
            joints: *j,
            face: None,
            fingers: Default::default(),
            bones: [Mat4::IDENTITY; 21],
            head: turn * self.rest_head,
        };
        f.joints[0] = root;
        f.bones[0] = around(pelvis_turn, j[0], f.joints[0]);
        for (i, &point) in j.iter().enumerate().take(13).skip(1) {
            f.joints[i] = torso.transform_point3(point);
            f.bones[i] = torso;
        }
        for i in 0..2 {
            let k = 13 + 4 * i;
            let hip = f.bones[0].transform_point3(j[k]);
            f.joints[k] = hip;
            f.joints[k + 1] = self.knee(rig, i, hip, load);
            let foot_shift = self.feet[i] - j[k + 2];
            f.joints[k + 2] = self.feet[i];
            f.joints[k + 3] = j[k + 3] + foot_shift;
            f.bones[k + 2] = Mat4::from_translation(foot_shift);
            f.bones[k + 3] = f.bones[k + 2];
            align_segments(&mut f, j, k);
        }
        for i in 0..2 {
            let side = if i == 0 { -1. } else { 1. };
            let outward = self.right * side;
            let k = 5 + 4 * i;
            let shoulder = f.joints[k];
            let span = rig.lengths[k] + rig.lengths[k + 1];
            let neutral =
                shoulder + span * (0.095 * outward - 0.94 * Vec3::Y + 0.15 * self.forward);
            let goal = if i == reach.lead {
                reach.goal - reach.finger * rig.lengths[k + 2]
            } else {
                shoulder
                    + span
                        * ((0.15 + 0.18 * reach.balance) * outward
                            - (0.64 - 0.12 * reach.balance) * Vec3::Y
                            + (0.46 + 0.20 * reach.balance) * self.forward)
            };
            let mut target =
                neutral.lerp(goal, load) + outward * (0.18 * self.stature * load * (1. - load));
            target = shoulder + (target - shoulder).clamp_length_max(span - 0.0002);
            target.y = target.y.max(rig.hand_radii[i] + 0.004);
            // An inside or forward path can already clear both knees. Only
            // displace the hand when its actual palm segment enters a knee.
            for knee in [f.joints[14], f.joints[18]] {
                let palm = if i == reach.lead {
                    reach.finger
                } else {
                    Vec3::NEG_Y
                } * rig.lengths[k + 2];
                let u = ((knee - target).dot(palm) / palm.length_squared()).clamp(0., 1.);
                let d = target + u * palm - knee;
                let gap = 0.091 * self.stature;
                if d.length_squared() >= gap * gap {
                    continue;
                }
                // Deflection tends to zero at the edge of the knee on either
                // side. A fixed escape direction can snap a hand across it.
                let horizontal = d.with_y(0.);
                let away = horizontal.normalize_or((self.forward + 0.5 * outward).normalize());
                let shift = (gap.mul_add(gap, -d.y * d.y).max(0.)).sqrt() - horizontal.length();
                let delta = target - shoulder;
                let lateral = (delta.dot(away) + shift).min(0.97 * span);
                let available = ((span - 0.0002).powi(2) - lateral * lateral).max(0.).sqrt();
                target = shoulder
                    + lateral * away
                    + delta
                        .reject_from_normalized(away)
                        .clamp_length_max(available);
            }
            let mut pole = outward * 0.56 - 0.20 * Vec3::Y - 0.73 * self.forward;
            let solve =
                |at, pole| poses::two_bone(shoulder, at, pole, rig.lengths[k], rig.lengths[k + 1]);
            let (mut elbow, mut wrist) = solve(target, pole);
            // When an entire forearm crosses a thigh, moving just the palm
            // clear of the knee leaves the sleeve inside the leg. Steer both
            // ends around the same outside face of the bent leg.
            let thigh = 13 + 4 * i;
            let hip = f.joints[thigh];
            let knee = f.joints[thigh + 1];
            let away = (0.90 * outward + 0.42 * self.forward).normalize();
            let clearance = 0.081 * self.stature;
            let mut elbow_weight = 0.;
            for _ in 0..3 {
                let (arm, leg) = closest_segments(elbow, wrist, hip.lerp(knee, 0.16), knee);
                let d = arm - leg;
                let w = ease((1.45 * clearance - d.length()) / (0.7 * clearance));
                if w == 0. {
                    break;
                }
                let push = w * (clearance - d.dot(away)).max(0.);
                if push < 0.0005 {
                    break;
                }
                let moved = wrist + away * (1.05 * push);
                target = shoulder + (moved - shoulder).clamp_length_max(span - 0.0002);
                elbow_weight = (elbow_weight + w).min(1.);
                pole = pole.lerp(
                    0.94 * outward + 0.26 * self.forward - 0.12 * Vec3::Y,
                    elbow_weight,
                );
                (elbow, wrist) = solve(target, pole);
            }
            f.joints[k + 1] = elbow;
            f.joints[k + 2] = wrist;
            // Transport the fitted sleeve with the chest first, then bend the
            // elbow relative to the upper arm. Independent world-space arcs
            // can twist the two sides of a bent sleeve in opposite directions.
            let upper = direction(turn * (j[k + 1] - j[k]), elbow - shoulder) * turn;
            let lower = direction(upper * (j[k + 2] - j[k + 1]), wrist - elbow) * upper;
            f.bones[k] = around(upper, j[k], shoulder);
            f.bones[k + 1] = around(lower, j[k + 1], elbow);
            let forearm = (wrist - elbow).normalize_or(Vec3::NEG_Y);
            let hand = if i == reach.lead {
                forearm.lerp(reach.finger, load).normalize_or(forearm)
            } else {
                forearm
            };
            let inherited = f.bones[k + 1];
            let bind_fingers = inherited.transform_vector3(j[k + 3] - j[k + 2]);
            f.bones[k + 2] = around(direction(bind_fingers, hand), wrist, wrist) * inherited;
            f.joints[k + 3] = wrist + hand * rig.lengths[k + 2];
        }
        let base = turn * self.chest;
        // The eyes can look farther down than the skull. Keep the neck in
        // line with the rib cage as the hand comes back beside the shoe.
        let hand = f.joints[8 + 4 * reach.lead];
        let mut sightline =
            reach.goal.lerp(hand, load) + 0.045 * self.stature * self.forward - f.joints[4];
        sightline.y = sightline.y.max(-3.05 * sightline.xz().length());
        let d = base.inverse() * sightline;
        let yaw = (-d.x).atan2(-d.z).clamp(-0.63, 0.63);
        let pitch = d.y.atan2(d.xz().length()).clamp(-0.68, 0.30);
        f.head = f.head.slerp(
            base * Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.),
            attention,
        );
        let neck = j[4] - rig.head * Vec3::Y * (0.055 * self.stature / 1.75);
        f.bones[4] = around(
            f.head * rig.head.inverse(),
            neck,
            torso.transform_point3(neck),
        );
        f.joints[4] = f.bones[4].transform_point3(j[4]);
        f
    }
}

impl Rig<'_> {
    pub(in super::super) fn floor_clip(
        &self,
        take: &Take,
        motion: &FloorMotion,
        frames: usize,
        person: &IndoorHuman,
        body: &HumanAssembly,
    ) -> Clip {
        let stance = Stance::fit(self, person, body, take.action == Action::FloorReach);
        let mut fitted = motion
            .efforts
            .iter()
            .map(|e| (e, stance.reach(self, take, e)));
        let first = fitted.next().expect("nonempty floor motion");
        let rest = stance.frame(self, &first.1, 0., 0.);
        if take.amplitude == 0. {
            return Clip(vec![rest; frames]);
        }
        // Clearance retries follow the same safe path as the full reach.
        let amplitude = take.amplitude.clamp(0., 1.);
        let extent = (1. - (1. - amplitude).powi(2)) * (amplitude / 0.63).min(1.).powi(2);
        let mut clip = Vec::with_capacity(frames);
        for (e, reach) in std::iter::once(first).chain(fitted) {
            let first_frame = (20. * e.start_s).ceil().clamp(0., frames as f32) as usize;
            let end_frame = (20. * (e.start_s + e.duration_s))
                .ceil()
                .clamp(0., frames as f32) as usize;
            clip.resize(first_frame, rest.clone());
            let bottom = stance.frame(self, &reach, extent, extent);
            for i in first_frame..end_frame {
                let t = (i as f32 / 20. - e.start_s) / e.duration_s;
                let up = e.descent_fraction + e.hold_fraction;
                let load =
                    ease((t - 0.08) / (e.descent_fraction - 0.08)) * ease((1. - t) / (1. - up));
                if load == 1. {
                    clip.push(bottom.clone());
                } else {
                    let attention = ease(t / 0.20) * ease((1. - t) / 0.19);
                    clip.push(stance.frame(self, &reach, load * extent, attention * extent));
                }
            }
        }
        clip.resize(frames, rest);
        Clip(clip)
    }
}
