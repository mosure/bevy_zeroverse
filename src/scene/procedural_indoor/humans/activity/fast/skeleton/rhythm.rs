//! Unloaded standing motion. A wrist isn't targeting a prop here, so we can
//! drive each elbow directly through a continuous arc without solving a new
//! reach or choosing an elbow plane at every key.
use super::*;

struct Arm {
    upper: Quat,
    lower: Quat,
    hand: Quat,
}

impl Arm {
    fn fit(j: &[Vec3; 21], k: usize) -> Self {
        let bind = ArmPlane::fit(j, k);
        // A relaxed arm hangs down with positive elbow flexion toward -Z.
        let down = Quat::from_mat3(&Mat3::from_cols(Vec3::NEG_Y, Vec3::NEG_Z, Vec3::X));
        let lower = down * bind.lower_from_bind;
        let hand = direction(lower * (j[k + 3] - j[k + 2]), Vec3::NEG_Y) * lower;
        Self {
            upper: down * bind.upper_from_bind,
            lower,
            hand,
        }
    }
}

/// All angles are in radians. A smaller clearance attempt keeps the same
/// timing, leading hand and kind of movement, including partial repetitions.
struct Rhythm {
    stretching: bool,
    elevation: f32,
    opening: f32,
    bend: f32,
    stagger: f32,
    support: f32,
    shift: f32,
    dip: f32,
    twist: f32,
    accent: f32,
    lag: f32,
}

impl Rhythm {
    fn sample(take: &Take, h: &IndoorHuman, j: &[Vec3; 21]) -> Self {
        let mut r = stream(h.seed, u64::from_le_bytes(*b"BodyBeat"));
        let stretching = take.action == Action::Stretch;
        // Open the chest, reach high, or extend forward. Elevation and
        // flexion are paired so a high reach doesn't fold behind the head.
        let (elevation, opening, bend) = if !stretching {
            // Mix close bent-elbow pulses and higher, more open sweeps.
            if r.random_bool(0.54) {
                (
                    r.random_range(0.38..0.91),
                    r.random_range(0.30..1.02),
                    r.random_range(1.04..1.85),
                )
            } else {
                (
                    r.random_range(0.96..1.42),
                    r.random_range(0.64..1.27),
                    r.random_range(0.52..1.18),
                )
            }
        } else if r.random_bool(0.50) {
            (
                r.random_range(2.26..2.64),
                r.random_range(0.57..1.39),
                r.random_range(0.18..0.39),
            )
        } else if r.random_bool(0.62) {
            (
                r.random_range(1.21..1.73),
                r.random_range(1.05..1.46),
                r.random_range(0.35..1.17),
            )
        } else {
            (
                r.random_range(1.08..1.60),
                r.random_range(0.19..0.53),
                r.random_range(0.23..0.53),
            )
        };
        let stagger = if r.random_bool(if stretching { 0.40 } else { 0.74 }) {
            r.random_range(2.31..3.56)
        } else {
            r.random_range(0.07..0.82)
        };
        let stance = (j[15] - j[19]).xz().length();
        Self {
            stretching,
            elevation,
            opening,
            bend,
            stagger,
            support: if r.random_bool(0.28) {
                r.random_range(0.23..0.61)
            } else {
                r.random_range(0.80..1.0)
            },
            shift: r.random_range(0.19..0.36) * stance.min(0.36),
            dip: h.stature
                * if stretching {
                    r.random_range(0.004..0.012)
                } else {
                    r.random_range(0.010..0.030)
                },
            twist: r.random_range(0.08..0.23),
            accent: r.random_range(0.0..TAU),
            lag: r.random_range(0.14..0.49),
        }
    }

    fn lift(&self, phase: f32) -> f32 {
        let beat = 0.5 - 0.5 * phase.cos();
        if self.stretching {
            // Slow entry and release, with a brief hold at full extension.
            let t = ((beat - 0.06) / 0.82).clamp(0., 1.);
            t * t * (3. - 2. * t)
        } else {
            beat
        }
    }
}

impl Rig<'_> {
    pub(in super::super) fn rhythm_clip(
        &self,
        take: &Take,
        h: &IndoorHuman,
        frames: usize,
    ) -> Clip {
        let j = self.joints;
        let form = Rhythm::sample(take, h, j);
        let arms = [5, 9].map(|k| Arm::fit(j, k));
        let feet = [15, 19].map(|k| (j[k], Quat::IDENTITY));
        let right = (j[9] - j[5]).with_y(0.).normalize_or(Vec3::X);
        let forward = Vec3::Y.cross(right);
        let chest = cranial_rotation(j, 0.);
        let (yaw, pitch, roll) = (chest.inverse() * self.head).to_euler(EulerRot::YXZ);
        let neck = speech_pivot(j[4], self.head, h.stature);
        let inverse_head = self.head.inverse();
        let poles = [forward - 0.12 * right, forward + 0.12 * right];
        let turn_per_frame = TAU * take.frequency_hz / crate::human_motion::POSE_HZ;
        let mut clip = Vec::with_capacity(frames);
        for key in 0..frames {
            let beat = turn_per_frame * key as f32;
            let drift = (0.37 * beat + form.accent).sin();
            let phase = beat + take.phase + 0.28 * drift;
            let amp = take.amplitude * (0.94 + 0.06 * (0.51 * beat + form.accent).cos());
            let lifts = [0., form.stagger].map(|delay| form.lift(phase - delay));
            let effort = [amp * lifts[0], amp * form.support * lifts[1]];
            let asymmetry = take.lead * (effort[0] - effort[1]);
            let load = take.lead * amp * phase.sin();
            let (shift, dip, turn, lean) = if form.stretching {
                (
                    0.43 * asymmetry,
                    amp - effort[0].max(effort[1]),
                    -form.twist * asymmetry,
                    0.14 * asymmetry + 0.04 * load,
                )
            } else {
                (
                    load,
                    amp * phase.cos().powi(2),
                    -form.twist * take.lead * amp * (phase - form.lag).sin(),
                    -0.085 * load,
                )
            };
            // Transfer weight toward one planted foot. Counter-turn at the
            // waist, allowing the knees to absorb the vertical excursion.
            let hips = Quat::from_rotation_y(-0.34 * turn);
            let torso = Quat::from_rotation_y(turn) * Quat::from_axis_angle(-forward, lean);
            let pelvis = self.fit_pelvis(
                j[0] + right * (form.shift * shift) - Vec3::Y * (form.dip * dip),
                hips,
                &feet,
                0.002,
            );
            let lower = around(hips, j[0], pelvis);
            let upper = around(torso, j[1], lower.transform_point3(j[1]));
            let mut f = Frame {
                bones: [upper; 21],
                joints: *j,
                head: self.head,
                face: None,
                fingers: default(),
            };
            f.bones[0] = lower;
            f.joints[0] = pelvis;
            for k in [1, 2, 3, 5, 9] {
                f.joints[k] = upper.transform_point3(j[k]);
            }
            // Look slightly ahead of a transfer or up along the raised arm.
            let gaze = Quat::from_euler(
                EulerRot::YXZ,
                yaw.clamp(-0.42, 0.42) - 0.20 * asymmetry - 0.12 * amp * (phase + form.lag).sin(),
                pitch.clamp(-0.15, 0.14)
                    + if form.stretching {
                        0.20 * effort[0].max(effort[1])
                    } else {
                        0.08 * amp * (2. * phase).sin()
                    },
                roll.clamp(-0.10, 0.10) - 0.46 * lean + 0.035 * amp * drift,
            );
            let chest_world = torso * chest;
            f.head = chest_world * gaze;
            f.bones[4] = around(f.head * inverse_head, neck, upper.transform_point3(neck));
            f.joints[4] = f.bones[4].transform_point3(j[4]);
            for (i, arm) in arms.iter().enumerate() {
                let sign = if i == 0 { -1. } else { 1. };
                let k = 13 + 4 * i;
                let root = lower.transform_point3(j[k]);
                limb(
                    &mut f,
                    self,
                    k,
                    Limb {
                        root,
                        target: j[k + 2],
                        pole: poles[i],
                        basis: hips,
                        end: Quat::IDENTITY,
                    },
                );
                // Eliminate roundoff at stationary shoes and keep their mesh
                // data out of per-frame writes and moving-vertex sweeps.
                f.joints[k + 2..k + 4].copy_from_slice(&j[k + 2..k + 4]);
                f.bones[k + 2] = Mat4::IDENTITY;
                f.bones[k + 3] = Mat4::IDENTITY;
                let k = 5 + 4 * i;
                let side = usize::from(sign != take.lead);
                let reach = effort[side];
                let swing = phase - side as f32 * form.stagger;
                let open = 0.48 + (form.opening - 0.48 + 0.10 * drift) * reach;
                let raise = 0.11 + (form.elevation - 0.11) * reach;
                let follow = amp * (swing - form.lag).sin();
                let curl = 0.36 + (form.bend - 0.36) * reach + 0.10 * follow;
                let twist = sign * (0.42 + 0.24 * amp * (swing + form.accent).sin());
                let shoulder =
                    chest_world * Quat::from_euler(EulerRot::YXY, -sign * open, raise, twist);
                let elbow = shoulder * Quat::from_rotation_x(curl);
                let wrist = elbow * Quat::from_rotation_x(0.14 * follow);
                let rotations = [shoulder * arm.upper, elbow * arm.lower, wrist * arm.hand];
                for (index, q) in rotations.into_iter().enumerate() {
                    let joint = k + index;
                    f.bones[joint] = around(q, j[joint], f.joints[joint]);
                    f.joints[joint + 1] = f.bones[joint].transform_point3(j[joint + 1]);
                }
            }
            clip.push(f);
        }
        Clip(clip)
    }
}
