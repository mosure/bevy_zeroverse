//! Standing attention. Pick a succession of holds in the fitted chest frame.
//! The neck starts the turn and the shoulder girdle settles slightly later.
use super::super::pose::{around, Frame};
use super::*;
use crate::scene::procedural_indoor::humans::rig::cranial_rotation;

#[derive(Clone, Copy)]
struct Turn {
    at: f32,
    duration: f32,
    from: Vec3,
    to: Vec3,
}
impl Turn {
    fn angles(self, t: f32) -> Vec3 {
        let u = ((t - self.at) / self.duration).clamp(0., 1.);
        self.from
            .lerp(self.to, u * u * u * (10. + u * (6. * u - 15.)))
    }
}

pub(super) fn clip(
    take: &Take,
    h: &IndoorHuman,
    body: &HumanAssembly,
    frames: usize,
    seed: u64,
) -> Clip {
    let mut rng = stream(seed, u64::from_le_bytes(*b"LookHold"));
    let j: &[Vec3; 21] = body.local_joints.as_slice().try_into().unwrap();
    let chest = cranial_rotation(j, 0.);
    let rotation = |angles: Vec3| {
        chest * Quat::from_euler(EulerRot::YXZ, angles.x, angles.y, angles.z) * chest.inverse()
    };
    let engaged = matches!(
        h.pose,
        HumanPoseKind::StandingReading | HumanPoseKind::StandingPreparing
    ) || h.pose.seated()
        || h.worktop_contact.is_some()
        || h.workstation.is_some()
        || h.exercise_support().is_some();
    // Keep clearance fallbacks and task contacts neck-only. Free stances
    // preserve both arm chains in the same frame as the dressed chest.
    let follow = if engaged || take.amplitude <= 0.60 {
        0.
    } else {
        rng.random_range(0.14..0.33)
    };
    let amount = take.amplitude * if engaged { 0.44 } else { 1. };
    let beat = 0.5 / take.frequency_hz.clamp(0.16, 0.52);
    let mut next = 0.05 + (take.phase / TAU).fract() * 0.42 * beat;
    let mut side = take.lead;
    let mut turn = Turn {
        at: 0.,
        duration: 1.,
        from: Vec3::ZERO,
        to: Vec3::ZERO,
    };
    let delay = rng.random_range(0.09..0.20);
    let breathing = TAU * rng.random_range(0.19..0.33);
    let depth = rng.random_range(0.004..0.012);
    // A camera can find someone midway through a turn. Only advance the
    // sparse hold sequence. No negative-time skeletons or extra pose keys.
    let lead = if body
        .facial_rig
        .as_ref()
        .is_some_and(|r| r.ongoing_attention())
    {
        stream(seed, u64::from_le_bytes(*b"LookLead")).random_range(3.5..7.5)
    } else {
        0.
    };
    let mut clip = Vec::with_capacity(frames);
    for i in 0..frames {
        let t = lead + i as f32 / crate::human_motion::POSE_HZ;
        while t >= next {
            let yaw = side * amount * rng.random_range(0.19..0.55);
            let to = Vec3::new(
                (h.head_yaw + yaw).clamp(-0.88, 0.88) - h.head_yaw,
                amount * rng.random_range(-0.17..0.13),
                amount * rng.random_range(-0.07..0.07),
            );
            // Often return toward the fitted task between larger glances.
            // A small correction avoids snapping back to exactly the bind pose.
            let to = if lead > 0.
                && turn.to.length() > 0.15 * amount
                && rng.random_bool(if engaged { 0.62 } else { 0.36 })
            {
                to * rng.random_range(0.06..0.26)
            } else {
                to
            };
            let duration = rng.random_range(0.32..0.49) + 0.48 * turn.to.distance(to);
            turn = Turn {
                at: next,
                duration,
                from: turn.to,
                to,
            };
            next += (beat * rng.random_range(0.69..1.34)).max(duration + 0.32);
            // Some consecutive glances stay on the same side.
            if rng.random_bool(0.69) {
                side = -side;
            }
        }
        let mut frame = Frame {
            joints: *j,
            bones: [Mat4::IDENTITY; 21],
            head: body.local_head_rotation,
            fingers: Default::default(),
            face: None,
        };
        let mut angles = turn.angles(t);
        if follow > 0. {
            let mut lean = turn.angles(t - delay) * follow;
            lean.y += depth * ((t * breathing + take.phase).sin() - take.phase.sin());
            let torso = rotation(lean);
            let m = around(torso, j[1], j[1]);
            frame.bones[1..13].fill(m);
            for p in &mut frame.joints[2..13] {
                *p = m.transform_point3(*p);
            }
            frame.head = torso * frame.head;
            angles -= lean;
        }
        let head = rotation(angles);
        let neck = frame.joints[3];
        let m = around(head, neck, neck);
        frame.bones[4] = m * frame.bones[4];
        frame.joints[4] = m.transform_point3(frame.joints[4]);
        frame.head = head * frame.head;
        clip.push(frame);
    }
    Clip(clip)
}
