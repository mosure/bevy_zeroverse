//! Work from the finished chair, torso and props. A desk edge can rule out
//! both low gestures during insertion. Try to set each hand down separately
//! so that a book or a tight armrest need only rule out one reach.
use super::*;
use crate::scene::procedural_indoor::humans::{
    contact::WorktopContact, population::desk::desk_target,
};

pub(super) fn relax(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    columns: &PlacementStructure,
    fit: &SeatFit,
    chest: &Clearance,
) -> Option<IndoorHuman> {
    let seat = scene.objects.get(h.chair?)?;
    let table = scene.objects.get(seat.interaction_target?)?;
    if !scene.has_study_places(table) || h.pose_program.as_ref()?.free_hands.is_none() {
        return None;
    }
    let height = table.position.y + table.size.y - h.position.y;
    let raised = [0, 1].map(|arm| {
        !h.worktop_contact.as_ref().is_some_and(|w| w.palms[arm])
            && !poses::lap::palm_down(h, &h.joints, arm)
            && h.joints[7 + 4 * arm].y > height + 0.08 * chest.scale
    });
    if !raised.contains(&true) {
        return None;
    }
    let mut rng = stream(h.seed, u64::from_le_bytes(*b"SeatRest"));
    let lead = if raised[0] && raised[1] {
        rng.random_range(0..2)
    } else {
        usize::from(raised[1])
    };
    // A speaker is more likely to keep a free hand for emphasis.
    let both = match h.pose {
        HumanPoseKind::SeatedTalking if raised == [true; 2] => rng.random_bool(0.21),
        HumanPoseKind::SeatedListening => rng.random_bool(0.87),
        HumanPoseKind::SeatedWorking => rng.random_bool(0.81),
        _ => return None,
    };
    let mut next: Option<IndoorHuman> = None;
    let mut trial = h.clone();
    let worktop = std::cell::OnceCell::new();
    for arm in [lead, 1 - lead] {
        if !raised[arm] {
            continue;
        }
        let desk_first = rng.random_bool(if h.pose == HumanPoseKind::SeatedWorking {
            0.83
        } else {
            0.53
        });
        // The first four trials alternate between the lap and the
        // desk. Then try a deep knee bay and a tight one. A chair
        // with arms offers one more place to lower the forearm.
        let trials = if chest.pad.is_some() { 9 } else { 6 };
        for pass in 0..trials {
            if pass != 0 || arm != lead && next.is_none() {
                // Only the joints, pose and contact can be changed below.
                // Keep the settled arm and reuse the joint allocation.
                let base = next.as_ref().unwrap_or(h);
                trial.joints.clone_from(&base.joints);
                trial.pose_program.clone_from(&base.pose_program);
                trial.worktop_contact.clone_from(&base.worktop_contact);
            }
            let ok = if pass < 4 && (pass % 2 == 0) == desk_first {
                let contact = worktop.get_or_init(|| WorktopContact::new(h, table));
                plant(&mut trial, arm, chest, contact, pass >= 2, &mut rng)
            } else if pass < 6 {
                over_thigh(&mut trial, arm, chest, pass, &mut rng)
            } else {
                over_pad(&mut trial, arm, chest, pass - 6)
            };
            if ok {
                update_bounds(&mut trial);
                if placement_clear_at_seat(scene, &trial, columns, Some(fit)) {
                    if !both || arm != lead || !raised[1 - lead] {
                        return Some(trial);
                    }
                    next = Some(trial.clone());
                    break;
                }
            }
        }
    }
    next
}

fn plant(
    h: &mut IndoorHuman,
    arm: usize,
    chest: &Clearance,
    worktop: &WorktopContact,
    wide: bool,
    rng: &mut ChaCha8Rng,
) -> bool {
    let s = chest.scale;
    let [upper, forearm] = h.arm_lengths();
    let reach = 0.95 * (upper + forearm);
    let origin = h.joints[5 + 4 * arm];
    let side = [-1., 1.][arm];
    const WIDE_REACH_M: f32 = 318. / 1000.;
    let lateral = if wide {
        0.25..WIDE_REACH_M
    } else {
        0.18..0.245
    };
    let aim = Vec3::new(
        side * rng.random_range(lateral) * s,
        worktop.height + 0.045 * s,
        -rng.random_range(0.30..0.415) * s,
    );
    let Some(wrist) = desk_target(worktop, origin, aim, reach, s) else {
        return false;
    };
    // A planted elbow is solved again during skinning. Require a fit
    // without swivelling it away from the support solution.
    let mut contact = h.worktop_contact.take().unwrap_or_else(|| worktop.clone());
    if !contact.try_palm(h, arm, wrist, reach)
        || chest.crowded(&h.joints, arm, Allowance::loose(1.115))
    {
        return false;
    }
    h.worktop_contact = Some(contact);
    h.pose_program.as_mut().unwrap().aim_wrist(
        arm,
        chest.from_person * (wrist - origin),
        h.stature,
    );
    true
}

fn over_thigh(
    h: &mut IndoorHuman,
    arm: usize,
    chest: &Clearance,
    pass: usize,
    rng: &mut ChaCha8Rng,
) -> bool {
    let hip = 13 + arm * 4;
    let side = [-1., 1.][arm];
    let (along, across) = match pass {
        0 | 1 => (0.51..0.72, -0.015..0.057),
        2 | 3 => (0.27..0.49, -0.015..0.057),
        4 => (0.74..1.0, 0.037..0.079),
        _ => (0.297..0.397, 0.041..0.084),
    };
    let t = rng.random_range(along);
    let offset = rng.random_range(across);
    let above = rng.random_range(0.103..0.141) * h.build.sqrt();
    let margin = if pass < 4 {
        Allowance::loose(1.115)
    } else {
        // A low elbow passes alongside the pad. Reducing the gap to
        // the shirt is fine, but a thick sleeve cannot fit through the pad.
        Allowance::loose(1.09)
    };
    let goal = h.joints[hip].lerp(h.joints[hip + 1], t)
        + chest.scale * Vec3::new(side * offset, above, 0.);
    let k = 5 + arm * 4;
    let pose = h.pose_program.as_mut().unwrap();
    pose.aim_wrist(arm, chest.from_person * (goal - h.joints[k]), h.stature);
    let points = pose.solve(h.stature, h.build, h.shoulder_width, true);
    h.joints[k + 1..k + 4].copy_from_slice(&points[k + 1..k + 4]);
    if !poses::lap::palm_down(h, &h.joints, arm) {
        return false;
    }
    let elbow = h.joints[k + 1];
    if chest.clear_elbow(&mut h.joints, arm, margin) {
        return true;
    }
    // Turning the hand in over the knee lets a forearm pass the pad
    // without kinking the wrist. Keep the shoulder, wrist and palm
    // height. Stop well short of crossing the other hand.
    let wrist = h.joints[k + 2];
    let hand = h.joints[k + 3] - wrist;
    let Some(axis) = (wrist - h.joints[k]).try_normalize() else {
        return false;
    };
    if chest.pad.is_none() {
        return false;
    }
    for bend in [0.66, 0.88, 1.06, 1.23, 1.38] {
        let turn = Quat::from_axis_angle(axis, -side * bend);
        let joint = h.joints[k] + turn * (elbow - h.joints[k]);
        let forward = (wrist - joint).normalize_or_zero();
        let lateral = (-side * forward.x).atan2(-forward.z).clamp(0., 0.88);
        let (sin, cos) = lateral.sin_cos();
        let flat = hand.xz().length();
        let next = Vec3::new(-side * sin * flat, hand.y, -cos * flat);
        if forward.dot(next) < 0.86 * hand.length()
            || side * (wrist + 1.8 * next).x < 0.012 * chest.scale
        {
            continue;
        }
        h.joints[k + 1] = joint;
        h.joints[k + 3] = wrist + next;
        if !chest.crowded(&h.joints, arm, margin) {
            return true;
        }
    }
    false
}

/// The front edge can be a forearm's length past the student. In a
/// narrow chair a low elbow also cannot get to the thigh from above.
/// Work from the top of the pad instead. Choose a point on the upper
/// arm's sphere over the pad, then direct the forearm across the thigh.
/// Keep this as a free gesture. It is not a palm planted on a table.
fn over_pad(h: &mut IndoorHuman, arm: usize, chest: &Clearance, pass: usize) -> bool {
    let Some((lo, hi)) = chest.pad else {
        return false;
    };
    let [upper, lower] = h.arm_lengths();
    let s = chest.scale;
    let side = [-1., 1.][arm];
    let k = 5 + arm * 4;
    let shoulder = h.joints[k];
    let margin = Allowance::loose(1.115);
    let mut rng = stream(
        h.seed,
        u64::from_le_bytes(*b"StudyPad") ^ (arm * 8 + pass) as u64,
    );
    // The shoulder sphere cuts the plane above an armrest twice.
    // A tucked elbow gives fingers more room in front of the desk.
    // A forward elbow can clear a tall shell by turning the hand in.
    let (back, lateral, turn, pitch) = match pass {
        0 => (true, 0.69..0.96, 0.18..0.5, 0.016..0.119),
        1 => (false, 0.86..0.995, 0.84..1., 0.047..0.155),
        _ => (false, 0.32..0.85, 0.54..0.97, 0.124..0.24),
    };
    let x = side * lo.x.lerp(hi.x, rng.random_range(lateral));
    let minimum = hi.y + s * (0.018 + margin.sleeve_m * chest.girth);
    let y = minimum + rng.random_range(0.002..0.008) * s;
    let drop = shoulder.y - y;
    let span = upper.powi(2) - (x - shoulder.x).powi(2) - drop.powi(2);
    if span < 0. || drop < 0.155 * s {
        return false;
    }
    let z = shoulder.z + if back { span.sqrt() } else { -span.sqrt() };
    if z < lo.z - 0.02 * s || z > hi.z - 0.01 * s || z > shoulder.z + 0.15 * s {
        return false;
    }
    let elbow = Vec3::new(x, y, z);
    // Reserve the fingertip span before sampling the turn. An outward
    // elbow gives the wrist more room to come in toward the notebook.
    let limit = ((x.abs() - 0.031 * s) / (lower + 0.145 * s)).min(0.71);
    if limit <= 0.25 {
        return false;
    }
    let sin = 0.25_f32.lerp(limit, rng.random_range(turn));
    let cos = (1. - sin * sin).sqrt();
    let (lift, flat) = rng.random_range::<f32, _>(pitch).sin_cos();
    let dir = Vec3::new(-side * sin * flat, lift, -cos * flat);
    let wrist = elbow + dir * lower;
    let delta = wrist - shoulder;
    if delta.length() > 0.97 * (upper + lower) {
        return false;
    }
    let hand =
        Vec3::new(-side * sin, -rng.random_range(0.03..0.145), -cos).normalize() * (0.075 * s);
    if side * (wrist + 1.9 * hand).x < 0.024 * s {
        return false;
    }
    h.joints[k + 1..k + 4].copy_from_slice(&[elbow, wrist, wrist + hand]);
    if chest.crowded(&h.joints, arm, margin) {
        return false;
    }
    h.pose_program
        .as_mut()
        .unwrap()
        .aim_wrist(arm, chest.from_person * delta, h.stature);
    true
}
