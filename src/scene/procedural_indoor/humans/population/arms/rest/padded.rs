//! Low resting poses with room for the sleeves and, where present, the pads.
use super::*;

// Four lateral approaches to the armrest at each of four wrist heights.
pub(super) const FOLDED_POSES: usize = 4 * 4;

/// If the straight reach to the desk is blocked, turn the forearm inward
/// above the thigh. The elbow can sit alongside the pad. Construct the
/// chain from measured bone lengths, leaving room for the fingertips.
pub(super) fn fold_in(
    h: &mut IndoorHuman,
    arm: usize,
    chest: &Clearance,
    top: f32,
    pass: usize,
) -> bool {
    let pad = chest.pad.map(|(_, high)| high);
    let k = 5 + 4 * arm;
    let [upper, lower] = h.arm_lengths();
    let s = chest.scale;
    let side = [-1., 1.][arm];
    let shoulder = h.joints[k];
    let mut rng = stream(
        h.seed,
        u64::from_le_bytes(*b"PageFold") ^ (arm * 32 + pass) as u64,
    );
    let (reach, depth) = match pass % 4 {
        0 => (0.058..0.095, -0.065..-0.018),
        1 => (0.009..0.046, -0.005..0.031),
        2 => (-0.03..0., -0.088..-0.037),
        _ => (0.037..0.078, -0.015..0.025),
    };
    // Without an armrest, start beside the ribs and vary the height
    // around the desk edge instead of a particular armrest height.
    let lateral = pad.map_or(0.094 * s, |p| (p.x - side * shoulder.x).max(0.));
    let span = (lateral + rng.random_range(reach) * s).clamp(0.08 * s, upper * 0.76);
    let z = rng.random_range(depth) * s;
    let drop_sq = upper * upper - span * span - (shoulder.z - z).powi(2);
    if drop_sq < (0.117 * s).powi(2) {
        return false;
    }
    let elbow = Vec3::new(shoulder.x + span * side, shoulder.y - drop_sq.sqrt(), z);
    let clear_pad = pad.map_or(top - 0.085 * s, |p| p.y)
        + (0.026 + Allowance::loose(1.115).sleeve_m * chest.girth) * s;
    let (y, turn) = match pass / 4 {
        0 => (elbow.y + rng.random_range(-0.065..-0.02) * s, 0.81..0.98),
        1 => (elbow.y + rng.random_range(0.003..0.067) * s, 0.77..0.96),
        2 => (clear_pad + rng.random_range(-0.045..0.017) * s, 0.69..0.99),
        _ => (top + rng.random_range(0.012..0.08) * s, 0.75..0.93),
    };
    let height = y.max(h.joints[arm * 4 + 13].y + 0.134 * s);
    let lift = (height - elbow.y) / lower;
    if height > top + 0.101 * s || lift.abs() > 0.46 {
        return false;
    }
    let flat = (1. - lift * lift).sqrt();
    let hand = h.joints[k + 3].distance(h.joints[k + 2]);
    let bend = ((side * elbow.x - 0.021 * s) / (lower * flat + 2. * hand)).clamp(0., 0.92)
        * rng.random_range(turn);
    let heading = Vec3::new(-side * bend, 0., -(1. - bend * bend).sqrt());
    let wrist = elbow + lower * (heading * flat + Vec3::Y * lift);
    let angle = (elbow - shoulder).dot(wrist - elbow) / (upper * lower);
    if !(-0.38 * s..=-0.13 * s).contains(&wrist.z) || !(-0.71..0.54).contains(&angle) {
        return false;
    }
    let palm =
        wrist + hand * (heading + Vec3::Y * (lift * 0.7 - 0.027).clamp(-0.14, 0.07)).normalize();
    aim(h, arm, chest, [elbow, wrist, palm])
}

/// The front edge can be a forearm's length past the student. In a
/// narrow chair a low elbow also cannot get to the thigh from above.
/// Work from the top of the pad instead. Choose a point on the upper
/// arm's sphere over the pad, then direct the forearm across the thigh.
/// Keep this as a free gesture. It is not a palm planted on a table.
pub(super) fn over_pad(h: &mut IndoorHuman, arm: usize, chest: &Clearance, pass: usize) -> bool {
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
    aim(h, arm, chest, [elbow, wrist, wrist + hand])
}

pub(super) fn aim(h: &mut IndoorHuman, arm: usize, chest: &Clearance, points: [Vec3; 3]) -> bool {
    let k = 5 + 4 * arm;
    h.joints[k + 1..k + 4].copy_from_slice(&points);
    if chest.crowded(&h.joints, arm, Allowance::loose(1.115)) {
        return false;
    }
    h.pose_program.as_mut().unwrap().aim_wrist(
        arm,
        chest.from_person * (points[1] - h.joints[k]),
        h.stature,
    );
    true
}
