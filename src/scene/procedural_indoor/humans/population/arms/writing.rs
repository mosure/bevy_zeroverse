//! Set an arm down on the writing side of a lecture chair. A general
//! wrist solve tends to put the elbow below the surface. Work instead
//! along two arcs of fixed bone length at the height of the board.
use super::*;

pub(super) fn rest(
    h: &mut IndoorHuman,
    chest: &Clearance,
    support: poses::TabletArm,
    pass: usize,
    lift: f32,
    rng: &mut impl Rng,
) -> bool {
    let arm = support.index();
    let height = support.height_m;
    let side = if arm == 0 { -1.0 } else { 1.0 };
    let k = 5 + arm * 4;
    let shoulder = h.joints[k];
    let [upper, lower] = h.arm_lengths();
    let scale = chest.scale;
    let radius = scale * h.build.sqrt();
    // The clothed elbow needs the full ease of a sleeve. The taper
    // towards the cuff lets the wrist sit closer to the surface.
    let ease = h.appearance.as_ref().map_or(0.012, |a| a.garment_ease);
    let elbow_height = height + radius * rng.random_range(0.035..0.044) + ease;
    // A conversational gesture can keep the elbow down while the hand
    // turns up. Fall back to the writing surface if reach is constrained.
    let lifted = pass < 5 && lift > 0.;
    let wrist_height = if lifted {
        elbow_height + lower * lift.sin()
    } else {
        height + radius * rng.random_range(0.031..0.047) + 0.80 * ease
    };
    let elbow_drop = shoulder.y - elbow_height;
    if elbow_drop.abs() >= upper {
        return false;
    }
    let reach = (upper * upper - elbow_drop * elbow_drop).sqrt();
    // Keep space for a neighbouring listener. If the outer part of the
    // writing pad is busy, try a more forward or a narrower reach.
    let outside = match pass {
        0..=2 => rng.random_range(0.230..0.298),
        3..=4 => rng.random_range(0.190..0.254),
        _ => rng.random_range(0.203..0.320),
    };
    let dx = (outside - shoulder.x * side).clamp(0.18 * reach, 0.94 * reach);
    let dz = (reach * reach - dx * dx).sqrt();
    let elbow = shoulder + Vec3::new(side * dx, -elbow_drop, -dz);
    let sweep = if pass < 7 {
        rng.random_range(0.27_f32..0.96)
    } else {
        rng.random_range(0.86..1.37)
    };
    let (sn, cs) = sweep.sin_cos();
    let rise = wrist_height - elbow.y;
    let span = (lower * lower - rise * rise).sqrt();
    let fore = Vec3::new(-side * sn * span, rise, -cs * span);
    let wrist = elbow + fore;
    let angle = (elbow - shoulder).dot(fore) / (upper * lower);
    if !(-0.62..0.79).contains(&angle) || wrist.z < -0.47 * scale {
        return false;
    }
    let Some(pose) = &mut h.pose_program else {
        return false;
    };
    pose.tablet_arm = Some(support);
    pose.aim_wrist(arm, chest.from_person * (wrist - shoulder), h.stature);
    if let Some(palms) = &mut pose.palm_pose {
        // Account for the elbow swivel when turning the back of the
        // hand upwards. The other hand retains its own sampled grip.
        let along = fore / lower;
        let up = (shoulder - elbow)
            .reject_from_normalized(along)
            .normalize_or_zero();
        let out = along.cross(up) * side;
        palms[arm].pronation_rad = if lifted {
            rng.random_range(-0.68..1.15)
        } else {
            (up.y.atan2(out.y) + rng.random_range(-0.18..0.12)).clamp(0.43, 1.57)
        };
        palms[arm].opening = rng.random_range(0.28..0.83);
    }
    h.joints[k + 1] = elbow;
    h.joints[k + 2] = wrist;
    h.joints[k + 3] = wrist + fore.normalize() * 0.075 * scale;
    true
}
