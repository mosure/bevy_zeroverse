//! A final check for a sleeve trapped by a narrow armrest, a shared bay
//! or a nearby table edge. Let every neighbour finish adjusting their
//! seat first. Only the offending arm may change in this pass.
use super::*;

pub(super) fn limits(
    h: &IndoorHuman,
    mut chest: Clearance,
    by_table: bool,
    bank: Option<ObjectKind>,
    version: u32,
    reading: impl Fn() -> bool,
) -> Option<[Option<Allowance>; 2]> {
    // Clothing has a physical thickness. On a small person it can lose
    // a few millimetres of space at either side of a pad even when the
    // scaled arm cleared it. Use the chair profile retained during fitting.
    let size = chest.scale * chest.girth;
    let narrow = size * Allowance::loose(1.).sleeve_m < 0.053;
    if !by_table && bank.is_none() && !narrow && chest.scale >= 1. {
        return None;
    }
    if !narrow {
        chest.pad = None;
    }
    chest.back = None;
    let check = [0, 1].map(|arm| {
        if h.worktop_contact.as_ref().is_some_and(|w| w.palms[arm]) {
            return None;
        }
        let k = 5 + 4 * arm;
        let local = |j: usize| chest.from_person * (h.joints[j] - chest.pelvis) / chest.scale;
        let elbow: Vec3 = local(k + 1);
        let wrist: Vec3 = local(k + 2);
        let inward = (1. - wrist.x.abs() / 0.124).max(0.);
        let over_lap = inward > 0.
            && elbow.y < 0.22 + 0.28 * (1. - chest.scale).max(0.)
            && elbow.z > -0.21
            && {
                // A free hand can settle onto the actual trousers after
                // fitting. A wrist just above the lap can then pull the
                // inside of its sleeve through the shirt. Reserve the fit
                // travel only for palms the skinning pass can settle.
                let low = 0.19 + 0.05 * inward;
                wrist.y < low
                    || (version >= 539
                        && wrist.y < low + poses::LAP_FIT_TRAVEL_M / chest.scale
                        && poses::lap::palm_down(h, &h.joints, arm))
            };
        // Keep the initial margin through the entire search. Moving the
        // elbow a little higher must not shrink the allowed sleeve width.
        let mut margin = Allowance::loose(1.115);
        if over_lap {
            margin.ribs = margin.ribs.max((1.11 / chest.scale).min(1.26));
        }
        if chest.pad.is_some() {
            // At the front corner a cuff can touch after the skin
            // settles into the cushion. Use the full vertical travel
            // both here and while testing every possible elbow swivel.
            margin.sleeve_m = margin.sleeve_m.max((0.053 / size).min(0.076));
            margin.full_pan_travel = true;
        }
        let pinched = chest.hits_pad(&h.joints, arm, margin)
            && !(version >= relaxed::SLEEVE_FIT_VERSION
                && outside_corner(h, arm, chest, margin.sleeve_m * size)
                && reading());
        if pinched || bank == Some(ObjectKind::Sofa) {
            // Turning across a deep cushion and swivelling away from a pad
            // can both fold a sleeve against the torso. Reserve the actual
            // garment depth before testing the elbow-to-wrist segment.
            let cloth = crate::scene::procedural_indoor::humans::clearance::chest_ease_m(h);
            margin.ribs = margin
                .ribs
                .max(1. + cloth / (Clearance::RIB_RADIUS_M * size));
        }
        let near = (by_table || bank.is_some() || over_lap)
            && chest.distance_squared(&h.joints, arm) < margin.ribs.powi(2);
        (near || pinched).then_some(margin)
    });
    check.iter().any(Option::is_some).then_some(check)
}

/// A box expanded by the sleeve radius overestimates its thickness
/// diagonally. The upper arm can clear the entire outside edge on a
/// slant while the forearm and hand stay strictly outside the pad.
/// Test that separating plane even at the full seat settling distance.
fn outside_corner(h: &IndoorHuman, arm: usize, chest: Clearance, radius: f32) -> bool {
    let Some((_, hi)) = chest.pad else {
        return false;
    };
    let side = [-1., 1.][arm];
    let [s, e, w, p]: [Vec2; 4] = std::array::from_fn(|j| {
        let v = h.joints[5 + arm * 4 + j];
        Vec2::new(side * v.x, v.y)
    });
    let r = radius + 0.002;
    if e.x.min(w.x).min(2. * p.x - w.x) <= hi.x + r || s.y <= e.y || s.x >= e.x {
        return false;
    }
    let normal = (e - s).perp();
    let corner = Vec2::new(hi.x, hi.y + poses::SEAT_FIT_TRAVEL_M);
    (s - corner).dot(normal) > r * normal.length()
}

/// Swing a low elbow forwards a few degrees in the chair frame. Keep
/// the forearm length, the wrist height and the palm pitch. The
/// later skin fit can still settle this palm on the fitted trousers.
pub(in super::super) fn slide_along_lap(
    trial: &mut IndoorHuman,
    h: &IndoorHuman,
    arm: usize,
    angle: f32,
    across: bool,
) -> bool {
    let k = 5 + 4 * arm;
    let [s, e, w, p] = std::array::from_fn(|j| h.joints[k + j]);
    let elbow = s + Quat::from_rotation_x(angle) * (e - s);
    let lower = w - e;
    let Some(direction) = lower.with_y(0.).try_normalize() else {
        return false;
    };
    let run2 = lower.length_squared() - (w.y - elbow.y).powi(2);
    if run2 <= 0. {
        return false;
    }
    // If a desk blocks the fingertips, sweep the wrist slightly
    // inwards, letting the elbow open a little around the reach axis.
    let side = [-1., 1.][arm];
    let tuck = if across { side * angle } else { 0. };
    let direction = Quat::from_rotation_y(tuck * 0.35) * direction;
    let wrist = (elbow + direction * run2.sqrt()).with_y(w.y);
    let shift = wrist - w;
    let Some(axis) = (wrist - s).try_normalize() else {
        return false;
    };
    let elbow = s + Quat::from_axis_angle(axis, -tuck * 0.20) * (elbow - s);
    let forearm = (wrist - elbow).normalize_or_zero();
    let mut hand = p - w;
    if across {
        // Let the fingers lie across the thigh up to 18 degrees
        // further towards the other knee than the forearm.
        let heading = |v: Vec3| (-side * v.x).atan2(-v.z);
        let yaw = (heading(forearm) + 18_f32.to_radians() - heading(hand)).clamp(0., 0.65);
        hand = Quat::from_rotation_y(side * yaw) * hand;
    }
    if shift.z >= 0.
        || shift.length_squared() > poses::LAP_FIT_TRAVEL_M.powi(2)
        || forearm.dot(hand.normalize_or_zero()) < 0.74
        || forearm.dot((elbow - s).normalize_or_zero()) < -0.81
    {
        return false;
    }
    trial.joints[k + 1..=k + 3].copy_from_slice(&[elbow, wrist, wrist + hand]);
    if !poses::lap::palm_down(h, &trial.joints, arm) {
        return false;
    }
    let Some(program) = &mut trial.pose_program else {
        return false;
    };
    program.aim_wrist(
        arm,
        program.torso_rotation().inverse() * (wrist - s),
        h.stature,
    );
    true
}
