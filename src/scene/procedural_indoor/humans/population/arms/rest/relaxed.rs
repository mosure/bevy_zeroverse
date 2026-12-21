//! Free-arm rests for a reader whose work surface and lap are out of reach.
use super::padded::aim;
use super::*;

pub(super) const VERSION: u32 = 545;
pub(super) const SLEEVE_FIT_VERSION: u32 = 547;

/// Start above the pad. Where a short arm cannot reach it, try either
/// side of the front corner before giving up on a resting posture.
pub(super) fn offers(seed: u64, arm: usize, version: u32) -> impl Iterator<Item = Reach> {
    let varied = version >= VERSION;
    let arc = varied.then_some(seed).into_iter().flat_map(move |id| {
        let phase = stream(id, u64::from_le_bytes(*b"PageHang") ^ arm as u64).random::<f32>();
        (0..3).map(move |pass| {
            let t = (phase + pass as f32 / 3.).fract();
            Reach::Drape {
                pass,
                angle: Some(0.30 + 1.15 * t),
            }
        })
    });
    // Elbows can hang naturally alongside a wide pad. Some readers
    // try this before reaching round the front, others as a fallback.
    let beside = version >= SLEEVE_FIT_VERSION;
    let side_first =
        beside && stream(seed, u64::from_le_bytes(*b"SideLead") ^ arm as u64).random_bool(0.6);
    let corners = if version >= SEATED_DRAPE_VERSION {
        6
    } else {
        0
    };
    (0..if varied { 4 } else { 0 })
        .map(Reach::Supported)
        .chain((3..if side_first { 7 } else { 3 }).map(Reach::Beside))
        .chain(arc)
        .chain((0..corners).map(|pass| Reach::Drape { pass, angle: None }))
        .chain((0..if beside && !side_first { 7 } else { 3 }).map(Reach::Beside))
        .chain((7..if beside { 9 } else { 7 }).map(Reach::Beside))
}

/// Fit a sleeve just above the outside of the pad. The shoulder and
/// upper-arm length define a circle of possible points on that plane.
/// For a point near the back of the pad the wrist has room to turn in.
/// A forward elbow can reach around the ribs and approach the lap.
pub(super) fn supported(
    h: &mut IndoorHuman,
    arm: usize,
    chest: &Clearance,
    top: f32,
    pass: usize,
) -> bool {
    let Some((lo, hi)) = chest.pad else {
        return false;
    };
    let s = chest.scale;
    let side = [-1., 1.][arm];
    let base = 5 + 4 * arm;
    let [upper, lower] = h.arm_lengths();
    let shoulder = h.joints[base];
    let hand = h.joints[base + 2].distance(h.joints[base + 3]);
    let mut rng = stream(
        h.seed,
        u64::from_le_bytes(*b"RestEdge") ^ (arm * 8 + pass) as u64,
    );
    let sleeve = Allowance::loose(1.115).sleeve_m * chest.girth * s;
    let y = hi.y + sleeve + rng.random_range(0.02..0.029) * s;
    let gap = shoulder.y - y;
    if gap < 0.55 * upper || gap >= upper {
        return false;
    }
    // The arm intersects the horizontal support plane on a circle.
    // Keep the centre of the elbow within a sleeve's radius of the
    // cushion. Even a loose jumper needs clearance behind the elbow.
    let radius_squared = upper * upper - gap * gap;
    let rx = shoulder.x * side;
    let back = pass.is_multiple_of(2);
    let room = if back {
        (hi.z - shoulder.z + 0.01 * s).min(0.14 * s)
    } else {
        (shoulder.z - lo.z + 0.02 * s).min(0.18 * s)
    };
    if room <= 0. {
        return false;
    }
    let a = (lo.x - rx).max((radius_squared - room * room).max(0.).sqrt());
    let b = (hi.x + 0.73 * sleeve - rx)
        .min(radius_squared.sqrt())
        .min(0.68 * upper);
    if a >= b {
        return false;
    }
    let t = if pass < 2 { 0.72..1. } else { 0.26..0.72 };
    let across = a.lerp(b, rng.random_range(t));
    let depth = (radius_squared - across * across).max(0.).sqrt();
    let x = rx + across;
    let elbow = Vec3::new(side * x, y, shoulder.z + if back { depth } else { -depth });
    // A nearly horizontal sleeve should be clear of the pad for its
    // full length. The hand may turn down after clearing the front.
    let lift = rng
        .random_range::<f32, _>(0.01..0.19)
        .min((top + 0.084 * s - y) / lower);
    if lift < 0. {
        return false;
    }
    let flat = (1. - lift * lift).sqrt();
    let turn = if back && pass == 0 {
        0.12..0.39
    } else {
        0.46..0.9
    };
    let inward =
        rng.random_range(turn) * ((x - 0.04 * s) / (lower * flat + 2. * hand)).clamp(0., 0.82);
    let horizontal = Vec3::new(-side * inward, 0., -(1. - inward * inward).sqrt());
    let dir = horizontal * flat + Vec3::Y * lift;
    if !(-0.76..=0.63).contains(&((elbow - shoulder).dot(dir) / upper)) {
        return false;
    }
    let wrist = elbow + dir * lower;
    let palm = wrist + (horizontal - Vec3::Y * rng.random_range(0.015..0.182)).normalize() * hand;
    aim(h, arm, chest, [elbow, wrist, palm])
}

/// Round the front of the pad before dropping the hand toward the knee.
/// Aim the elbow at the upper arm's sphere. This also lets the wrist
/// clear the desk when there is no space to reach it horizontally.
pub(super) fn drape(
    h: &mut IndoorHuman,
    arm: usize,
    chest: &Clearance,
    pass: usize,
    angle: Option<f32>,
) -> bool {
    use crate::scene::procedural_indoor::objects::equipment::wires::segment_distance_squared;

    let Some((lo, hi)) = chest.pad else {
        return false;
    };
    let s = chest.scale;
    let side = [-1., 1.][arm];
    let base = 5 + 4 * arm;
    let [upper, lower] = h.arm_lengths();
    let shoulder = h.joints[base];
    let hand = h.joints[base + 2].distance(h.joints[base + 3]);
    let mut rng = stream(
        h.seed,
        u64::from_le_bytes(*b"PageRest")
            ^ (arm * 8 + pass) as u64
            ^ (u64::from(angle.is_some()) << 17),
    );
    // Work in the vertical plane of the upper arm, with positive down and
    // forward. Both links must clear the inflated front corner of the pad.
    let lift = (0.018 + Allowance::loose(1.115).sleeve_m * chest.girth) * s;
    let clear = rng.random_range(0.004..0.022) * s;
    let corner = Vec2::new(
        shoulder.y - hi.y - lift - clear,
        shoulder.z - lo.z + lift + clear,
    );
    if corner.min_element() <= 0. {
        return false;
    }
    let extra = match pass % 3 {
        0 => 0.004..0.024,
        1 => 0.024..0.046,
        _ => -0.012..0.009,
    };
    let x = side * (hi.x + rng.random_range(extra) * s);
    let lateral = x - shoulder.x;
    if lateral.abs() > 0.64 * upper {
        return false;
    }
    let span_sq = upper * upper - lateral * lateral;
    // A deep pad reaches past the hip. Leave lateral clearance for
    // trousers and the sleeve before dropping the wrist beside the knee.
    let [hip, knee] = [base + 8, base + 9].map(|i| h.joints[i]);
    let cloth = h.appearance.as_ref().map_or(0., |a| a.garment.trouser_ease);
    let leg = 0.105 * h.build * s + cloth;
    let side_gap = side * knee.x + leg + 0.061 * s;
    let inward = rng
        .random_range::<f32, _>(-0.039..0.117)
        .min((x * side - side_gap) / lower)
        .max(-0.17);
    let down = if let Some(angle) = angle {
        angle.sin() * (1. - inward * inward).sqrt()
    } else if pass < 3 {
        rng.random_range(0.72..0.85)
    } else {
        rng.random_range(0.83..0.95)
    };
    let forward = (1_f32 - down * down - inward * inward).sqrt();
    let dir = Vec3::new(-side * inward, -down, -forward);
    let offset = if span_sq >= corner.length_squared() {
        // The elbow can reach past the corner before the arm turns.
        corner.normalize() * span_sq.sqrt()
    } else {
        // Run the forearm back from the corner to the first point on
        // the upper-arm sphere. A short upper arm may never meet it.
        let ray = Vec2::new(down, forward).normalize();
        let along = corner.dot(ray);
        let discriminant = span_sq - (corner.length_squared() - along * along);
        if discriminant <= 0. {
            return false;
        }
        corner - ray * (along - discriminant.sqrt())
    };
    if offset.x < 0.42 * upper || offset.y <= 0. {
        return false;
    }
    let elbow = Vec3::new(x, shoulder.y - offset.x, shoulder.z - offset.y);
    if (elbow - shoulder).dot(dir) > 0.935 * upper {
        return false;
    }
    let wrist = elbow + lower * dir;
    let pitch = if angle.is_some() {
        let bend = rng.random_range(0.043..0.362);
        Vec3::new(
            -side * rng.random_range(-0.097..0.166),
            -forward * bend,
            down * bend,
        )
    } else {
        Vec3::new(-side * rng.random_range(-0.057..0.093), -0.21, 0.13)
    };
    let palm = wrist + hand * (dir + pitch).normalize();
    // Also check the curved reach of the fingers after the wrist turns.
    if [
        (elbow, wrist, 0.061 * s),
        (wrist, 2. * palm - wrist, 0.043 * s),
    ]
    .into_iter()
    .any(|(a, b, r)| segment_distance_squared(hip, knee, a, b) < f64::from(leg + r).powi(2))
    {
        return false;
    }
    aim(h, arm, chest, [elbow, wrist, palm])
}

/// A hand hanging beside the thigh has a softer curl than a working hand.
pub(super) fn resting_hand(h: &mut IndoorHuman, arm: usize) {
    let Some(palms) = h.pose_program.as_mut().and_then(|p| p.palm_pose.as_mut()) else {
        return;
    };
    let mut rng = stream(h.seed, u64::from_le_bytes(*b"PalmRest") ^ arm as u64);
    palms[arm].pronation_rad = rng.random_range(-0.08..0.58);
    palms[arm].opening = rng.random_range(0.015..0.31);
}

/// When the pad fills the gap to the reading desk, a hand can hang
/// loosely outside it. Place the elbow on the upper arm's sphere,
/// then let the wrist drop beside the front half of the support.
pub(super) fn beside(h: &mut IndoorHuman, arm: usize, chest: &Clearance, pass: usize) -> bool {
    let Some((_, pad)) = chest.pad else {
        return false;
    };
    outside(h, arm, chest, pass, pad.x)
}

/// Pass the outside of the armrest or, on an open seat, the edge of the pan.
pub(super) fn outside(
    h: &mut IndoorHuman,
    arm: usize,
    chest: &Clearance,
    pass: usize,
    edge_x: f32,
) -> bool {
    let mut rng = stream(
        h.seed,
        u64::from_le_bytes(*b"PadDrape")
            ^ if pass < 3 {
                (arm * 4 + pass) as u64
            } else if pass < 7 {
                (arm * 8 + pass + 16) as u64
            } else {
                (arm * 2 + pass + 32) as u64
            },
    );
    let k = 5 + arm * 4;
    let shoulder = h.joints[k];
    let [upper, lower] = h.arm_lengths();
    let s = chest.scale;
    let side = [-1., 1.][arm];
    // Vary how far the elbow comes forward and how relaxed the
    // forearm is. A very wide pad must not force a raised shoulder.
    // The first three passes are replayed in the seat frame. Additional
    // reaches follow the actual shoulder, including torso lean and twist.
    let (setback, pitch) = match pass {
        0 => (-0.044..0.066, 0.56..0.90),
        1 => (0.05..0.104, 0.51..0.77),
        2 => (-0.078..-0.019, 0.77..0.94),
        3 => (-0.016..0.091, 0.19..1.19),
        4 => (-0.089..0.014, 0.42..1.31),
        5 => (0.03..0.117, 0.64..1.36),
        6 => (-0.139..-0.037, 0.11..0.75),
        7 => (-0.048..0.017, 0.38..1.16),
        _ => (0.02..0.068, 0.60..1.29),
    };
    let offset = rng.random_range(setback) * s;
    let z = if pass < 3 {
        offset
    } else {
        shoulder.z + offset
    };
    // A small reader in a deep, wide chair can run out of pad space
    // in front of the elbow. As a last resort measure the arc from
    // the shoulder and swing the elbow just outside the corner.
    let x = if pass < 7 {
        edge_x + rng.random_range(0.062..0.098) * s
    } else {
        side * shoulder.x + upper * rng.random_range(0.795..0.821)
    };
    let dx = x - side * shoulder.x;
    let drop_sq = upper * upper - dx * dx - (z - shoulder.z).powi(2);
    if (pass < 7 && dx > 0.78 * upper) || drop_sq < (0.134 * s).powi(2) || z > shoulder.z + 0.16 * s
    {
        return false;
    }
    let elbow = Vec3::new(side * x, shoulder.y - drop_sq.sqrt(), z);
    let inward = rng.random_range(-0.04..0.077);
    let pitch: f32 = rng.random_range(pitch);
    let down = if pass < 3 { pitch } else { pitch.sin() };
    let forward = (1.0_f32 - down * down - inward * inward).sqrt();
    let direction = Vec3::new(-side * inward, -down, -forward);
    let flex = (elbow - shoulder).dot(direction) / upper;
    if !(-0.30..=0.90).contains(&flex) {
        return false;
    }
    let wrist = elbow + lower * direction;
    let hand = direction
        + Vec3::new(
            -side * rng.random_range(0.035..0.153),
            0.,
            rng.random_range(0.02..0.16),
        );
    let length = if pass < 3 {
        0.075 * s
    } else {
        h.joints[k + 2].distance(h.joints[k + 3])
    };
    let palm = wrist + length * hand.normalize();
    if side * (2. * palm - wrist).x < edge_x + 0.033 * s {
        return false;
    }
    aim(h, arm, chest, [elbow, wrist, palm])
}

/// The binding pass can settle a short sitter further into the pad
/// than a nominal sleeve check anticipates. A pinched cuff sends the
/// elbow back up during the last wardrobe correction.
pub(super) fn strained(h: &IndoorHuman, arm: usize, chest: Clearance, version: u32) -> bool {
    let k = 5 + arm * 4;
    let [upper, lower] = h.arm_lengths();
    let shoulder = h.joints[k];
    let elbow = h.joints[k + 1];
    let wrist = h.joints[k + 2];
    // Do not park a nearly vertical forearm on an elbow lifted out
    // in front of the chest. Both thresholds follow the wearer's bones.
    if shoulder.y - elbow.y < 0.56 * upper && elbow.y - wrist.y > 0.73 * lower {
        return true;
    }
    sleeves::limits(h, chest, false, false, version, || true)
        .is_some_and(|limits| limits[arm].is_some())
}
