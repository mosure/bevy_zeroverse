//! Fit the reach to the workstation actually in front of the sitter. A
//! person sitting back from the desk can rest one hand without losing
//! the gesture on the other side. A control belongs to just one station.
use super::*;
use crate::scene::procedural_indoor::layout::IndoorObject;

pub(super) const VERSION: u32 = 519;

/// A low pair of hands can hang in space when a chair cannot be pulled
/// under the table. Leave space for the fingers beyond the palm joint,
/// and leave actual gestures, folded wrists and supported hands alone.
pub(super) fn short_pair(h: &IndoorHuman, desk: &IndoorObject, scale: f32) -> bool {
    if h.worktop_contact.is_some()
        || !matches!(
            h.pose,
            HumanPoseKind::SeatedWorking | HumanPoseKind::SeatedListening
        )
    {
        return false;
    }
    let top = desk.position.y + desk.size.y - h.position.y;
    let local = desk.transform().compute_affine().inverse() * h.transform().compute_affine();
    let limit = desk.size.xz() * 0.5 + Vec2::splat(0.032 * scale);
    [0, 1].into_iter().all(|arm| {
        let wrist = h.joints[7 + arm * 4];
        let palm = h.joints[8 + arm * 4];
        let hip = h.joints[13 + arm * 4];
        let knee = h.joints[14 + arm * 4];
        let fingers = palm - wrist;
        wrist.y > top - 0.023 * scale
            && wrist.y < top + 0.23 * scale
            && palm.y > hip.y.max(knee.y) + 0.146 * scale
            && wrist.z < hip.z - 0.10 * scale
            && fingers.z < -0.019 * scale
            && !poses::lap::palm_down(h, &h.joints, arm)
            && local
                .transform_point3(palm + fingers)
                .xz()
                .abs()
                .cmpgt(limit)
                .any()
    })
}

/// A free arm travelling toward a keyboard or mouse. Aim at the near
/// side of the device, keeping the fingers in transit. Check the full
/// clearance of the forearm and fingertips just like any other gesture.
pub(super) fn controls(
    scene: &IndoorManifest,
    desk: &IndoorObject,
    h: &IndoorHuman,
    columns: &PlacementStructure,
    fit: &SeatFit,
    chest: &Clearance,
) -> Option<IndoorHuman> {
    if scene.generator_version < VERSION
        || desk.kind != ObjectKind::Desk
        || h.pose != HumanPoseKind::SeatedWorking
    {
        return None;
    }
    let plan = h.pose_program.as_ref()?;
    plan.free_hands?;
    let mut rng = stream(h.seed, u64::from_le_bytes(*b"DeskKeys"));
    if !rng.random_bool(0.64) {
        return None;
    }
    let prefer_mouse = rng.random_bool(0.38);
    let s = chest.scale;
    let [upper, lower] = h.arm_lengths();
    // The body may settle vertically on the cushion during skinning.
    // Aim above the support, allowing the same travel and fingertip pad
    // as the worktop check. These are transient reaches, not key presses.
    let settle = if plan.chair_seat_height_m.is_some() {
        poses::SEAT_FIT_TRAVEL_M
    } else {
        0.
    };
    let clearance = settle + 0.025 * s + (0.08 * s).hypot(settle) + 0.008;
    let table_y = desk.position.y + desk.size.y - h.position.y;
    let local = h.transform().compute_affine().inverse();
    let mut best = [None, None];
    let mut cost = [f32::INFINITY; 2];
    for device in &scene.objects {
        if device.support != Some(desk.id)
            || !matches!(device.kind, ObjectKind::Keyboard | ObjectKind::Mouse)
            || !device.interaction_target.is_some_and(|screen| {
                let screen = &scene.objects[screen];
                screen.kind == ObjectKind::Monitor && screen.interaction_target == h.chair
            })
        {
            continue;
        }
        let mouse = device.kind == ObjectKind::Mouse;
        let points = local * device.transform().compute_affine();
        for (arm, side) in [-1., 1.].into_iter().enumerate() {
            if h.worktop_contact.as_ref().is_some_and(|w| w.palms[arm]) {
                continue;
            }
            let k = 5 + 4 * arm;
            let root = h.joints[k];
            let x = if mouse {
                0.
            } else {
                side * rng.random_range(0.14..0.37) * device.size.x
            };
            let target = points.transform_point3(Vec3::new(
                x,
                device.size.y,
                rng.random_range(0.20..0.52) * device.size.z,
            ));
            if side * target.x < 0.035 * s || target.z >= root.z - 0.26 * s {
                continue;
            }
            let axis = (target - root).with_y(0.).normalize_or_zero();
            if axis.z > -0.72 {
                continue;
            }
            let direction = (axis - Vec3::Y * rng.random_range(0.04..0.18)).normalize();
            // The safety capsule ends 95 mm beyond the palm landmark,
            // about 20 mm farther than the visible fingertip.
            let lift = rng.random_range(0.0005..0.018) * s;
            let tip = target.with_y(table_y + clearance + lift);
            let wrist = tip - direction * (0.170 * s);
            let reach = root.distance(wrist);
            let score = reach + if prefer_mouse == mouse { 0. } else { 0.09 * s };
            if score >= cost[arm] || !(0.235 * s..0.96 * (upper + lower)).contains(&reach) {
                continue;
            }
            best[arm] = Some((wrist, direction));
            cost[arm] = score;
        }
    }
    let first = usize::from(cost[1] < cost[0]);
    for arm in [first, 1 - first] {
        let Some((wrist, direction)) = best[arm] else {
            continue;
        };
        // Let the elbow flare out over the near side of the desk when
        // there isn't enough room to swing it underneath the wrist.
        let pole = Vec3::new(
            [-1., 1.][arm] * rng.random_range(0.68..1.62),
            -1.,
            rng.random_range(-0.16..0.24),
        );
        let (elbow, reached) = poses::two_bone(h.joints[5 + 4 * arm], wrist, pole, upper, lower);
        if (reached - elbow).dot(direction) < 0.66 * lower {
            continue;
        }
        let mut placed = h.clone();
        if !padded::aim(
            &mut placed,
            arm,
            chest,
            [elbow, reached, reached + direction * (0.075 * s)],
        ) {
            continue;
        }
        update_bounds(&mut placed);
        if placement_clear_at_seat(scene, &placed, columns, Some(fit)) {
            return Some(placed);
        }
    }
    None
}
