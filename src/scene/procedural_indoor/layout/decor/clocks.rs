//! The same local time can be useful in a second space or on the far
//! side of a hall. Two dials over the same seating group seldom are.
use super::*;

pub(super) const VERSION: u32 = 566;

/// Sample the centre of the dial above the local floor, then convert to
/// the object base. Keep one draw per proposal, as for the other mounts.
/// Leave room for both low eye-level clocks and large elevated hall clocks.
pub(super) fn mount(floor: f32, roof: f32, size: Vec3, rng: &mut ChaCha8Rng) -> Option<f32> {
    let half = size.y * 0.5;
    let top = (roof - floor - 0.30 - half).min(2.21 + size.y * 2.50);
    let bottom = 1.29_f32;
    if top < bottom + 0.20 {
        return None;
    }
    let t = rng.random::<f32>();
    let span = top - bottom;
    let a = (0.42_f32).min(0.38 * span);
    let b = (0.99_f32).min(0.84 * span);
    let height = if t < 0.12 {
        a * t / 0.12
    } else if t < 0.85 {
        a + (b - a) * ((t - 0.12) / 0.73)
    } else {
        b + (span - b) * ((t - 0.85) / 0.15)
    };
    Some(floor + bottom + height - half)
}

/// Compare the sectors served by previously admitted clocks. A partition
/// must cross the actual span between the dials. An imaginary continuation
/// of a short divider should not justify a duplicate.
fn separated(room: &IndoorManifest, a: Vec2, b: Vec2) -> bool {
    room.program.as_ref().is_some_and(|program| {
        program.partitions.iter().any(|p| {
            let d = a[p.axis] - p.coordinate;
            let e = b[p.axis] - p.coordinate;
            if d * e >= 0. {
                return false;
            }
            let along = a.lerp(b, d / (d - e))[1 - p.axis];
            (p.start..=p.end).contains(&along)
        })
    })
}

pub(super) fn serves_new_space(room: &IndoorManifest, candidate: &IndoorObject) -> bool {
    let pos = candidate.position.xz();
    room.objects
        .iter()
        .filter(|o| o.kind == ObjectKind::Clock && !o.neighbor)
        .all(|o| {
            let other = o.position.xz();
            if separated(room, pos, other) {
                return true;
            }
            // A small dial serves a shorter range. Favour opposing sightlines
            // over additional clocks facing the same readers.
            let facing = (o.yaw - candidate.yaw).cos();
            let reach = 4.8 + 6. * o.size.y.min(candidate.size.y);
            let minimum = if facing > 0.70 {
                2.1 * reach
            } else if facing > -0.25 {
                1.32 * reach
            } else {
                reach
            };
            pos.distance_squared(other) >= minimum * minimum
        })
}

#[cfg(test)]
mod tests;
