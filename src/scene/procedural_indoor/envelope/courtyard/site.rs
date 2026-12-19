//! Lot proportions and exposed edges. A court can be enclosed, have
//! framed views, or run to the edge of a terrace on one or more sides.
//! The drawing, camera mounts and light meter all read the built opening.
use super::*;
use crate::scene::procedural_indoor::domain::metric_quantiles;

pub(crate) fn room_size(seed: u64) -> Vec3 {
    let mut r = stream(seed, u64::from_le_bytes(*b"YardSpan"));
    let short = metric_quantiles(&mut r, [8.35, 8.90, 11.60, 14.68, 16.05]);
    // On a narrow site there is room for a longer run of frontage.
    // Retain small, nearly square courts and cap the serviced floor area.
    let extra = (271. / short - short).min(22.6 - short);
    let long = short + extra * metric_quantiles(&mut r, [0., 0.04, 0.49, 0.94, 1.]);
    let (x, z) = if r.random_bool(0.53) {
        (long, short)
    } else {
        (short, long)
    };
    Vec3::new(
        x,
        metric_quantiles(&mut r, [2.96, 3.12, 3.68, 4.64, 5.10]),
        z,
    )
}

pub(super) fn open_edges(seed: u64) -> [bool; 4] {
    let mut r = stream(seed, u64::from_le_bytes(*b"YardRims"));
    let right = r.random_bool(0.5);
    // Back, right, shared entrance and left. Always keep an entrance
    // gallery. A side without an eave also has no high masonry or glazing.
    match r.random_range(0..100) {
        0..45 => [false; 4],
        45..54 => [true, false, false, false],
        54..69 => [false, right, false, !right],
        69..83 => [true, right, false, !right],
        83..90 => [false, true, false, true],
        _ => [true, true, false, true],
    }
}

#[cfg(test)]
mod tests;
