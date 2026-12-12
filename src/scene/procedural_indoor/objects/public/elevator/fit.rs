use super::*;
use crate::scene::procedural_indoor::domain::metric_quantiles;

/// Fit a passenger entrance to its available pockets. Every full-width leaf
/// must park behind a jamb, including in the minimum-size masonry core.
pub(super) fn entrance_and_rail(seed: u64, car: Vec3, p: &mut ElevatorProgram) {
    let mut rng = stream(seed, u64::from_le_bytes(*b"LiftSize"));
    let fixed_jamb = if p.opening_side < 0. {
        -p.portal_right
    } else {
        p.portal_left
    };
    let span = if p.centered { 0.92 } else { 0.46 - fixed_jamb };
    let pocket_limit = |n: usize| span * car.x * n as f32 / (n + 1) as f32 - 0.004;
    if p.centered && p.leaves_per_side == 1 && pocket_limit(1) < 0.89 {
        p.leaves_per_side = 2;
    }
    let max = pocket_limit(p.leaves_per_side).min(1.32);
    let min = 0.80_f32.min(0.94 * max);
    let width =
        (min + (max - min) * metric_quantiles(&mut rng, [0., 0.13, 0.48, 0.86, 1.])) / car.x;
    (p.portal_left, p.portal_right) = if p.centered {
        (-width * 0.5, width * 0.5)
    } else if p.opening_side < 0. {
        (-fixed_jamb - width, -fixed_jamb)
    } else {
        (fixed_jamb, fixed_jamb + width)
    };

    // Allow a real transom and car lining above the lintel. Catalog cars have
    // at least a 2.50 m enclosure, independent of the room or shaft height.
    let headroom = metric_quantiles(&mut rng, [2.03, 2.065, 2.125, 2.235, 2.29]);
    p.portal_top = (p.threshold + headroom / car.y).min(0.935);
    p.rail_radius_m = rng.random_range(0.016..0.022);
    p.rail_wall_gap_m = Some(rng.random_range(0.038..0.053));
    let grip_top = metric_quantiles(&mut rng, [0.865, 0.88, 0.90, 0.925, 0.965]);
    p.rail_height = p.threshold + (grip_top - p.rail_radius_m) / car.y;
}
