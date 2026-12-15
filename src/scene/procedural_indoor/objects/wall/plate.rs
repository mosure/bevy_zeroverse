//! Faceplate dimensions and device positions on the same mounting box.
use super::*;

pub(crate) const VERSION: u32 = 346;
// Multiples of three preserve the electrical convention used by cable routing.
const SLOT_STRIDE: u32 = 3072;

pub(crate) fn record(variant: u32, slots: usize) -> u32 {
    debug_assert!((1..=3).contains(&slots) && variant < SLOT_STRIDE);
    variant + slots as u32 * SLOT_STRIDE
}

pub(crate) fn slots(variant: u32) -> Option<usize> {
    let count = variant / SLOT_STRIDE;
    ((1..=3).contains(&count) && matches!(variant % SLOT_STRIDE, 768..=770 | 900..=917))
        .then_some(count as usize)
}

pub(crate) fn base(variant: u32) -> u32 {
    if slots(variant).is_some() {
        variant % SLOT_STRIDE
    } else {
        variant
    }
}

/// Single-plate width and height from a room's product stock.
/// Service/oversize plates add border without moving the fixed device centers.
pub(crate) fn stock(standard: u32, trim: f32) -> Vec2 {
    use super::super::super::domain::metric_quantile;
    match standard {
        0 => {
            let extra = metric_quantile(trim, [-0.001, 0., 0.0015, 0.011, 0.019]);
            Vec2::new(0.06985 + extra, 0.1143 + extra)
        }
        1 => {
            let side = metric_quantile(trim, [0.076, 0.080, 0.082, 0.089, 0.095]);
            Vec2::splat(side)
        }
        _ => {
            let side = metric_quantile(trim, [0.082, 0.085, 0.086, 0.090, 0.095]);
            Vec2::splat(side)
        }
    }
}

pub(crate) fn box_pitch(standard: u32) -> f32 {
    [0.04604, 0.071, 0.060][(standard % 3) as usize]
}

pub(crate) fn sample_slots(standard: u32, kind: ObjectKind, r: &mut impl Rng) -> usize {
    let (single, double_or_less) = match (kind, standard) {
        (ObjectKind::LightSwitch, _) => (64, 93),
        (ObjectKind::WallOutlet, 0) => (79, 97),
        (ObjectKind::WallOutlet, 2) => (33, 97),
        _ => (65, 94),
    };
    match r.random_range(0..100) {
        x if x < single => 1,
        x if x < double_or_less => 2,
        _ => 3,
    }
}

pub(crate) fn case_width(standard: u32, kind: ObjectKind, single: f32, slots: usize) -> f32 {
    if standard == 2 && kind == ObjectKind::LightSwitch {
        single
    } else {
        single + (slots - 1) as f32 * box_pitch(standard)
    }
}

/// Three-pin outlets occupy separate bays. Several light rockers of the same
/// convention can share one square box. Bound their centers to its actual width.
pub(super) fn module_pitch(o: &IndoorObject, count: usize, width: f32) -> f32 {
    let fraction = width / count as f32;
    if slots(o.variant).is_none() || (o.variant % 3 == 2 && o.kind == ObjectKind::LightSwitch) {
        return fraction;
    }
    box_pitch(o.variant % 3).min(fraction)
}
