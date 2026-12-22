//! Share the footprint between the bowl, grip and optional saucer.
use super::*;

pub(crate) const CERAMIC_FIT: u32 = 500;
pub(crate) const PUT_AWAY: u32 = 573;
pub(super) const FORM_STREAM: u64 = u64::from_le_bytes(*b"CupBuild");
// Mugs put away on a pantry shelf are empty and have no saucer.
const STORED_MUG: u32 = 1 << 8;

pub(super) fn handle_heading(r: &mut impl Rng) -> f32 {
    r.random_range(-0.40..0.40) + if r.random_bool(0.5) { PI } else { 0. }
}

pub(super) fn rim_down(lot: u64) -> bool {
    stream(lot, u64::from_le_bytes(*b"CupDrain")).random_bool(0.26)
}

/// A neat set keeps the line chosen when the shelf was stocked. Else
/// sample which way each handle points, favouring the accessible side.
/// Return yaw relative to the shelf, whose front is local +Z.
pub(crate) fn shelf_heading(o: &IndoorObject, alignment: f32, version: u32) -> Option<f32> {
    let lot = stored_lot(o, version)?;
    if version < PUT_AWAY
        || stream(lot, u64::from_le_bytes(*b"CupOrder")).random::<f32>() < 0.18 + 0.34 * alignment
    {
        return None;
    }
    let mut r = stream(o.seed, u64::from_le_bytes(*b"CupPlace"));
    let angle = r.random_range(-0.48..1.46);
    let target = if r.random_bool(0.5) {
        angle
    } else {
        PI - angle
    };
    let built = handle_heading(&mut stream(lot, FORM_STREAM));
    Some((built - target + PI).rem_euclid(TAU) - PI)
}

pub(crate) fn store(o: &mut IndoorObject, lot: u64) {
    debug_assert_eq!(o.kind, ObjectKind::Mug);
    o.variant = STORED_MUG;
    o.finish_seed = Some(lot);
    fit_height(o);
}

pub(in super::super) fn stored_lot(o: &IndoorObject, version: u32) -> Option<u64> {
    if version >= 567 && o.kind == ObjectKind::Mug && o.variant == STORED_MUG {
        o.finish_seed
    } else {
        None
    }
}

pub(in super::super) fn ceramic_profile(
    o: &IndoorObject,
    p: &mut BeverageProgram,
    r: &mut impl Rng,
) {
    // A small place setting is more likely to get a bare mug. Avoid a single
    // diameter at which every coffee station switches to a saucer.
    if p.style >= 3 && o.size.x.min(o.size.z) < r.random_range(0.070..0.100) {
        p.style -= 3;
    }
    let saucer = p.style >= 3;
    // Keep the rim and belly related so a flared lip does not sit on a
    // bottle neck. Reserve the diameter at the widest part of the bowl.
    p.taper = r.random_range(if saucer { 0.98..1.32 } else { 0.88..1.19 });
    p.belly_fraction = 1. + (p.taper - 1.) * p.belly_height + r.random_range(-0.055..0.135);
    let radius = r.random_range(if saucer { 0.303..0.370 } else { 0.404..0.477 });
    p.cup_radius_fraction = radius / p.taper.max(p.belly_fraction).max(1.);
}

/// The worktop proposal includes the handle and occasionally a saucer.
/// Keep its footprint, but compress the high tail of the *bowl* proportions
/// within its reserved space so annotations and the mesh agree on height.
pub(crate) fn fit_height(o: &mut IndoorObject) {
    let width = o.size.x.min(o.size.z);
    let aspect = o.size.y / width;
    let ratio = if parameters(o).style >= 3 {
        let tall = (aspect - 0.55).max(0.);
        0.47 + tall / (1.8 + 1.35 * tall)
    } else {
        let tall = (aspect - 0.80).max(0.);
        0.80 + tall / (1. + 0.62 * tall)
    };
    o.size.y = o.size.y.min(width * ratio);
}

/// Leave room inside a small loop without stretching the handle all the
/// way to the edge of a broad saucer.
pub(super) fn handle_reach(usable: f32, gauge: f32, r: &mut impl Rng) -> f32 {
    let high = usable.min(0.039 + gauge);
    let low = (0.016 + gauge).min(high * 0.95);
    low + (high - low) * r.random::<f32>()
}
