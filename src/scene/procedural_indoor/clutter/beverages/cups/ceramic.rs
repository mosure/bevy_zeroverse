//! Share the footprint between the bowl, grip and optional saucer.
use super::*;

pub(crate) const CERAMIC_FIT: u32 = 500;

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
