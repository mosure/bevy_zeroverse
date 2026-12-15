//! Additional plumbing and electrical distribution for exposed ceilings.
use super::*;

pub(super) const VERSION: u32 = 412;

pub(super) fn fit(scene: &IndoorManifest, plan: &mut CeilingInstallation, reserved: &Reservations) {
    let Some(program) = &scene.program else {
        return;
    };
    let mut plumbing = stream(scene.seed, u64::from_le_bytes(*b"RoofPipe"));
    let mut electrical = stream(scene.seed, u64::from_le_bytes(*b"RoofWire"));
    let pipe = plumbing.random_bool(0.67);
    // Give an exposed room a chance at each missing electrical system, keeping
    // the wiring budget to one additional run even when both types are absent.
    let installed = |s| {
        plan.modules
            .iter()
            .any(|m| m.system == s && m.size.xz().max_element() >= 1.5)
    };
    let wire = match (
        installed(CeilingSystem::Conduit),
        installed(CeilingSystem::CableTray),
    ) {
        (true, true) => None,
        (true, false) => Some(CeilingSystem::CableTray),
        (false, true) => Some(CeilingSystem::Conduit),
        (false, false) => Some(if electrical.random_bool(0.53) {
            CeilingSystem::CableTray
        } else {
            CeilingSystem::Conduit
        }),
    }
    .filter(|_| electrical.random_bool(0.78));
    if (!pipe && wire.is_none()) || plan.modules.len() >= MAX_MODULES {
        return;
    }
    let frame: Vec<_> = plan
        .framing
        .iter()
        .flat_map(framing::CeilingFraming::bounds)
        .collect();
    let mut cuts = Vec::new();
    for (system, rng) in [
        (pipe.then_some(CeilingSystem::UtilityPipe), &mut plumbing),
        (wire, &mut electrical),
    ] {
        let Some(system) = system else { continue };
        if program.zones.is_empty() || plan.modules.len() >= MAX_MODULES {
            break;
        }
        let finish = rng.random_range(0..12);
        let stock = stock(scene, rng, system, finish);
        let width = rng.random_range(0.19..0.45);
        let height = rng.random_range(0.13..0.27);
        let gap = rng.random_range(0.06..0.24);
        let skip = rng.random_range(0..program.zones.len());
        'bays: for zone in program
            .zones
            .iter()
            .cycle()
            .skip(skip)
            .take(program.zones.len().min(3))
        {
            let lo = zone.min + Vec2::splat(0.30);
            let extent = zone.max - Vec2::splat(0.30) - lo;
            if extent.min_element() < 1.1 || extent.max_element() < 1.65 {
                continue;
            }
            let long = usize::from(extent.y > extent.x);
            let first = if rng.random_bool(0.72) {
                long
            } else {
                1 - long
            };
            for attempt in 0..8 {
                let axis = if attempt % 2 == 0 { first } else { 1 - first };
                let across = 1 - axis;
                let mut center = lo + extent * 0.5;
                let mut size = Vec2::splat(width);
                center[across] = lo[across]
                    + width * 0.5
                    + (extent[across] - width) * rng.random_range(0.03..0.97);
                let lane = lane::Lane {
                    axis,
                    at: center[across],
                    width,
                    span: Vec2::new(lo[axis], lo[axis] + extent[axis]),
                };
                let span = lane.clear_span(
                    scene,
                    reserved,
                    &frame,
                    scene.floor_height(center) + MIN_HEADROOM_M + height + 0.08,
                    plan.modules.iter().map(CeilingModule::bounds),
                    &mut cuts,
                );
                let length = span.y - span.x;
                if length < 1.55 {
                    continue;
                }
                size[axis] = (length * rng.random_range(0.72..0.97)).clamp(1.55, 6.6);
                center[axis] = span.x
                    + size[axis] * 0.5
                    + (length - size[axis]) * rng.random_range(0.04..0.96);
                let mut candidate = resize(scene, stock.clone(), center, size, height, gap);
                ductwork::fit_below_framing(scene, &mut candidate, &frame, 0.045);
                if candidate.size.y >= 0.10 && accept(scene, plan, candidate, reserved) {
                    break 'bays;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
