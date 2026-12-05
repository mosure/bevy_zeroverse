//! Fit a visible HVAC trunk where the ordinary service lanes left an exposed bay bare.
use super::*;
use crate::scene::procedural_indoor::program::Zone;
#[cfg(test)]
mod tests;

pub(super) const VERSION: u32 = 411;
const MIN_TRUNK_DEPTH: f32 = 0.20;

fn trunk_span(zone: &Zone) -> f32 {
    ((zone.max - zone.min).max_element() * 0.40).clamp(1.65, 4.20)
}

fn serves(zone: &Zone, m: &CeilingModule) -> bool {
    matches!(
        m.system,
        CeilingSystem::RoundDuct | CeilingSystem::RectangularDuct
    ) && m.center.xz().cmpge(zone.min).all()
        && m.center.xz().cmple(zone.max).all()
        && m.size.xz().max_element() >= trunk_span(zone)
        && m.size.xz().min_element() >= 0.38
        && m.size.y >= MIN_TRUNK_DEPTH
}

pub(super) fn fit_missing_runs(
    scene: &IndoorManifest,
    plan: &mut CeilingInstallation,
    reserved: &Reservations,
) {
    // Some exposed rooms have no overhead air distribution. Preserve their ordinary
    // service layout and keep this decision independent of finishes and furnishings.
    if plan.modules.len() >= MAX_MODULES
        || !stream(scene.seed, u64::from_le_bytes(*b"RoofHVAC")).random_bool(0.94)
    {
        return;
    }
    let Some(program) = &scene.program else {
        return;
    };
    let mut bays: Vec<_> = program
        .zones
        .iter()
        .enumerate()
        .filter(|(_, z)| {
            let extent = z.max - z.min;
            extent.min_element() >= 1.65
                && extent.max_element() >= 2.50
                && !plan.modules.iter().any(|m| serves(z, m))
        })
        .collect();
    if bays.is_empty() {
        return;
    }
    bays.sort_by(|(_, a), (_, b)| {
        (b.max - b.min)
            .element_product()
            .total_cmp(&(a.max - a.min).element_product())
    });
    let structure: Vec<_> = plan
        .framing
        .iter()
        .flat_map(framing::CeilingFraming::bounds)
        .collect();
    let mut fitted = 0;
    for (index, zone) in bays.into_iter().take(4) {
        let mut rng = stream(scene.seed, u64::from_le_bytes(*b"DuctBays") ^ index as u64);
        if fit_bay(scene, plan, reserved, &structure, zone, &mut rng) {
            fitted += 1;
            if fitted == 2 || plan.modules.len() == MAX_MODULES {
                break;
            }
        }
    }
}

fn fit_bay(
    scene: &IndoorManifest,
    plan: &mut CeilingInstallation,
    reserved: &Reservations,
    structure: &[(Vec3, Vec3)],
    zone: &Zone,
    rng: &mut impl Rng,
) -> bool {
    let lo = zone.min + Vec2::splat(0.30);
    let extent = zone.max - Vec2::splat(0.30) - lo;
    let long = usize::from(extent.y > extent.x);
    let system = if rng.random_bool(0.55) {
        CeilingSystem::RoundDuct
    } else {
        CeilingSystem::RectangularDuct
    };
    let width = rng.random_range(0.58_f32..1.04);
    let depth = rng.random_range(0.40..0.73);
    let gap = rng.random_range(0.06..0.21);
    let frame_gap = rng.random_range(0.035..0.12);
    let finish = rng.random_range(0..12);
    let stock = stock(scene, rng, system, finish);
    let mut lanes = [0, 1, 2, 3, 4, 5];
    lanes.shuffle(rng);
    let required = trunk_span(zone);
    let mut cuts = Vec::new();
    // Try both directions, then a shorter major-axis run. Each retry moves the
    // center too, so one fixture or soffit cannot veto a whole service bay.
    let first = if extent[1 - long] >= required && rng.random_bool(0.24) {
        1 - long
    } else {
        long
    };
    for (pass, axis) in [first, 1 - first, long, 1 - long].into_iter().enumerate() {
        let compact = pass >= 2;
        let min_length = if compact {
            required.min(1.85)
        } else {
            required.min(2.65)
        };
        if extent[axis] < min_length {
            continue;
        }
        let across = 1 - axis;
        for lane in lanes {
            let mut size = Vec2::ZERO;
            size[across] = (if compact { width * 0.73 } else { width }).min(extent[across] * 0.45);
            let mut center = lo + extent * 0.5;
            let phase = (lane as f32 + rng.random_range(0.06..0.94)) / lanes.len() as f32;
            center[across] =
                lo[across] + size[across] * 0.5 + (extent[across] - size[across]) * phase;
            let span = lane::Lane {
                axis,
                at: center[across],
                width: size[across],
                span: Vec2::new(lo[axis], lo[axis] + extent[axis]),
            }
            .clear_span(
                scene,
                reserved,
                structure,
                scene.floor_height(center) + MIN_HEADROOM_M + MIN_TRUNK_DEPTH + frame_gap,
                std::iter::empty(),
                &mut cuts,
            );
            let length = span.y - span.x;
            if length < min_length {
                continue;
            }
            let fraction = if compact {
                rng.random_range(0.48..0.76)
            } else {
                rng.random_range(0.76..0.98)
            };
            size[axis] = (length * fraction).max(min_length);
            center[axis] =
                span.x + size[axis] * 0.5 + (length - size[axis]) * rng.random_range(0.04..0.96);
            let mut m = resize(scene, stock.clone(), center, size, depth, gap);
            fit_below_framing(scene, &mut m, structure, frame_gap);
            if m.size.y >= MIN_TRUNK_DEPTH && accept(scene, plan, m, reserved) {
                return true;
            }
        }
    }
    false
}

pub(super) fn fit_below_framing(
    scene: &IndoorManifest,
    m: &mut CeilingModule,
    structure: &[(Vec3, Vec3)],
    gap: f32,
) {
    let (lo, hi) = m.body_bounds();
    // Match the padded member bounds used for collision admission. A deep
    // rafter elsewhere in the room has no bearing on this run's elevation.
    let underside = structure
        .iter()
        .filter(|(a, b)| {
            a.xz().cmplt(hi.xz() + Vec2::splat(0.009)).all()
                && b.xz().cmpgt(lo.xz() - Vec2::splat(0.009)).all()
        })
        .map(|(a, _)| a.y - gap)
        .fold(hi.y, f32::min);
    if underside < hi.y {
        m.size.y = m.size.y.min(available_drop(
            scene,
            underside,
            lo.xz(),
            hi.xz(),
            MIN_HEADROOM_M + 0.01,
        ));
        m.center.y = underside - m.size.y * 0.5;
    }
}
