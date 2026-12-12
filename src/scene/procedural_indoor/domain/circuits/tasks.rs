use super::*;
use crate::scene::procedural_indoor::{
    layout::{IndoorObject, ObjectKind},
    objects::public::checkout_station,
};

/// Point on the working deck, in the object's own frame.
fn work_center(o: &IndoorObject, version: u32) -> Option<Vec3> {
    use ObjectKind::*;
    match o.kind {
        Desk | Table | KitchenCounter | ServiceCounter | Lectern => Some(Vec3::Y * o.size.y),
        Workbench | LaundryFoldingTable if version >= 433 => Some(Vec3::Y * o.size.y),
        CheckoutCounter if version >= 433 => checkout_station(o).map(|s| s.task_point(o.size.x)),
        _ => None,
    }
}

/// Weight the installed work surfaces that can actually receive a ceiling
/// light. This decision is made once, before any view is sampled.
pub(super) fn assign(
    scene: &IndoorManifest,
    mounts: &[Vec3],
    ids: &[usize],
    banks: &mut [Bank],
    windows: &[DaylightOpening],
    borrowed_lux: f32,
) -> f32 {
    let program = scene.program.as_ref().unwrap();
    let deck = scene
        .envelope
        .as_ref()
        .and_then(|e| e.mezzanine.as_ref())
        .map(|m| &m.deck);
    let occupied = ((scene.target_lux - 40.) / 110.).clamp(0., 1.);
    let mut total = 0.;
    for surface in scene.objects.iter().filter(|o| !o.neighbor) {
        let Some(center) = work_center(surface, scene.generator_version) else {
            continue;
        };
        let Some(zone) = zone_at(&program.zones, surface.position.xz()) else {
            continue;
        };
        let weight = (surface.size.x * surface.size.z).sqrt();
        let span = surface.size.x.max(surface.size.z);
        let points = if span > 3.2 && surface.kind != ObjectKind::CheckoutCounter {
            &[-0.32, 0.32][..]
        } else {
            &[0.][..]
        };
        let axis = if surface.size.x > surface.size.z {
            Vec3::X
        } else {
            Vec3::Z
        };
        let frame = surface.transform();
        for &along in points {
            let point = frame.transform_point(axis * span * along + center);
            let bank = mounts
                .iter()
                .zip(ids)
                .filter_map(|(&lamp, &id)| {
                    let throw = lamp.y - point.y;
                    let delta = lamp.xz() - point.xz();
                    let distance_sq = delta.length_squared();
                    if banks[id].zone != zone || throw <= 0. || distance_sq > (2. * throw).powi(2) {
                        return None;
                    }
                    if deck.is_some_and(|d| {
                        let t = (d.height - point.y) / throw;
                        (0.0..1.).contains(&t) && d.contains(point.xz() + t * delta)
                    }) {
                        return None;
                    }
                    Some((id, distance_sq + throw * throw))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((id, _)) = bank {
                let weight = weight / points.len() as f32;
                let daylight = borrowed_lux
                    + windows
                        .iter()
                        .map(|w| w.signal(point.xz(), zone, &program.zones))
                        .sum::<f32>();
                let deficit = (1. - daylight / (0.65 * scene.target_lux)).clamp(0., 1.);
                banks[id].task_demand += weight * occupied * deficit;
                total += weight;
            }
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::layout::IndoorLayout;

    #[test]
    fn retail_and_workshop_tasks_call_the_bank_above_the_real_work_surface() {
        for (seed, layout, kind) in [
            (910011, IndoorLayout::Mixed, ObjectKind::CheckoutCounter),
            (910346, IndoorLayout::Mixed, ObjectKind::Workbench),
            (0, IndoorLayout::Laundromat, ObjectKind::LaundryFoldingTable),
        ] {
            let mut room = IndoorManifest::generate(seed, layout, 0.65, 0).unwrap();
            let o = room
                .objects
                .iter()
                .find(|o| !o.neighbor && o.kind == kind)
                .unwrap()
                .clone();
            let center = work_center(&o, room.generator_version).unwrap();
            if kind == ObjectKind::CheckoutCounter {
                assert!(center.x.abs() > 0.05 && center.y + 0.05 < o.size.y);
            }
            assert!(work_center(&o, 432).is_none());
            let point = o.transform().transform_point(center);
            room.objects.retain(|s| s.id == o.id);
            room.target_lux = 350.;
            // Both switches belong to the same zone. Only bank 1 sees the deck.
            let lamps = [point + Vec3::Y * -0.02, point + Vec3::Y * 1.5];
            let zone = zone_at(&room.program.as_ref().unwrap().zones, point.xz()).unwrap();
            let demand = |room: &IndoorManifest, borrowed| {
                let mut banks = [0, 1].map(|_| Bank {
                    zone,
                    mounts: 1,
                    center: point.xz(),
                    priority: 0.,
                    task_demand: 0.,
                    on: false,
                });
                assign(room, &lamps, &[0, 1], &mut banks, &[], borrowed);
                banks.map(|b| b.task_demand)
            };
            let dark = demand(&room, 0.);
            assert!(dark[0] == 0. && dark[1] > 0., "{kind:?} {dark:?}");
            assert_eq!(demand(&room, 500.), [0.; 2]);
            room.target_lux = 8.;
            assert_eq!(demand(&room, 0.), [0.; 2]);
        }
    }
}
