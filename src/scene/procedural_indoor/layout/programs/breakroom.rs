//! Staff dining can occupy one bay of a workplace. The local activity, actual
//! floor and available seats determine how much of a lunch group fits.
use super::*;
use crate::scene::procedural_indoor::{objects::tables, program::Zone};
use rand::seq::SliceRandom;
use std::f32::consts::FRAC_PI_2;

mod pantry;
#[cfg(test)]
mod tests;

impl IndoorManifest {
    /// A soft seating area and a place to eat can share a room. Leave some
    /// bays for a sofa, a larger meeting group or the original work surfaces.
    pub(super) fn lunch_seating(
        &mut self,
        zone: &Zone,
        index: usize,
        activity: IndoorLayout,
        center: Vec2,
    ) -> bool {
        let mut r = stream(self.seed, u64::from_le_bytes(*b"LunchSet") ^ index as u64);
        let chance = match activity {
            IndoorLayout::Lounge => 0.45,
            IndoorLayout::Conference => 0.76,
            _ => 0.68,
        };
        if !r.random_bool(chance) {
            return false;
        }
        let available = (zone.max - zone.min) * 0.5 - Vec2::splat(0.85);
        if available.min_element() <= 0. {
            return false;
        }
        // Try the sampled focus first, then disperse proposals throughout
        // the leaf. Give the ordinary furnishings their turn on a tight floor.
        let yaw = zone.orientation + if r.random_bool(0.45) { FRAC_PI_2 } else { 0. };
        for attempt in 0..12 {
            let p = if attempt == 0 {
                center
            } else {
                (zone.min + zone.max) * 0.5
                    + Vec2::new(r.random_range(-1.0..1.0), r.random_range(-1.0..1.0)) * available
            };
            if self.fit_lunch_group(zone, index, p, yaw + r.random_range(-0.45..0.45), &mut r) {
                return true;
            }
        }
        false
    }

    pub(super) fn fit_lunch_group(
        &mut self,
        zone: &Zone,
        index: usize,
        p: Vec2,
        yaw: f32,
        r: &mut ChaCha8Rng,
    ) -> bool {
        let scale = zone.composition.as_ref().map_or(1., |a| a.group_scale);
        let communal = r.random_bool(0.28);
        let width = if communal {
            r.random_range(1.62..2.58)
        } else {
            r.random_range(0.77..1.48)
        };
        let high = !communal && r.random_bool(0.19);
        let height = if high {
            r.random_range(0.91..1.06)
        } else {
            r.random_range(0.71..0.79)
        };
        let size = Vec3::new(
            (width * scale).clamp(0.74, 2.80),
            height,
            r.random_range(0.72..1.06),
        );
        let Some(id) = self.add(ObjectKind::Table, Vec3::new(p.x, 0., p.y), size, yaw, r) else {
            return false;
        };
        let table = &mut self.objects[id];
        // A casual table normally has no meeting-room cable hatch.
        tables::DiningService::for_cafe(self.seed, index).lay(table);
        let tf = table.transform();
        let outline = tables::outline(table);
        // Office seat pitch includes space for keyboards and task chairs.
        // Use the smaller place setting here while retaining room-level variation.
        let pitch = (0.52 + zone.seat_pitch * 0.20 + r.random_range(-0.07..0.12)).clamp(0.60, 0.95);
        let used = ((0.52 + 0.48 * zone.occupancy) * r.random_range(0.70..1.24)).min(1.);
        let places = if !communal && r.random_bool(0.24) {
            2
        } else {
            (tables::perimeter(&outline) / pitch * used)
                .round()
                .clamp(2., 8.) as usize
        };
        let ring = assemblies::SeatPath::from_outline(&outline, r.random_range(0.45..0.56));
        let phase = r.random_range(0.0..1.0);
        let family = if high {
            r.random_range(6..=7)
        } else {
            r.random_range(2..=4)
        };
        let mut order = [0, 1, 2, 3, 4, 5, 6, 7];
        order[..places].shuffle(r);
        for &station in &order[..places] {
            let (offset, normal) =
                ring.sample(phase + (station as f32 + r.random_range(-0.11..0.11)) / places as f32);
            let pos = tf.transform_point(Vec3::new(offset.x, 0., offset.y));
            if pos.xz().cmplt(zone.min).any() || pos.xz().cmpgt(zone.max).any() {
                continue;
            }
            let stock = if !high && r.random_bool(0.16) {
                r.random_range(2..=4)
            } else {
                family
            };
            self.chair_in_family_at_surface(pos, yaw + normal, Some(stock), Some(id), r);
        }
        if self.objects.len() < id + 3 {
            self.objects.truncate(id);
            return false;
        }
        true
    }
}
