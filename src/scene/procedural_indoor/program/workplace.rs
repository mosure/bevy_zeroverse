//! A workplace activity bay can share continuous floor with its neighbor.
use super::{
    activity::ActivityMix, furnishing::FurnishingField, partition::access::passage_preference,
    region::clipped_area, stream, IndoorLayout, IndoorManifest, IndoorProgram, Partition,
    PartitionAccess,
};
use crate::scene::procedural_indoor::envelope::polygon;
use bevy::prelude::*;
use rand::{
    distr::{weighted::WeightedIndex, Distribution},
    Rng,
};

pub(super) const INTRODUCED: u32 = 408;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod optical;
#[cfg(test)]
mod tests;

impl IndoorProgram {
    pub(crate) fn arrange_workplace(
        &mut self,
        seed: u64,
        layout: IndoorLayout,
        size: Vec3,
        outline: &[Vec2],
        entry_x: Option<f32>,
    ) {
        if self.zones.len() < 2 || !IndoorLayout::OFFICE_PROFILES.contains(&layout) {
            return;
        }
        // The recursive split always leaves the low-X/low-Z corner at index
        // zero. Keep the sampled activity counts, but decouple use from that
        // implementation detail. Sample usable floor, including corner cuts.
        if self.zones.iter().any(|z| z.activity != layout) {
            let mut rng = stream(seed, u64::from_le_bytes(*b"HostBays"));
            let front = size.z * 0.5;
            let prefer_entry = layout == IndoorLayout::Reception && rng.random_bool(0.84);
            let weights = self.zones.iter().map(|z| {
                let area = clipped_area(outline, z.min, z.max);
                let on_arrival =
                    z.max.y == front && entry_x.is_none_or(|x| (z.min.x..=z.max.x).contains(&x));
                area.sqrt() * if prefer_entry && on_arrival { 12. } else { 1. }
            });
            if let Ok(distribution) = WeightedIndex::new(weights) {
                let host = distribution.sample(&mut rng);
                let other = self.zones[host].activity;
                if other != layout {
                    for (i, activity) in [(0, other), (host, layout)] {
                        let zone = &mut self.zones[i];
                        zone.activity = activity;
                        zone.composition = Some(ActivityMix::sample(seed, i, activity));
                        zone.furnishing = Some(FurnishingField::sample(seed, i, activity));
                    }
                }
            }
        }
        if passage_preference(layout).is_some() {
            self.sample_shared_passages(seed, size.y);
        }
    }

    pub(crate) fn open_workplace_fronts(
        &mut self,
        seed: u64,
        layout: IndoorLayout,
        outline: &[Vec2],
    ) {
        if self.partitions.is_empty() || passage_preference(layout).is_none() {
            return;
        }
        let mut rng = stream(seed, u64::from_le_bytes(*b"PlanOpen"));
        let openness = rng.random_range(0.24..0.94);
        self.partitions.retain_mut(|wall| {
            // Only a whole frontage shared by two compatible uses can already
            // have a cased opening. Keep private rooms and T-junctions intact.
            if wall.access != PartitionAccess::OpenPassage {
                return true;
            }
            let draw: f32 = rng.random();
            if draw >= openness {
                return true;
            }
            let center = wall.position(wall.door_center, 0.).xz();
            let width = (0.58 * wall.door_width).clamp(1.05, 1.60);
            let aisle = Rect::from_center_size(center, wall.size(width, 0., 1.55).xz());
            if !polygon::box_inside(outline, aisle.min, aisle.max, 0.10) {
                return true;
            }
            if draw < 0.54 * openness {
                self.shared_aisles.push(aisle);
                return false;
            }
            // A full-height return grows from an actual perimeter wall. Keep
            // the entire former portal and its approach between the two bays.
            let margin = wall.door_width * 0.5 + 0.22;
            let sides = [
                (wall.start, wall.door_center - margin - wall.start),
                (wall.end, wall.end - wall.door_center - margin),
            ];
            let first = usize::from(rng.random_bool(0.5));
            for side in [first, 1 - first] {
                let (end, available) = sides[side];
                let max = available.min((wall.end - wall.start) * 0.62);
                if max <= 1.05 {
                    continue;
                }
                let point = wall.position(end, 0.).xz();
                if polygon::edges(outline).all(|(a, b)| polygon::point_segment(point, a, b) > 0.002)
                {
                    continue;
                }
                let length = rng.random_range(1.05..max);
                let span = if side == 0 {
                    (end, end + length)
                } else {
                    (end - length, end)
                };
                *wall = Partition::solid(wall.axis, wall.coordinate, span, wall.thickness);
                self.shared_aisles.push(aisle);
                break;
            }
            true
        });
    }
}

impl IndoorManifest {
    /// Place a program's signature furniture in a bay assigned to that use.
    /// The reconstruction region is chosen separately after furnishing.
    pub(crate) fn activity_room_bounds(&self) -> (Vec2, Vec2) {
        let Some(program) = &self.program else {
            return self.primary_room_bounds();
        };
        if self.generator_version < INTRODUCED || program.zones.len() < 2 {
            return self.primary_room_bounds();
        }
        let entry = Vec2::new(self.door_x, self.room_size.z * 0.5);
        program
            .zones
            .iter()
            .filter(|z| z.activity == self.layout)
            .map(|z| {
                let area = self.envelope.as_ref().map_or_else(
                    || f64::from((z.max - z.min).element_product()),
                    |e| clipped_area(&e.footprint, z.min, z.max),
                );
                let arrival = self.layout == IndoorLayout::Reception
                    && entry.cmpge(z.min).all()
                    && entry.cmple(z.max).all();
                (z, arrival, area)
            })
            .filter(|(_, _, a)| *a > 0.)
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.total_cmp(&b.2)))
            .map_or_else(|| self.primary_room_bounds(), |(z, _, _)| (z.min, z.max))
    }
}
