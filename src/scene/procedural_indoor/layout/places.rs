//! Personal belongings left with a seat. Choose the product independently
//! of the available patch of floor. A failed proposal never changes the
//! furniture order, number of people or the next person's luggage.
use super::*;
use crate::scene::procedural_indoor::{
    objects::{bags, chairs::SeatBearing},
    placement::rotated_half,
};
use rand::seq::SliceRandom;
use std::f32::consts::{FRAC_PI_2, PI};

const VERSION: u32 = 499;
const EDGE: f32 = 0.009;

#[cfg(test)]
mod tests;

impl IndoorManifest {
    pub(super) fn furnish_seat_belongings(&mut self, structure: &PlacementStructure) {
        if self.generator_version < VERSION
            || self.density == 0.
            || self.clutter.selection_probability() == 0.
        {
            return;
        }
        let mut order = stream(self.seed, u64::from_le_bytes(*b"BagOrder"));
        // Keep a mixture of bare, lightly used and well attended rooms.
        let use_level = order.random_range(-0.19_f32..1.0);
        if use_level <= 0. {
            return;
        }
        let mut seats: Vec<_> = self
            .objects
            .iter()
            .filter(|s| !s.neighbor && s.kind == ObjectKind::Chair && s.solid)
            .map(|s| s.id)
            .collect();
        if seats.is_empty() {
            return;
        }
        seats.shuffle(&mut order);
        let limit = (2 + (seats.len() as f32 * use_level * 0.21).round() as usize).min(9);
        let attendance = self.humans.iter().filter(|p| !p.neighbor).count() as f32;
        let occupancy = (attendance / seats.len() as f32).min(1.);
        let activity = self.density.sqrt() * (0.22 + use_level * 0.78) * (0.70 + 0.38 * occupancy);
        let mut added = 0;
        for id in seats.into_iter().take(48) {
            let seat = &self.objects[id];
            let mut r = stream(seat.seed, u64::from_le_bytes(*b"BagPlace"));
            let amount = self.clutter.sample(r.random());
            if amount == 0. {
                continue;
            }
            let occupied = self.humans.iter().any(|h| h.chair == Some(id));
            let at_work = seat
                .interaction_target
                .is_some_and(|p| self.objects[p].kind == ObjectKind::Desk)
                || matches!(seat.variant, 10..=12);
            let fit = if at_work { 1.22 } else { 1. };
            let traffic = if occupied { 1.34 } else { 1. };
            if r.random::<f32>() >= activity * (0.23 + 0.47 * amount) * fit * traffic {
                continue;
            }
            let mut bag = self.candidate(ObjectKind::Bag, seat.position, Vec3::ZERO, 0., &mut r);
            bag.size = bags::dimensions(bags::parameters(&bag).style, &mut r);
            let separation = r.random_range(0.71_f32..1.27) + seat.size.x * 0.5;
            if self.objects.iter().any(|o| {
                o.kind == ObjectKind::Bag
                    && !o.neighbor
                    && o.position.distance_squared(seat.position) < separation * separation
            }) {
                continue;
            }
            let prefer_seat = !occupied && r.random_bool(0.75);
            if !(prefer_seat && self.try_seat_bag(seat, &mut bag, &mut r)
                || self.try_floor_bag(seat, &mut bag, &mut r, structure)
                || !prefer_seat && !occupied && self.try_seat_bag(seat, &mut bag, &mut r))
            {
                continue;
            }
            bag.variant |= bags::SEAT_BELONGING;
            self.objects.push(bag);
            added += 1;
            if added == limit {
                break;
            }
        }
    }

    fn try_seat_bag(
        &self,
        seat: &IndoorObject,
        bag: &mut IndoorObject,
        r: &mut ChaCha8Rng,
    ) -> bool {
        let Some(deck) = SeatBearing::for_chair(seat, self.generator_version) else {
            return false;
        };
        let angle = if r.random_bool(0.5) { PI } else { 0. };
        // Set the pack down at a natural angle, then try an orientation
        // parallel to the edge if the front bolster leaves little room.
        for yaw in [
            angle + r.random_range(-0.56..0.56),
            angle + r.random_range(-0.12..0.12),
        ] {
            let pad = rotated_half(bag.size.xz(), yaw) + Vec2::splat(EDGE);
            let range = deck.max - deck.min - 2. * pad;
            if range.min_element() < 0. {
                continue;
            }
            let offset = deck.min
                + pad
                + range * Vec2::new(r.random_range(0.18..0.82), r.random_range(0.16..0.89));
            bag.position =
                seat.transform()
                    .transform_point(Vec3::new(offset.x, deck.height, offset.y));
            bag.yaw = seat.yaw + yaw;
            bag.support = Some(seat.id);
            bag.solid = false;
            bag.variant |= bags::ON_SEAT;
            if self.place_unobstructed(bag, EDGE) {
                return true;
            }
        }
        bag.support = None;
        bag.solid = true;
        bag.variant &= !bags::ON_SEAT;
        false
    }

    fn try_floor_bag(
        &self,
        seat: &IndoorObject,
        bag: &mut IndoorObject,
        r: &mut ChaCha8Rng,
        structure: &PlacementStructure,
    ) -> bool {
        let sign = if r.random_bool(0.5) { 1. } else { -1. };
        let yaw = if r.random_bool(0.58) {
            FRAC_PI_2 * sign + r.random_range(-0.38..0.38)
        } else {
            r.random_range(-PI..PI)
        };
        let clearance =
            seat.size.x * 0.5 + rotated_half(bag.size.xz(), yaw).x + r.random_range(0.051..0.15);
        let along = seat.size.z * r.random_range(-0.34..0.33);
        bag.yaw = seat.yaw + yaw;
        for side in [sign, -sign] {
            let site = seat
                .transform()
                .transform_point(Vec3::new(side * clearance, 0., along));
            bag.position = site.with_y(self.floor_height(site.xz()));
            if (bag.position.y - seat.position.y).abs() < 0.015
                && self.placement_clear_with_structure(bag, 0.045, false, structure)
                && self.place_unobstructed(bag, 0.025)
            {
                bag.variant |= bags::BESIDE_SEAT;
                return true;
            }
        }
        false
    }

    pub(super) fn seat_contact(&self, o: &IndoorObject, seat: &IndoorObject, margin: f32) -> bool {
        self.generator_version >= VERSION
            && !o.solid
            && !o.neighbor
            && seat.solid
            && !seat.neighbor
            && o.support == Some(seat.id)
            && bags::on_seat(o)
            && o.variant & bags::BESIDE_SEAT == 0
            && SeatBearing::for_chair(seat, self.generator_version)
                .is_some_and(|deck| deck.carries(seat, o, margin))
    }

    pub(super) fn seat_item_clear(
        &self,
        o: &IndoorObject,
        seat: &IndoorObject,
        margin: f32,
    ) -> bool {
        self.seat_contact(o, seat, margin) && self.place_unobstructed(o, margin)
    }

    fn place_unobstructed(&self, o: &IndoorObject, margin: f32) -> bool {
        use equipment::services;
        let (lo, hi) = o.bounds();
        let overlaps =
            |(a, b): (Vec3, Vec3)| lo.cmplt(b + margin).all() && hi.cmpgt(a - margin).all();
        !self.humans.iter().any(|h| {
            !h.neighbor && (o.support.is_some() && h.chair == o.support || overlaps(h.bounds()))
        }) && self.objects.iter().all(|peer| {
            if peer.id == o.id || Some(peer.id) == o.support || peer.neighbor {
                return true;
            }
            // Wall services reserve access as well as the equipment itself.
            // A bag on the floor can block the standing area below a cabinet.
            if services::reserves_access(peer) {
                return services::clears_moved_furniture(self, peer, o, (lo, hi));
            }
            if peer.kind == ObjectKind::Cable {
                return !peer.obstacle_bounds().any(overlaps);
            }
            !overlaps(peer.bounds())
        })
    }
}
