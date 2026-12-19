//! Loose belongings on locker shelves. Fitted banks can have a shallow
//! second shelf. Printed volumes reserve their own compartments first.
use super::*;
use crate::scene::procedural_indoor::{
    items::sizing,
    objects::{
        bags,
        kitchen::supplies::towels,
        literature,
        public::education::{
            self,
            changing::{Deck, STORAGE_VERSION},
        },
    },
    placement::rotated_half,
};
use rand::seq::SliceRandom;
use std::f32::consts::{FRAC_PI_2, PI};

// Shuffle eligible decks across the whole room before imposing the bound.
// A long first bank or a particular row must not monopolize the belongings.
const MAX_ITEMS: usize = 20;

/// Some sessions leave a couple of things, others use most of a bank.
/// A fixed truncation of independently stocked cells would give many large
/// changing rooms the exact same number of items.
fn load_limit(amount: f32, r: &mut impl Rng) -> usize {
    let share = (0.14 + 0.86 * amount) * r.random_range(0.52..1.);
    1 + (share * (MAX_ITEMS - 1) as f32).round() as usize
}

/// Try one alternative when a compartment is too narrow, shallow or low.
/// In particular a bottle should not be the only fallback for a wide bag.
fn stock(deck: &Deck, changing: bool, r: &mut impl Rng) -> &'static [ObjectKind] {
    use ObjectKind::*;
    if deck.upper || deck.lo.y > 1.55 {
        return &[KitchenTowel];
    }
    let draw = r.random_range(0..100);
    if changing {
        match draw {
            0..40 => &[Bag, KitchenTowel],
            40..51 => &[Bag, StorageBox],
            51..78 => &[KitchenTowel, StorageBox],
            78..90 => &[StorageBox, KitchenTowel],
            _ => &[WaterBottle],
        }
    } else {
        match draw {
            0..30 => &[Bag, Notebook],
            30..47 => &[Bag, StorageBox],
            47..59 => &[Bag, WaterBottle],
            59..78 => &[StorageBox, Notebook],
            78..91 => &[Notebook, StorageBox],
            _ => &[WaterBottle],
        }
    }
}

impl IndoorManifest {
    pub(super) fn furnish_locker_shelves(&mut self) {
        if self.generator_version < STORAGE_VERSION || self.density <= 0. {
            return;
        }
        let mut banks = self
            .objects
            .iter()
            .filter(|o| !o.neighbor && o.kind == ObjectKind::Locker)
            .peekable();
        if banks.peek().is_none() {
            return;
        }
        let amount = self
            .clutter
            .sample(self.seed ^ u64::from_le_bytes(*b"ClubGear"));
        if amount == 0. {
            return;
        }
        let mut choices = Vec::new();
        for o in banks {
            let locker = education::parameters_at(o, self.generator_version);
            let changing = o.variant & education::CHANGING != 0;
            let use_rate = if changing {
                0.16 + locker.contents_probability
            } else {
                // Available space already falls as book stock increases.
                0.72
            };
            let activity = (0.11 + 0.87 * amount) * (0.46 + 0.54 * self.density) * use_rate;
            for deck in locker.free_decks(o) {
                let key = ((deck.bay as u64) << 8) | ((deck.tier as u64) << 1) | deck.upper as u64;
                let mut r = stream(o.seed, u64::from_le_bytes(*b"PackSlot") ^ key);
                let reach = if changing { 1.85 } else { 1.55 };
                // Behind closed steel only the narrow vents provide a view.
                // Leave most of that geometry budget for open compartments.
                let weight = if locker.front == 0 && !locker.bays[deck.bay].open[deck.tier] {
                    0.32
                } else {
                    1.
                };
                if deck.lo.y < reach && r.random::<f32>() < activity * weight {
                    choices.push((o.id, deck, r.random::<u64>()));
                }
            }
        }
        let mut order = stream(self.seed, u64::from_le_bytes(*b"GearList"));
        let limit = self.objects.len() + load_limit(amount, &mut order);
        choices.shuffle(&mut order);
        for (id, mut deck, seed) in choices {
            if self.objects.len() == limit {
                break;
            }
            let support = &self.objects[id];
            let mut r = stream(seed, 0);
            let changing = support.variant & education::CHANGING != 0;
            let Some(item) = stock(&deck, changing, &mut r)
                .iter()
                .find_map(|&kind| self.locker_item(support, deck, kind, &mut r))
            else {
                continue;
            };

            // A bottle sometimes sits beside a pack or towel. Place it on
            // the larger unoccupied strip, entirely within this very shelf.
            let companion = !deck.upper
                && matches!(item.kind, ObjectKind::Bag | ObjectKind::KitchenTowel)
                && deck.lo.y <= 1.55
                && self.objects.len() + 1 < limit
                && r.random::<f32>() < 0.10 + 0.41 * amount;
            if companion {
                let x = support
                    .transform()
                    .compute_affine()
                    .inverse()
                    .transform_point3(item.position)
                    .x;
                let width = rotated_half(item.size.xz(), item.yaw - support.yaw).x;
                if x < (deck.lo.x + deck.hi.x) * 0.5 {
                    deck.lo.x = x + width + 0.01;
                } else {
                    deck.hi.x = x - width - 0.01;
                }
            }
            self.objects.push(item);
            if companion {
                if let Some(bottle) =
                    self.locker_item(&self.objects[id], deck, ObjectKind::WaterBottle, &mut r)
                {
                    self.objects.push(bottle);
                }
            }
        }
    }

    fn locker_item(
        &self,
        support: &IndoorObject,
        deck: Deck,
        kind: ObjectKind,
        r: &mut ChaCha8Rng,
    ) -> Option<IndoorObject> {
        let mut o = self.candidate(kind, support.position, Vec3::ZERO, 0., r);
        o.support = Some(support.id);
        o.solid = false;
        match kind {
            ObjectKind::WaterBottle | ObjectKind::StorageBox | ObjectKind::Notebook => {
                o.size = sizing::loose(kind, r)?;
                if kind == ObjectKind::Notebook && literature::parameters(&o).opened {
                    return None;
                }
            }
            ObjectKind::Bag => o.size = bags::dimensions(bags::parameters(&o).style, r),
            ObjectKind::KitchenTowel => {
                o.size = Vec3::new(
                    r.random_range(0.18..0.30),
                    r.random_range(0.022..0.055),
                    r.random_range(0.15..0.25),
                );
                towels::dress_changing_towel(&mut o);
            }
            _ => return None,
        }
        if deck.lo.y + o.size.y + SHELF_PLACEMENT_MARGIN_M > deck.hi.y {
            return None;
        }
        // A wide bag can go in end first. Never compress a product to fit.
        let face = if r.random_bool(0.26) { PI } else { 0. };
        let turn = if r.random_bool(0.5) {
            FRAC_PI_2
        } else {
            -FRAC_PI_2
        };
        let options = if r.random_bool(0.26) {
            [turn, 0.]
        } else {
            [0., turn]
        };
        for angle in options {
            o.yaw = support.yaw + face + angle + r.random_range(-0.24..0.24);
            let edge = rotated_half(o.size.xz(), o.yaw - support.yaw)
                + Vec2::splat(SHELF_PLACEMENT_MARGIN_M + 0.001);
            let lo = deck.lo.xz() + edge;
            let hi = deck.hi.xz() - edge;
            if lo.cmpge(hi).any() {
                continue;
            }
            o.position = support.transform().transform_point(Vec3::new(
                r.random_range(lo.x..hi.x),
                deck.lo.y,
                r.random_range(lo.y..hi.y),
            ));
            // This is already a point inside a sampled free deck. Reuse it
            // here. Validation reconstructs the deck from the public record.
            if self.prop_clear_on(&o, support, SHELF_PLACEMENT_MARGIN_M, PropSurface::Locker) {
                return Some(o);
            }
        }
        None
    }

    pub(super) fn locker_contact(
        &self,
        o: &IndoorObject,
        support: &IndoorObject,
        margin: f32,
    ) -> bool {
        if self.generator_version < STORAGE_VERSION
            || support.kind != ObjectKind::Locker
            || !support.supports_item(o.kind)
            || o.support != Some(support.id)
        {
            return false;
        }
        let p = support
            .transform()
            .compute_affine()
            .inverse()
            .transform_point3(o.position);
        let half = rotated_half(o.size.xz(), o.yaw - support.yaw) + Vec2::splat(margin);
        let locker = education::parameters_at(support, self.generator_version);
        let fits = locker.free_decks(support).any(|deck| {
            (p.y - deck.lo.y).abs() <= 0.002
                && p.y + o.size.y + margin <= deck.hi.y
                && (p.xz() - half).cmpge(deck.lo.xz()).all()
                && (p.xz() + half).cmple(deck.hi.xz()).all()
        });
        fits
    }
}

#[cfg(test)]
mod tests;
