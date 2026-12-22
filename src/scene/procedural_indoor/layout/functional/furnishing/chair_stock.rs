//! Bulk orders, new table sets and independently sourced replacements.
//! Match visible construction while leaving each seat its own dimensions,
//! position, wear and object seed. Select before checking the actual fit.
use super::*;
use crate::scene::procedural_indoor::{materials::Surface, objects::chairs};
use std::cell::OnceCell;

#[cfg(test)]
mod tests;

pub(super) const VERSION: u32 = chairs::DINING_FRAMES_VERSION;

#[derive(Clone, Copy)]
pub(super) struct Frame {
    pub(super) back: u8,
    pub(super) base: u8,
    pub(super) arms: bool,
    surface: Surface,
}

impl Frame {
    pub(super) fn of(o: &IndoorObject) -> Self {
        Self::at(o, VERSION)
    }

    pub(super) fn at(o: &IndoorObject, version: u32) -> Self {
        let p = chairs::parameters_at(o, version);
        Self {
            back: p.back_construction,
            base: p.base_style,
            arms: p.armrests,
            surface: p.seat_surface,
        }
    }

    pub(super) fn distance(self, other: Self) -> u8 {
        3 * u8::from(self.back != other.back)
            + 2 * u8::from(self.base != other.base)
            + u8::from(self.arms != other.arms)
    }
}

/// No meshes or new placements here. Keep the incoming seed if none of
/// the small set of offers is suitable. Stop on the first exact match.
pub(super) fn closest(
    o: &mut IndoorObject,
    r: &mut ChaCha8Rng,
    cost: impl Fn(&IndoorObject) -> Option<u8>,
) {
    let mut best = (u8::MAX, o.seed);
    for _ in 0..=8 {
        if let Some(error) = cost(o) {
            if error == 0 {
                return;
            }
            if error < best.0 {
                best = (error, o.seed);
            }
        }
        o.seed = r.random();
    }
    o.seed = best.1;
}

#[derive(Clone, Copy)]
pub(super) struct Order {
    lot: u64,
    family: u32,
    agreement: f64,
    bare: Option<bool>,
    example: Option<Frame>,
}

impl Order {
    pub(super) fn sample(room_lot: u64, table: &IndoorObject) -> Self {
        let mut room = stream(room_lot, u64::from_le_bytes(*b"SeatLots"));
        let mut set = stream(table.seed, u64::from_le_bytes(*b"TableKit"));
        let mut mix = stream(room_lot, u64::from_le_bytes(*b"MixSeats"));
        let eclectic = mix.random_range(0.0_f64..1.);
        // Some rooms are furnished in stages. Another order can be the
        // same family in another colour, or a different kind of chair.
        let second = eclectic > 0.23
            && room.random_bool(0.73)
            && set.random_bool(room.random_range(0.15..0.55));
        let timber = room.random_bool(0.5) ^ (second && room.random_bool(0.64));
        let lot = if second { room.random() } else { room_lot };
        // Draw the amount of mixing once per room, then allow some
        // variation from table to table within the same establishment.
        let agreement = if eclectic <= 0.23 {
            1.
        } else {
            (1. - eclectic.powi(3) + set.random_range(-0.19..0.07)).clamp(0., 1.)
        };
        let bare = chairs::frame_model(lot).map(|model| {
            stream(model, u64::from_le_bytes(*b"SeatTrim")).random_bool(if timber {
                0.60
            } else {
                0.70
            })
        });
        Self {
            lot,
            family: if timber { 3 } else { 4 },
            agreement,
            bare,
            example: None,
        }
    }

    /// Fit later orders to the first installed chair from this lot.
    /// Failed proposals and independently bought seats cannot set the style.
    pub(super) fn installed(&mut self, o: &IndoorObject) {
        if self.bare.is_none()
            && self.example.is_none()
            && o.variant == self.family
            && o.finish_seed == Some(self.lot)
        {
            self.example = Some(Frame::of(o));
        }
    }

    fn select(&self, o: &mut IndoorObject) {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"DineSeat"));
        if !r.random_bool(self.agreement) {
            return;
        }
        o.variant = self.family;
        o.finish_seed = Some(self.lot);
        // The supplier already fixes the frame. Only the upholstery
        // needs to match, so skip constructing the complete program.
        if let Some(bare) = self.bare {
            closest(o, &mut r, |seat| {
                (chairs::bare_seat(seat) == bare).then_some(0)
            });
            return;
        }
        let Some(goal) = self.example else { return };
        closest(o, &mut r, |candidate| {
            let actual = Frame::of(candidate);
            Some(goal.distance(actual) + 4 * u8::from(goal.surface != actual.surface))
        });
    }
}

/// Retrying a station at another offset moves the chair already chosen.
/// Never ask another station to reuse a manufactured instance.
pub(super) fn station(order: Option<Order>, variant: u32) -> impl Fn(&mut IndoorObject) {
    let selected = OnceCell::new();
    move |o| {
        o.variant = variant;
        if let Some(order) = order {
            (o.seed, o.variant, o.finish_seed) = *selected.get_or_init(|| {
                order.select(o);
                (o.seed, o.variant, o.finish_seed)
            });
        }
    }
}
