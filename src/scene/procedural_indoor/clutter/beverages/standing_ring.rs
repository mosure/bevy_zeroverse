//! A pressed base has a small recess inside the edge that bears its weight.
//! Sample the die by manufacturing lot. Emptying a glass or changing the
//! drink inside it must not change the outline that rests on the table.
use super::*;

pub(super) struct Ring {
    recess: f32,
    inset: f32,
    slope: f32,
    roll: f32,
}

impl Ring {
    pub(super) fn new(o: &IndoorObject, version: u32) -> Option<Self> {
        if version < PRESSED_GLASS {
            return None;
        }
        let mut r = stream(
            o.finish_seed.unwrap_or(o.seed),
            u64::from_le_bytes(*b"BaseRing"),
        );
        Some(Self {
            recess: r.random_range(0.00072..0.0036),
            inset: r.random_range(0.58..0.89),
            slope: r.random_range(0.29..0.88),
            roll: r.random_range(0.22..0.74),
        })
    }

    /// Keep a generous solid floor under the bowl. No face of the
    /// underside is coplanar with the supporting surface.
    pub(super) fn underside(&self, radius: f32, floor: f32) -> [(f32, f32); 3] {
        let rise = self.recess.min(floor * 0.49);
        [
            (0., rise),
            (radius * self.inset, rise * self.slope),
            (radius, 0.),
        ]
    }

    /// Round the outside of the heel without moving the bearing edge
    /// or the first ring of the side wall. Stay outside the original
    /// straight taper, keeping the full thickness around the bore.
    pub(super) fn heel(&self, foot: f32, (radius, height): (f32, f32)) -> (f32, f32) {
        let t = self.roll;
        let progress = if radius > foot { t * (2. - t) } else { t * t };
        (foot + (radius - foot) * progress, height * t)
    }
}
