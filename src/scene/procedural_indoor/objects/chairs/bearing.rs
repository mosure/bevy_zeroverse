//! Usable bearing area on an upright seat, in the chair's local frame.
//! A resting bag may compress the shallow dish of the cushion. Keep its
//! full envelope away from the rounded edges, lumbar panel and arm carriers.
use super::*;

#[derive(Debug, Clone, Copy)]
pub(crate) struct SeatBearing {
    pub min: Vec2,
    pub max: Vec2,
    pub height: f32,
}

/// The flat base bridges the hollow in the middle. Set it between the
/// unoccupied centre and the higher bearing ring, leaving a few millimetres
/// of give at the edges. The mesh clamps dish to 20% of pad thickness.
pub(super) fn loaded_height(center: f32, dish: f32) -> f32 {
    center + 0.34 * dish
}

impl SeatBearing {
    pub(crate) fn for_chair(o: &IndoorObject, version: u32) -> Option<Self> {
        if o.kind != ObjectKind::Chair {
            return None;
        }
        match o.variant {
            // Tablet seats have an asymmetric writing surface over the pan.
            // Folded seats, stools and recliners also need a different contact.
            11 | ENSEMBLE_CHAIR => return audience::bearing(o, version),
            0..=5 | 9 => {}
            _ => return None,
        }
        let p = parameters_at(o, version);
        if p.formed_seat.is_some() {
            // Rigid contoured shells cannot yield under a flat bottom.
            return None;
        }
        let w = p.pan_width(o);
        let depth = pan_depth(o, p.seat_depth_fraction);
        let split = if p.seat_style == 2 {
            depth * p.front_bolster_fraction + 0.003
        } else {
            0.
        };
        let center = Vec2::new(0., 0.5 * split - seat::PAD_FORWARD);
        let half = Vec2::new(0.435 * w, (depth - split) * 0.416);
        let dish = p.seat_dish_m.min(0.2 * p.mounting(o, version).padding);
        let mut result = Self {
            min: center - half,
            max: center + half,
            height: loaded_height(p.seat_height_m - dish, dish),
        };
        let back = p.back_space(o, version).sides.0.z;
        result.max.y = result.max.y.min(back - 0.026);
        if p.seat_style == 1 {
            // The front third rolls off under the thighs.
            result.min.y = center.y - 0.34 * depth;
        }
        Some(result)
    }

    pub(crate) fn carries(self, chair: &IndoorObject, item: &IndoorObject, margin: f32) -> bool {
        let local = chair.transform().rotation.inverse() * (item.position - chair.position);
        let half =
            super::super::super::placement::rotated_half(item.size.xz(), item.yaw - chair.yaw);
        (local.y - self.height).abs() < 0.001
            && (local.xz() - half).cmpge(self.min + margin).all()
            && (local.xz() + half).cmple(self.max - margin).all()
    }
}
