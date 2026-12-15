//! Keep the public aisle, service frontage and staff entrance connected.
use super::*;

pub(super) const STAFF_TURN_M: f32 = 0.82;
const CROSSING_M: f32 = 0.76;

impl IndoorManifest {
    /// Check both ends against the actual companion fixture and columns,
    /// including the corner where a server steps out from behind the bar.
    pub(super) fn staff_turn(
        &self,
        index: usize,
        counter: &IndoorObject,
        structure: &[(Vec3, Vec3)],
    ) -> Option<Reservation> {
        let p = &self.functional_programs()[index];
        let front = guest_access(p.activity, counter)?;
        let back = staff_access(counter);
        let Front { along, .. } = Front::of(counter);
        let left = front.min[along] - p.min[along];
        let right = p.max[along] - front.max[along];
        [left > right, left <= right].into_iter().find_map(|low| {
            let mut gap = Reservation {
                role: ReservationRole::EquipmentAccess,
                min: front.min.min(back.min),
                max: front.max.max(back.max),
            };
            let at = if low {
                front.min[along] - STAFF_TURN_M
            } else {
                front.max[along]
            };
            gap.min[along] = at;
            gap.max[along] = at + STAFF_TURN_M;
            self.clear_front(p, &gap, counter.position.y, structure)
                .then_some(gap)
        })
    }

    pub(super) fn connect_station(&mut self, index: usize, counter: &IndoorObject) {
        let p = &self.functional_programs()[index];
        let Some(front) = guest_access(p.activity, counter) else {
            return;
        };
        let structure = self.columns();
        let clear = |r: &Reservation| self.clear_front(p, r, counter.position.y, &structure);
        let turn = self.staff_turn(index, counter, &structure);
        let frame = Front::of(counter);
        // Keep signs and side bins from closing the path between an order
        // point and its associated pastry case or tray return.
        let link = p
            .reservations
            .iter()
            .filter(|r| r.role == ReservationRole::Browsing && **r != front)
            .find_map(|r| bridge(frame, &front, r).filter(&clear));
        let crossing = if frame.depth == 0 && p.activity != IndoorLayout::Restaurant {
            p.dining_aisle()
                .and_then(|aisle| crossing(aisle, &front, turn.as_ref(), clear))
        } else {
            None
        };
        self.assembly_diagnostics.programs[index]
            .reservations
            .extend([turn, link, crossing].into_iter().flatten());
    }
}

/// Overlapping portions of two adjacent aprons only need protection in
/// the gap. A heavily recessed drop-off can have a separate approach.
fn bridge(frame: Front, a: &Reservation, b: &Reservation) -> Option<Reservation> {
    let Front { along, depth, .. } = frame;
    let mut min = a.min.max(b.min);
    let mut max = a.max.min(b.max);
    let gap = min[along] - max[along];
    if !(0.01..0.90).contains(&gap) || max[depth] - min[depth] < CROSSING_M {
        return None;
    }
    std::mem::swap(&mut min[along], &mut max[along]);
    Some(Reservation {
        role: ReservationRole::EquipmentAccess,
        min,
        max,
    })
}

/// A side-facing bar can leave space for several booths between the ordering
/// point and the public aisle. Prefer the open end if a barrier intervenes.
fn crossing(
    aisle: &Reservation,
    front: &Reservation,
    turn: Option<&Reservation>,
    clear: impl Fn(&Reservation) -> bool,
) -> Option<Reservation> {
    let (x0, x1) = if front.max.x < aisle.min.x {
        (front.max.x, aisle.min.x)
    } else {
        (aisle.max.x, front.min.x)
    };
    if x1 <= x0 {
        return None;
    }
    turn.into_iter().chain([front]).find_map(|from| {
        let min = from.min.y.max(aisle.min.y);
        let max = from.max.y.min(aisle.max.y) - CROSSING_M;
        if max < min {
            return None;
        }
        [(max + min) * 0.5, min, max].into_iter().find_map(|y| {
            let link = Reservation {
                role: ReservationRole::EquipmentAccess,
                min: Vec2::new(x0, y),
                max: Vec2::new(x1, y + CROSSING_M),
            };
            clear(&link).then_some(link)
        })
    })
}
