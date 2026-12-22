//! A seat with lunch is more likely to be taken. Never change the attendance
//! draw, move a guest between zones, or bypass a physical placement check.
use super::*;
use crate::scene::procedural_indoor::objects::kitchen::{serving_for_object, Serving};
mod visits;

/// Dish placement and fitted pelvis positions can divide a continuous
/// banquette differently. Associate a plate with only its nearest bay.
fn closest(seats: &[Seat], id: usize, x: f32) -> Option<usize> {
    let distance = |s: &Seat| match s {
        Seat::Chair(_) | Seat::Sofa(_) => 0.,
        Seat::Booth(bay) => (bay.center_x() - x).abs(),
    };
    seats
        .iter()
        .enumerate()
        .filter(|(_, s)| s.support() == id)
        .min_by(|(_, a), (_, b)| distance(a).total_cmp(&distance(b)))
        .map(|(i, _)| i)
}

/// Keep service assignments through the first round of physical fits. A
/// failed fit can separate a party. Once, when we reach the spare places,
/// let an already seated guest host a companion at the same table.
pub(super) struct Standby {
    requested: usize,
    busy: Vec<bool>,
    served_tables: Vec<usize>,
}

impl Standby {
    pub(super) fn after_first_choices(&mut self, scene: &IndoorManifest, remaining: &mut [Seat]) {
        if remaining.len() != self.busy.len() - self.requested || scene.humans.is_empty() {
            return;
        }
        let vacant = self.requested.saturating_sub(scene.humans.len());
        if vacant == 0 || vacant >= remaining.len() {
            return;
        }
        visits::gather(
            scene,
            remaining,
            vacant,
            &mut self.busy[self.requested..],
            &self.served_tables,
        );
    }
}

pub(super) fn prefer_served(
    scene: &IndoorManifest,
    seats: &mut [Seat],
    requested: usize,
) -> Option<Standby> {
    if scene.generator_version < 499 || requested == 0 || requested >= seats.len() {
        return None;
    }
    let mut busy = vec![false; seats.len()];
    let mut served_tables = Vec::new();
    for item in &scene.objects {
        let Some(id) = item.interaction_target else {
            continue;
        };
        match item.kind {
            // A laptop user also has a reason to stay at this place.
            ObjectKind::Laptop => {
                if let Some(i) = seats[..requested].iter().position(|s| s.support() == id) {
                    busy[i] = true;
                }
            }
            ObjectKind::Dishware if matches!(serving_for_object(item, scene.generator_version), Some(v) if v != Serving::Empty) =>
            {
                let bank = &scene.objects[id];
                let x = (item.position - bank.position).dot(bank.transform().rotation * Vec3::X);
                if let Some(i) = closest(seats, id, x) {
                    busy[i] = true;
                    served_tables.extend(item.support);
                }
            }
            _ => {}
        }
    }
    if busy[requested..].contains(&true) {
        seat_at_meals(scene, seats, requested, &mut busy, &served_tables);
    }
    if !visits::eligible(scene, requested) {
        return None;
    }
    visits::gather(scene, seats, requested, &mut busy, &served_tables);
    Some(Standby {
        requested,
        busy,
        served_tables,
    })
}

fn seat_at_meals(
    scene: &IndoorManifest,
    seats: &mut [Seat],
    requested: usize,
    busy: &mut [bool],
    served_tables: &[usize],
) {
    let table_of = |seat: &Seat| scene.objects[seat.support()].interaction_target;
    let venue = |seat: &Seat| {
        let table = table_of(seat)?;
        scene
            .dining_venue(&scene.objects[table])
            .map(|(_, venue)| (table, venue))
    };
    let mut r = stream(scene.seed, u64::from_le_bytes(*b"MealSeat"));
    let at_table = r.random_range(0.43..0.88);
    let mut open: Vec<_> = seats[..requested]
        .iter()
        .enumerate()
        .filter_map(|(i, seat)| {
            if busy[i] {
                None
            } else {
                venue(seat).map(|(table, v)| (i, table, v))
            }
        })
        .collect();
    for i in requested..seats.len() {
        if open.is_empty() {
            break;
        }
        if !busy[i] || !r.random_bool(at_table) {
            continue;
        }
        let Some((table, v)) = venue(&seats[i]) else {
            continue;
        };
        // Prefer the guest's own place at a table that has diners already.
        // Only attract a guest from another table if this one has nobody,
        // and never take that guest away from another meal.
        let occupied = seats[..requested]
            .iter()
            .any(|s| table_of(s) == Some(table));
        if let Some(j) = open
            .iter()
            .enumerate()
            .filter_map(|(j, &(_, from, other))| {
                (other == v && (table == from || (!occupied && !served_tables.contains(&from))))
                    .then_some(j)
            })
            .choose(&mut r)
        {
            let original = open.swap_remove(j).0;
            seats.swap(i, original);
            busy.swap(i, original);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_meal_changes_odds_but_keeps_the_entire_shuffled_seat_bank() {
        let mut scene =
            IndoorManifest::generate_with_humans(8_000_453, IndoorLayout::Restaurant, 0.65, 0, 0.)
                .unwrap();
        let covered: Vec<_> = scene.objects.iter()
            .filter(|o| matches!(serving_for_object(o, scene.generator_version), Some(v) if v != Serving::Empty))
            .filter_map(|o| o.interaction_target).collect();
        let ids: Vec<_> = scene
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::Chair && o.interaction_target.is_some())
            .map(|o| o.id)
            .collect();
        assert!(covered.len() >= 3 && ids.len() > 2 * covered.len());
        let target = ids.len() / 2;
        let order = |s: &[Seat]| s.iter().map(Seat::support).collect::<Vec<_>>();
        let count = |s: &[Seat]| {
            s[..target]
                .iter()
                .filter(|v| covered.contains(&v.support()))
                .count()
        };
        let mut first = 0;
        let mut chosen = 0;
        for seed in 0..128 {
            scene.seed = seed;
            let mut seats: Vec<_> = ids.iter().copied().map(Seat::Chair).collect();
            seats.shuffle(&mut stream(seed, 42));
            let mut replay: Vec<_> = order(&seats).into_iter().map(Seat::Chair).collect();
            first += count(&seats);
            let presence = |s: &[Seat], table| {
                s[..target]
                    .iter()
                    .any(|v| scene.objects[v.support()].interaction_target == table)
            };
            prefer_served(&scene, &mut seats, target);
            for &place in &covered {
                let table = scene.objects[place].interaction_target;
                if presence(&replay, table) {
                    assert!(presence(&seats, table));
                }
            }
            prefer_served(&scene, &mut replay, target);
            assert_eq!(order(&seats), order(&replay));
            chosen += count(&seats);
            let mut kept = order(&seats);
            kept.sort_unstable();
            assert_eq!(kept, ids);
        }
        assert!(
            chosen > first + 96 && chosen < 128 * covered.len() - 48,
            "{first} -> {chosen}"
        );
        for n in [0, ids.len(), target] {
            let mut seats: Vec<_> = ids.iter().copied().map(Seat::Chair).collect();
            if n == target {
                scene.generator_version = 498;
            }
            prefer_served(&scene, &mut seats, n);
            assert_eq!(order(&seats), ids);
        }
    }
}
