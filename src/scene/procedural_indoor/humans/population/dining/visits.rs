//! The occupancy sampler decides how many people to seat. For some dining
//! visits, arrange two single arrivals as a party before testing each pose.
//! Keep every candidate, including the unrequested suffix used for retries.
use super::*;
use crate::scene::procedural_indoor::layout::dining_places::public_dining;

#[derive(Clone, Copy)]
struct Place {
    table: usize,
    position: Vec2,
    venue: u64,
    activity: IndoorLayout,
}

impl Place {
    fn at(scene: &IndoorManifest, seat: &Seat) -> Option<Self> {
        let support = &scene.objects[seat.support()];
        let position = match *seat {
            Seat::Sofa(_) => return None,
            Seat::Chair(_) => support.position.xz(),
            Seat::Booth(bay) => support
                .transform()
                .transform_point(Vec3::X * bay.center_x())
                .xz(),
        };
        Self::at_support(scene, support.id, position)
    }

    fn at_support(scene: &IndoorManifest, id: usize, position: Vec2) -> Option<Self> {
        let table = scene.objects[id].interaction_target?;
        let (activity, venue) = scene.dining_venue(&scene.objects[table])?;
        if !public_dining(activity) {
            return None;
        }
        Some(Self {
            table,
            position,
            venue,
            activity,
        })
    }

    fn chance(self) -> f64 {
        let mut visit = stream(self.venue, u64::from_le_bytes(*b"MealPair"));
        match self.activity {
            IndoorLayout::Restaurant => visit.random_range(0.55..0.95),
            IndoorLayout::Cafeteria => visit.random_range(0.30..0.80),
            IndoorLayout::Cafe => visit.random_range(0.13..0.62),
            _ => 0.,
        }
    }
}

pub(super) fn eligible(scene: &IndoorManifest, requested: usize) -> bool {
    scene.generator_version
        >= crate::scene::procedural_indoor::layout::dining_places::VISITS_VERSION
        && requested >= 2
        && scene
            .functional_programs()
            .iter()
            .any(|p| public_dining(p.activity))
}

pub(super) fn gather(
    scene: &IndoorManifest,
    seats: &mut [Seat],
    requested: usize,
    busy: &mut [bool],
    served_tables: &[usize],
) {
    if requested == 0 || requested >= seats.len() {
        return;
    }
    let mut occupancy = vec![0usize; scene.objects.len()];
    let mut order: Vec<_> = seats.iter().map(|s| Place::at(scene, s)).collect();
    let seated: Vec<_> = scene
        .humans
        .iter()
        .filter_map(|h| Place::at_support(scene, h.chair?, h.position.xz()))
        .collect();
    for p in seated.iter().chain(order[..requested].iter().flatten()) {
        occupancy[p.table] += 1;
    }

    // The list is already shuffled. Pair singles within the same service
    // area, never split up an existing group, and leave workstations alone.
    let stream_id = if seated.is_empty() {
        *b"PairSeat"
    } else {
        *b"PairNext"
    };
    let mut r = stream(scene.seed, u64::from_le_bytes(stream_id));
    for i in 0..seated.len() + requested - 1 {
        let (host, first) = if let Some(&guest) = seated.get(i) {
            (guest, 0)
        } else {
            let j = i - seated.len();
            let Some(guest) = order[j] else { continue };
            (guest, j + 1)
        };
        if occupancy[host.table] != 1 || !r.random_bool(host.chance()) {
            continue;
        }
        let center = scene.objects[host.table].position.xz();
        let mut candidate = None;
        let mut best = f32::INFINITY;
        for (j, p) in order.iter().enumerate().skip(requested) {
            let Some(next) = p.filter(|p| p.table == host.table) else {
                continue;
            };
            let distance = host.position.distance(next.position);
            if !(0.38..=2.42).contains(&distance) {
                continue;
            }
            // Across the table and around a corner are both conversational.
            // Keep close neighbours possible on a long shared bench.
            let opposed = (host.position - center).dot(next.position - center) < 0.;
            let cost = distance + r.random_range(0.0..0.78)
                - if opposed { 0.74 } else { 0. }
                - if busy[j] { 0.43 } else { 0. };
            if cost < best {
                best = cost;
                candidate = Some(j);
            }
        }
        let Some(j) = candidate else { continue };
        let Some(k) = (first..requested).find(|&k| {
            !busy[k]
                && order[k].is_some_and(|from| {
                    from.venue == host.venue
                        && from.activity == host.activity
                        && occupancy[from.table] == 1
                        && !served_tables.contains(&from.table)
                })
        }) else {
            continue;
        };
        occupancy[order[k].unwrap().table] -= 1;
        occupancy[host.table] += 1;
        seats.swap(k, j);
        order.swap(k, j);
        busy.swap(k, j);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::layout::dining_places::VISITS_VERSION;

    // Two single arrivals at separate tables, with another seat at the first.
    // Keep the places fixed while varying only the social draw.
    #[test]
    fn a_party_is_optional_and_keeps_the_complete_retry_bank() {
        let mut room = IndoorManifest::furnished_fixture(
            VISITS_VERSION,
            8_330_005,
            IndoorLayout::Restaurant,
            0.65,
            0.,
        )
        .unwrap();
        let mut tables = room
            .objects
            .iter()
            .filter(|t| room.dining_venue(t).is_some())
            .filter_map(|t| {
                let mut chairs = room
                    .objects
                    .iter()
                    .filter(|c| c.kind == ObjectKind::Chair && c.interaction_target == Some(t.id));
                let a = chairs.next()?;
                let b = chairs
                    .find(|c| (0.38..=2.42).contains(&a.position.xz().distance(c.position.xz())))?;
                Some((t.id, a.id, b.id))
            });
        let (_, host, partner) = tables.next().unwrap();
        let (second, guest, _) = tables.next().unwrap();
        let singles = [host, guest, partner];
        let mut parties = 0;
        for seed in 0..128 {
            room.seed = seed;
            let choose = |n: usize, protected: bool, served: &[usize]| {
                let mut seats = singles.map(Seat::Chair);
                let mut busy = [true, protected, true];
                gather(&room, &mut seats, n, &mut busy, served);
                let ids = seats.map(|s| s.support());
                assert_eq!(busy, ids.map(|id| id != guest || protected));
                ids
            };
            let ids = choose(2, false, &[]);
            assert_eq!(ids, choose(2, false, &[]));
            assert!(ids == singles || ids == [host, partner, guest]);
            parties += usize::from(ids != singles);
            assert_eq!(choose(2, false, &[second]), singles);
            assert_eq!(choose(2, true, &[]), singles);
            for request in [0, 1, 3] {
                assert_eq!(choose(request, false, &[]), singles);
            }
        }
        assert!((50..120).contains(&parties), "{parties} pairs");

        // One of the first two people couldn't fit. Recover a companion
        // for the seated diner without promoting an occupied or served seat.
        let chair = &room.objects[host];
        room.humans.push(sample_person(
            71,
            room.objects.len(),
            chair.position,
            chair.yaw,
            HumanPoseKind::SeatedListening,
            Some(host),
            chair.neighbor,
        ));
        let mut recovered = 0;
        for seed in 0..128 {
            room.seed = seed;
            let standby = |protected, served_tables| {
                let mut plan = Standby {
                    requested: 2,
                    busy: vec![true, false, protected, true],
                    served_tables,
                };
                let mut next = [Seat::Chair(guest), Seat::Chair(partner)];
                plan.after_first_choices(&room, &mut next);
                let ids = next.map(|s| s.support());
                assert_eq!(plan.busy[2..], ids.map(|id| id != guest || protected));
                ids
            };
            let ids = standby(false, vec![]);
            assert!(ids == [guest, partner] || ids == [partner, guest]);
            recovered += usize::from(ids[0] == partner);
            assert_eq!(standby(true, vec![]), [guest, partner]);
            assert_eq!(standby(false, vec![second]), [guest, partner]);
        }
        assert!(recovered > 0 && recovered < 128);
    }
}
