//! One café can have a bulk order of stackable chairs, several small orders
//! or an assortment. Keep the seed of each physical chair independent for
//! wear, shape details, movement, and the swept clearance of its occupant.
use super::*;

use super::super::super::chair_stock::closest;
pub(super) use super::super::super::chair_stock::Frame;

pub(super) struct Order {
    common_height: f32,
    spread: f32,
}

impl Order {
    pub(super) fn sample(lot: u64, table: &IndoorObject, family: u32) -> Self {
        let mut r = stream(lot, u64::from_le_bytes(*b"PatioKit") ^ u64::from(family));
        if r.random_bool(0.48) {
            r = stream(table.seed, u64::from_le_bytes(*b"LocalKit"));
        }
        Self {
            common_height: r.random_range(0.791..1.011),
            spread: match r.random_range(0..10) {
                0..=3 => r.random_range(0.025..0.108),
                4..=6 => r.random_range(0.16..0.44),
                _ => 1.,
            },
        }
    }

    pub(super) fn height(&self, individual: f32) -> f32 {
        individual * self.spread + self.common_height * (1. - self.spread)
    }

    pub(super) fn select(
        &self,
        o: &mut IndoorObject,
        exposed: bool,
        reference: Option<Frame>,
        version: u32,
    ) {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"YardSeat"));
        let matching = self.spread < 1. && r.random_bool(0.91);
        let target = reference.filter(|_| matching);
        if !exposed && !matching {
            return;
        }
        // Match the prominent silhouette before the small fittings. Even
        // when a match is unavailable, prefer a weatherproof pan. Selection
        // happens before admission so all later consumers see the same seat.
        closest(o, &mut r, |seat| {
            chairs::bare_seat(seat)
                .then(|| target.map_or(0, |frame| frame.distance(Frame::at(seat, version))))
        });
    }
}

#[test]
fn courtyard_cafe_chairs_mix_matching_orders_and_independent_frames() {
    use std::collections::BTreeSet;
    let mut frames = BTreeSet::new();
    let mut heights = BTreeSet::new();
    let (mut pairs, mut matching, mut close, mut varied) = (0, 0, 0, 0);
    let mut tables = 0;
    for seed in 0..192 {
        let s = IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
            .unwrap();
        for table in s.objects.iter().filter(|o| stock::applies(o)) {
            let mut seats = s
                .objects
                .iter()
                .filter(|o| o.kind == ObjectKind::Chair && o.interaction_target == Some(table.id));
            let first = seats.next().unwrap();
            let frame = Frame::of(first);
            frames.insert((first.variant, frame.back, frame.base, frame.arms));
            let (mut min, mut max) = (first.size.y, first.size.y);
            let mut seeds = BTreeSet::from([first.seed]);
            for chair in seats {
                assert!(seeds.insert(chair.seed));
                assert!((0.79..1.012).contains(&chair.size.y));
                min = min.min(chair.size.y);
                max = max.max(chair.size.y);
                matching += usize::from(frame.distance(Frame::of(chair)) == 0);
                pairs += 1;
            }
            heights.insert((100. * first.size.y).round() as usize);
            close += usize::from(max - min <= 0.02);
            varied += usize::from(max - min > 0.08);
            tables += 1;
        }
    }
    eprintln!("courtyard café {tables} groups, backs within 2 cm {close}, over 8 cm {varied}, {matching}/{pairs} matching shapes, {} frames, {} heights", frames.len(),heights.len());
    assert!(tables > 100 && close * 4 > tables && varied * 20 > tables);
    assert!(matching * 10 > pairs && matching * 2 < pairs);
    assert!(frames.len() > 22 && heights.len() > 15);
}
