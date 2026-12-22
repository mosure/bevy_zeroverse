use super::*;
use crate::scene::procedural_indoor::validation;
use std::collections::BTreeSet;

#[test]
fn public_dining_has_both_coordinated_sets_and_mixed_assemblies() {
    let mut rooms = 0;
    let mut mixed_lots = 0;
    let mut matching = 0;
    let mut frame_types = BTreeSet::new();
    let [mut pairs, mut frames, mut same_family, mut unique_widths] = [0; 4];
    for i in 0..144 {
        let layout = [
            IndoorLayout::Cafe,
            IndoorLayout::Restaurant,
            IndoorLayout::Cafeteria,
        ][i % 3];
        let room =
            IndoorManifest::furnished_fixture(VERSION, 8_330_000 + i as u64, layout, 0.74, 0.)
                .unwrap();
        validation::validate_layout_for_generator(&room, VERSION).unwrap();
        room.validate_public_programs().unwrap();
        let mut lots = BTreeSet::new();
        let mut room_frames = BTreeSet::new();
        let mut ids = BTreeSet::new();
        for table in room
            .objects
            .iter()
            .filter(|o| room.dining_venue(o).is_some())
        {
            let mut seats = room.objects.iter().filter(|o| {
                o.kind == ObjectKind::Chair
                    && matches!(o.variant, 3 | 4)
                    && o.interaction_target == Some(table.id)
            });
            let Some(first) = seats.next() else { continue };
            let frame = Frame::of(first);
            room_frames.insert((first.variant, frame.back, frame.base, frame.surface));
            lots.insert(first.finish_seed.unwrap());
            assert!(ids.insert(first.seed));
            for o in seats {
                let other = Frame::of(o);
                lots.insert(o.finish_seed.unwrap());
                assert!(ids.insert(o.seed));
                same_family += usize::from(first.variant == o.variant);
                frames += usize::from(
                    first.variant == o.variant
                        && frame.distance(other) == 0
                        && frame.surface == other.surface,
                );
                unique_widths += usize::from(first.size.x != o.size.x);
                room_frames.insert((o.variant, other.back, other.base, other.surface));
                pairs += 1;
            }
        }
        if ids.len() >= 5 {
            rooms += 1;
            mixed_lots += usize::from(lots.len() > 1);
            matching += usize::from(room_frames.len() == 1);
        }
        frame_types.extend(room_frames);
    }
    eprintln!("Dining orders in {rooms} rooms with at least five chairs, {mixed_lots} mixed lots, {matching} coordinated sets. {frames}/{pairs} matching pairs, {same_family} same family, {} combinations",frame_types.len());
    assert!(pairs > 300 && frame_types.len() > 28);
    assert!(frames * 10 > pairs && frames * 4 < pairs * 3);
    assert!(same_family * 10 > pairs * 6 && same_family * 100 < pairs * 98);
    assert!(mixed_lots > 5 && mixed_lots < rooms);
    assert!(matching > 3 && matching * 2 < rooms);
    assert!(unique_widths * 10 > pairs * 9);
}

#[test]
fn moving_a_chair_proposal_preserves_its_order_and_dimensions() {
    let room =
        IndoorManifest::furnished_fixture(VERSION - 1, 7_800_009, IndoorLayout::Mixed, 0.65, 0.)
            .unwrap();
    let chair = room
        .objects
        .iter()
        .find(|o| {
            o.kind == ObjectKind::Chair
                && o.interaction_target.is_some()
                && matches!(o.variant, 3 | 4)
        })
        .unwrap();
    let table = &room.objects[chair.interaction_target.unwrap()];
    let assigned = |o: &IndoorObject| (o.variant, o.finish_seed, o.seed);
    for seed in 0..64 {
        // The first chair from this lot may be admitted after unrelated
        // replacement seats. Only its construction, never its seed, is shared.
        let order_for_table = || {
            let mut order = Order::sample(seed, table);
            let mut first = chair.clone();
            first.seed = seed;
            first.variant = order.family;
            first.finish_seed = Some(!order.lot);
            order.installed(&first);
            assert!(order.example.is_none());
            first.finish_seed = Some(order.lot);
            order.installed(&first);
            assert_ne!(order.example.is_some(), order.bare.is_some());
            order
        };
        let order = order_for_table();
        let mut offered = chair.clone();
        let proposal = station(Some(order), chair.variant);
        proposal(&mut offered);
        let first = assigned(&offered);
        assert_ne!(first.2, seed);
        offered.seed = seed;
        offered.position.x += 0.06;
        proposal(&mut offered);
        assert_eq!(assigned(&offered), first);
        assert_eq!(offered.size, chair.size);
        assert_eq!(offered.position.x, chair.position.x + 0.06);
        let mut replay = chair.clone();
        let replay_order = order_for_table();
        station(Some(replay_order), chair.variant)(&mut replay);
        assert_eq!(assigned(&replay), first);
        let mut vintage = chair.clone();
        station(None, chair.variant)(&mut vintage);
        assert_eq!(vintage, *chair);
    }
}
