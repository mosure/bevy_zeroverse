use super::*;

#[test]
fn partition_stock_is_independent_of_neighboring_dataset_seeds() {
    let mut seeds = std::collections::HashSet::new();
    for seed in (7_200_001..7_200_193u64).chain([0, u64::MAX]) {
        for index in 0..8 {
            let local = partition_seed(seed, index, INTRODUCED);
            assert!(seeds.insert(local));
            assert_eq!(
                partition_seed(seed, index, INTRODUCED - 1),
                seed.wrapping_add(1 + index as u64 * 3571)
            );
            assert_ne!(local, seed);
            assert_ne!(local, seed.wrapping_add(1));
        }
    }
    // An ordinary entry does not consume the suite's finish or motion draws.
    for mechanism in DoorMechanism::ALL {
        let previous = DoorProgram::sample_at(7_200_018, mechanism, INTRODUCED - 1);
        assert_eq!(
            previous,
            DoorProgram::sample_at(7_200_018, mechanism, INTRODUCED)
        );
        let interior = DoorProgram::from_order(
            partition_seed(7_200_017, 0, INTRODUCED),
            mechanism,
            INTRODUCED,
            Some(&Order::sample(7_200_017)),
        );
        assert!(interior.validate());
        assert_ne!(interior.thickness, previous.thickness);
        assert_ne!(interior.stile, previous.stile);
    }
}

#[test]
fn suites_can_share_an_order_without_cloning_an_installation() {
    let mut pairs = 0;
    let mut trim = 0;
    let mut matching = 0;
    let mut same_pattern = 0;
    let mut matching_trim_only = 0;
    for seed in 0..512 {
        let order = Order::sample(seed);
        let mechanism = DoorMechanism::ALL[seed as usize % 4];
        let draws = [0, 1, 2].map(|index| {
            let local = partition_seed(seed, index, INTRODUCED);
            let d = DoorProgram::from_order(local, mechanism, INTRODUCED, Some(&order));
            assert!(d.validate());
            let separate = DoorProgram::sample_at(local, mechanism, INTRODUCED);
            assert_eq!(d.opening, separate.opening);
            assert_eq!(d.handedness, separate.handedness);
            assert_eq!(d.handle_height, separate.handle_height);
            assert_eq!(d.thickness, separate.thickness);
            assert_eq!(d.stile, separate.stile);
            assert_eq!(d.swing_hanging, separate.swing_hanging);
            assert_eq!(
                d.sliding_grip_clearance_m,
                separate.sliding_grip_clearance_m
            );
            assert_eq!(d.panel == DoorPanel::Recessed, d.panel_stock.is_some());
            assert_eq!(d.panel == DoorPanel::Louvered, d.louver_stock.is_some());
            let repeated =
                DoorProgram::from_order(local, mechanism, INTRODUCED, Some(&Order::sample(seed)));
            assert_eq!(d, repeated);
            d
        });
        for pair in draws.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            assert_ne!((a.thickness, a.stile), (b.thickness, b.stile));
            if let (Some(x), Some(y)) = (a.veneer, b.veneer) {
                assert_ne!(x.cut_seed, y.cut_seed);
            }
            let frame = a.finish_variant == b.finish_variant && a.frame_finish == b.frame_finish;
            let faces = a.finish == b.finish && a.hardware_finish == b.hardware_finish;
            trim += usize::from(frame);
            matching += usize::from(frame && faces);
            matching_trim_only += usize::from(frame && !faces);
            same_pattern += usize::from(a.panel == b.panel);
            pairs += 1;
        }
    }
    eprintln!("suite pairs={pairs}, frame={trim}, palette={matching}, panel={same_pattern}");
    assert!((pairs / 3..pairs * 9 / 10).contains(&trim));
    assert!((pairs / 9..pairs * 2 / 3).contains(&matching));
    assert!(matching_trim_only > pairs / 8);
    assert!((pairs / 3..pairs * 3 / 4).contains(&same_pattern));
}
