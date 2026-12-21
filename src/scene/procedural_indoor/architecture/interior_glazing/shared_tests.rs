use super::*;
use crate::scene::procedural_indoor::layout::IndoorLayout;

#[test]
fn metric_sidelights_follow_each_jamb_and_the_door_head_across_room_widths() {
    let mut scene =
        IndoorManifest::generate_with_humans(11, IndoorLayout::Conference, 0.5, 0, 0.).unwrap();
    let program = scene.program.as_mut().unwrap();
    program.partitions.clear();
    let finish = program
        .finishes
        .as_mut()
        .unwrap()
        .interior_glazing
        .as_mut()
        .unwrap();
    finish.shared_openings = Some(SharedOpenings {
        jamb_intervals: [Vec2::new(0.05, 0.85), Vec2::new(0.12, 0.76)],
        height_interval: Vec2::Y,
        door_sidelights: true,
    });
    let new = finish.shared_openings.unwrap();
    let mut old = serde_json::to_value(new).unwrap();
    old.as_object_mut().unwrap().remove("door_sidelights");
    assert!(
        !serde_json::from_value::<SharedOpenings>(old)
            .unwrap()
            .door_sidelights
    );
    let mut reference = None;
    for width in [8.0, 24.0] {
        scene.room_size.x = width;
        scene.door_x = 0.5;
        let door = scene.entry_door.as_mut().unwrap();
        door.center.x = 0.5;
        door.height = 2.12;
        let facade = shared_facade(&scene, 4.1);
        assert_eq!(facade.openings.len(), 2);
        for o in &facade.openings {
            assert!((o.max.y - 2.12).abs() < 1e-5 && (0.40..0.81).contains(&(o.max.x - o.min.x)));
        }
        if let Some(old) = &reference {
            assert_eq!(&facade.openings, old);
        }
        reference = Some(facade.openings);
    }
}

#[test]
fn public_and_service_entrances_share_options_with_different_frequencies() {
    let counts = |layout| {
        let mut counts = [0; 4];
        for seed in 0..512 {
            let finish = InteriorGlazing::sample_for_room(seed, layout);
            finish.validate().unwrap();
            let s = finish.shared_openings.unwrap();
            let class = if s.jamb_intervals == [Vec2::ZERO; 2] {
                0
            } else if s.door_sidelights {
                1
            } else if s.height_interval.x > 0.4 {
                2
            } else {
                3
            };
            counts[class] += 1;
        }
        counts
    };
    let reception = counts(IndoorLayout::Reception);
    let kitchen = counts(IndoorLayout::Kitchen);
    assert!(reception.iter().chain(&kitchen).all(|&count| count >= 12));
    assert!(
        kitchen[0] > reception[0] + 95 && reception[3] > kitchen[3] + 110,
        "{reception:?} {kitchen:?}"
    );
}

#[test]
fn fixed_wall_admits_asymmetric_high_broad_and_private_glazing() {
    let mut scene =
        IndoorManifest::generate_with_humans(11, IndoorLayout::Conference, 0.5, 0, 0.).unwrap();
    let h = partition_height(&scene);
    let mut counts = [0; 4];
    let mut spans = std::collections::BTreeSet::new();
    for seed in 0..256 {
        let installed = InteriorGlazing::sample(seed);
        installed.validate().unwrap();
        let sill = installed.sill_m;
        scene
            .program
            .as_mut()
            .unwrap()
            .finishes
            .as_mut()
            .unwrap()
            .interior_glazing = Some(installed);
        let facade = shared_facade(&scene, h);
        let mut sides = [false; 2];
        let mut area = 0.;
        for o in &facade.openings {
            assert!(o.min.y >= sill && o.max.y <= h && o.max.cmpgt(o.min).all());
            let left = o.max.x <= -scene.door_x - scene.entry_width() * 0.5;
            let right = o.min.x >= -scene.door_x + scene.entry_width() * 0.5;
            assert!(left || right);
            sides[usize::from(right)] = true;
            area += (o.max - o.min).element_product();
        }
        counts[0] += usize::from(!sides[0] && !sides[1]);
        counts[1] += usize::from(sides[0] != sides[1]);
        counts[2] += usize::from(sides[0] && sides[1]);
        counts[3] += usize::from(
            !facade.openings.is_empty() && facade.openings.iter().all(|o| o.min.y > h * 0.48),
        );
        spans.insert((area * 100.).round() as usize);
    }
    assert!(counts.iter().all(|count| *count >= 10), "{counts:?}");
    assert!(spans.len() > 155);
    let mut legacy = serde_json::to_value(InteriorGlazing::sample(42)).unwrap();
    legacy.as_object_mut().unwrap().remove("shared_openings");
    legacy.as_object_mut().unwrap().remove("vision_panels");
    let legacy: InteriorGlazing = serde_json::from_value(legacy).unwrap();
    assert!(legacy.shared_openings.is_none());
    let sill = legacy.sill_m;
    scene
        .program
        .as_mut()
        .unwrap()
        .finishes
        .as_mut()
        .unwrap()
        .interior_glazing = Some(legacy);
    let windows = shared_facade(&scene, h).openings;
    assert!(
        !windows.is_empty()
            && windows
                .iter()
                .all(|o| o.min.y == sill && o.glazing.is_none())
    );
}

#[test]
fn fixed_bays_share_privacy_stock_and_preserve_wall_and_door_clearances() {
    let mut scene =
        IndoorManifest::generate_with_humans(11, IndoorLayout::Conference, 0.5, 0, 0.).unwrap();
    scene.room_size.x = 22.;
    scene.door_x = 0.;
    let height = 3.5;
    let mut treatments = std::collections::BTreeSet::new();
    let mut regular = 0;
    let mut cut = 0;
    for seed in 0..128 {
        let mut p = InteriorGlazing::sample(seed);
        p.shared_openings = Some(SharedOpenings {
            jamb_intervals: [Vec2::Y; 2],
            height_interval: Vec2::Y,
            door_sidelights: false,
        });
        p.opening_pitch_m = 2.6;
        let stock = p.vision_panels.clone().unwrap();
        let fw = p.frame_width_m;
        treatments.insert(stock.glass.treatment);
        scene
            .program
            .as_mut()
            .unwrap()
            .finishes
            .as_mut()
            .unwrap()
            .interior_glazing = Some(p);
        let f = shared_facade(&scene, height);
        let old = scene
            .program
            .as_mut()
            .unwrap()
            .finishes
            .as_mut()
            .unwrap()
            .interior_glazing
            .as_mut()
            .unwrap();
        old.vision_panels = None;
        let old = shared_facade(&scene, height);
        assert_eq!(f.openings.len(), old.openings.len());
        let area = |f: &Facade| f.openings.iter().map(WindowOpening::area).sum::<f32>();
        assert!((area(&f) - area(&old)).abs() < 3e-5);
        for o in &f.openings {
            assert!(o.min.x >= scene.entry_width() * 0.5 || o.max.x <= -scene.entry_width() * 0.5);
            assert!(o.max.x - o.min.x > 2. * fw);
            assert_eq!(o.glazing.as_ref(), Some(&stock.glass));
            assert!(!o.operable);
            for pane in f.pane_installations(o) {
                assert!(pane.handle.is_none() && pane.swing_radians == 0.);
                assert!((pane.max - pane.min).min_element() >= 0.04);
            }
        }
        for side in [false, true] {
            let run: Vec<_> = f
                .openings
                .iter()
                .filter(|o| (o.min.x > 0.) == side)
                .collect();
            assert!(run.len() >= 3);
            let widths: Vec<_> = run.iter().map(|o| o.max.x - o.min.x).collect();
            let span = widths.iter().copied().reduce(f32::max).unwrap()
                - widths.iter().copied().reduce(f32::min).unwrap();
            regular += usize::from(span < 1e-4);
            cut += usize::from(span > 0.10);
            let pier = run[1].min.x - run[0].max.x;
            assert!(pier > 0.);
            assert!(run
                .windows(2)
                .all(|w| (w[1].min.x - w[0].max.x - pier).abs() < 1e-5));
        }
    }
    assert_eq!(treatments, [0, 1, 2, 3, 5, 6].into_iter().collect());
    assert!(regular > 35 && cut > 100);
}

#[test]
fn fixed_glazing_can_sit_near_either_face_without_protruding() {
    use crate::scene::procedural_indoor::envelope::construction::SHARED_WALL_THICKNESS_M;
    let mut depths = std::collections::BTreeSet::new();
    let mut near = 0;
    let mut far = 0;
    for seed in 0..512 {
        let finish = InteriorGlazing::sample(seed);
        let j = &finish.joinery;
        let z = finish.shared_setback(FITTED_SECTIONS);
        assert_eq!(z, finish.shared_setback(FITTED_SECTIONS));
        assert_eq!(finish.shared_setback(FITTED_SECTIONS - 1), 0.06);
        let front = finish.frame_depth_m * 0.5
            + if j.face_bead_fraction > 0. {
                j.face_bead_depth_m
            } else {
                0.
            };
        assert!(z - front.max(j.sash_depth_m * 0.5 + 0.006) > 0.004);
        assert!(z + finish.frame_depth_m * 0.5 < SHARED_WALL_THICKNESS_M - 0.004);
        depths.insert((z * 1000.).round() as i32);
        near += usize::from(z < 0.07);
        far += usize::from(z > 0.11);
    }
    assert!(near > 60 && far > 60 && depths.len() > 75);
}
