use super::*;

#[test]
fn courtyard_reliefs_fit_full_height_walls_away_from_openings_and_seating() {
    let mut count = 0;
    let mut elevated = 0;
    let mut styles = std::collections::BTreeSet::new();
    let mut range = [f32::MAX, 0_f32];
    let mut widths = std::collections::BTreeSet::new();
    for seed in 0..256 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
                .unwrap();
        let e = scene.envelope.as_ref().unwrap();
        for w in &e.walls {
            if let Some(f) = &w.facade {
                assert!(f.treatment.is_none());
                if f.openings.iter().all(|o| o.min.y >= 1.91) {
                    elevated += 1;
                    for (i, o) in f.openings.iter().enumerate() {
                        assert!(o.max.y <= scene.room_size.y && o.max.y > o.min.y);
                        assert!(!f.openings[..i]
                            .iter()
                            .any(|p| o.min.cmplt(p.max).all() && o.max.cmpgt(p.min).all()));
                    }
                }
            }
        }
        let mut panels = scene.objects.iter().filter(|o| relief::applies(o));
        let Some(p) = panels.next() else {
            continue;
        };
        assert!(panels.next().is_none());
        let (lo, hi) = p.bounds();
        assert!(scene.wall_attachment_clear(p));
        assert!(scene.functional_programs()[0].members.contains(&p.id));
        assert!(lo.y >= 0.47 && hi.y < scene.room_size.y - 0.44);
        let (tf, _) = scene.perimeter_attachment_face(p).unwrap();
        let local = tf.rotation.inverse() * (p.position - tf.translation);
        assert!((local.z - p.size.z * 0.5 - 0.001).abs() < 2e-5);
        assert!(
            !scene
                .columns()
                .into_iter()
                .chain(
                    scene
                        .objects
                        .iter()
                        .filter(|o| o.id != p.id)
                        .map(IndoorObject::bounds)
                )
                .any(|(a, b)| lo.cmplt(b).all() && hi.cmpgt(a).all()),
            "seed {seed}"
        );
        range = [range[0].min(p.size.x), range[1].max(p.size.x)];
        styles.insert((p.yaw.sin().round() as i32, p.yaw.cos().round() as i32));
        widths.insert((1000. * p.size.x).round() as u32);
        count += 1;
    }
    eprintln!(
        "256 courts, {count} installed reliefs over {range:?} m, {elevated} high-window walls"
    );
    assert!((18..115).contains(&count));
    assert!(range[0] < 3. && range[1] > 5.5 && styles.len() == 3);
    assert!(widths.len() * 10 >= count * 9);
    assert!(elevated > 12);
}

#[test]
fn wall_gardens_share_the_stock_and_keep_the_colonnade_open() {
    let mut counts = [0; 3];
    let mut directions = std::collections::BTreeSet::new();
    let mut height_band = [f32::MAX, 0_f32];
    for seed in 0..384 {
        let s = IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
            .unwrap();
        let mut gardens = s
            .objects
            .iter()
            .filter_map(|o| garden::stock(o).map(|c| (o, c)));
        let Some((o, stock)) = gardens.next() else {
            continue;
        };
        assert!(gardens.next().is_none());
        let p = &s.functional_programs()[0];
        assert!(p.members.contains(&o.id));
        let (lo, hi) = o.bounds();
        assert!(s.wall_attachment_clear(o) && !o.neighbor && !o.solid);
        let (tf, _) = s.perimeter_attachment_face(o).unwrap();
        let local = tf.rotation.inverse() * (o.position - tf.translation);
        assert!((local.z - o.size.z * 0.5 - 0.001).abs() < 2e-5);
        assert!(lo.y >= 0.47 && hi.y <= s.room_size.y - 0.33);
        assert!(p.reservations.iter().all(|a| !a.overlaps(lo, hi)));
        assert!(
            !s.columns()
                .into_iter()
                .chain(
                    s.objects
                        .iter()
                        .filter(|b| b.id != o.id)
                        .map(IndoorObject::bounds)
                )
                .any(|(a, b)| lo.cmplt(b).all() && hi.cmpgt(a).all()),
            "seed {seed}"
        );
        for bed in s.objects.iter().filter(|b| {
            b.kind == ObjectKind::PlantingBed && !b.neighbor && Collection::is_border(b.variant)
        }) {
            assert_eq!(bed.variant / plants::SPECIES, 5 + stock as u32);
        }
        directions.insert((o.yaw.sin().round() as i32, o.yaw.cos().round() as i32));
        height_band = [height_band[0].min(o.size.y), height_band[1].max(o.size.y)];
        counts[stock as usize] += 1;
    }
    eprintln!("384 courtyards, wall gardens by stock {counts:?}, height range {height_band:?}, orientations {directions:?}");
    assert!(counts.iter().all(|&n| n >= 6));
    assert!((36..164).contains(&counts.iter().sum::<usize>()));
    assert!(height_band[0] < 1.23 && height_band[1] > 1.85 && directions.len() >= 3);
}
