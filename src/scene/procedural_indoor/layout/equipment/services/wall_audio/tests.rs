use super::*;

#[test]
fn installed_groups_vary_with_room_size_without_clustering_on_short_returns() {
    let mut counts = [[0_usize; 4]; 2];
    let mut short = [0_usize; 2];
    let mut total = [0_usize; 2];
    let (mut aligned, mut staggered) = (0, 0);
    for seed in 450_000..450_128 {
        let room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.2).unwrap();
        if matches!(
            room.layout,
            IndoorLayout::Gymnasium | IndoorLayout::Courtyard
        ) {
            continue;
        }
        let structure = room.camera_obstacles();
        for (i, kind) in [ObjectKind::FireAlarm, ObjectKind::Speaker]
            .into_iter()
            .enumerate()
        {
            let group: Vec<_> = room
                .objects
                .iter()
                .filter(|o| o.kind == kind && !o.neighbor && is_wall_service(o))
                .collect();
            assert!(group.len() <= 2 + i);
            counts[i][group.len()] += 1;
            total[i] += group.len();
            for (j, o) in group.iter().enumerate() {
                assert!(
                    mounted_clear_against(&room, o, &structure),
                    "{seed}: {kind:?}"
                );
                let (_, span) = room.perimeter_attachment_face(o).unwrap();
                short[i] += usize::from(span < 2.);
                for p in &group[..j] {
                    assert_eq!((p.seed, p.size, p.variant), (o.seed, o.size, o.variant));
                    assert!(o.position.xz().distance(p.position.xz()) >= [2.99, 1.54][i]);
                    if kind == ObjectKind::Speaker {
                        let delta = p.transform().rotation.inverse() * (o.position - p.position);
                        aligned += usize::from(
                            delta.y.abs() < 0.05
                                && delta.z.abs() < 0.01
                                && (p.yaw - o.yaw).cos() > 0.999,
                        );
                        staggered += usize::from(delta.y.abs() > 0.1);
                    }
                }
            }
        }
    }
    for i in 0..2 {
        assert!(counts[i][..=2 + i].iter().all(|&n| n >= 3), "{counts:?}");
        assert!(short[i] * 3 < total[i], "{short:?} of {total:?}");
    }
    assert!(
        aligned >= 5 && staggered >= 3,
        "aligned {aligned}, staggered {staggered}"
    );
}

#[test]
fn same_product_can_serve_small_and_large_rooms_at_different_counts() {
    let mut room =
        IndoorManifest::generate_with_humans(17, IndoorLayout::Conference, 0.65, 0, 0.).unwrap();
    room.envelope = None;
    let mut more = [0; 2];
    for seed in 0..512 {
        room.seed = seed;
        for (i, (kind, domain)) in [
            (ObjectKind::FireAlarm, sampling::Domain::Alarms),
            (ObjectKind::Speaker, sampling::Domain::Speakers),
        ]
        .into_iter()
        .enumerate()
        {
            room.room_size = Vec3::new(5., 3., 6.);
            let small = Installation::sample(&room, kind, domain);
            room.room_size = Vec3::new(13., 4., 19.);
            let large = Installation::sample(&room, kind, domain);
            if let (Some(a), Some(b)) = (&small, &large) {
                assert_eq!((a.model.size, a.model.seed), (b.model.size, b.model.seed));
            }
            let n = small.map_or(0, |v| v.count);
            let m = large.map_or(0, |v| v.count);
            assert!(n <= m);
            more[i] += usize::from(n < m);
        }
    }
    assert!(more[0] > 120 && more[1] > 35, "{more:?}");
}
