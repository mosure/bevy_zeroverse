use super::*;
use crate::scene::procedural_indoor::validation::validate_geometry;

#[test]
fn installations_replay_across_rooms_respect_privacy_and_do_not_add_capture_views() {
    let mut kinds = [0; 2];
    let mut multiple = [0; 2];
    let mut roofs = [0; 3];
    let mut examples = [None, None];
    let mut both = None;
    let mut placement_us = Vec::new();
    for i in 0..160 {
        let layout = [
            IndoorLayout::Mixed,
            IndoorLayout::OpenOffice,
            IndoorLayout::GroceryStore,
            IndoorLayout::Hallway,
            IndoorLayout::LockerRoom,
            IndoorLayout::Courtyard,
            IndoorLayout::Gymnasium,
            IndoorLayout::Conference,
        ][i % 8];
        let seed = 41200 + i as u64;
        let mut room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.).unwrap();
        assert!(room.cameras.is_empty());
        let structure = room.camera_obstacles();
        let mut count = [0; 2];
        for o in &room.objects {
            let index = match o.kind {
                ObjectKind::SecurityCamera => 0,
                ObjectKind::WirelessAccessPoint => 1,
                _ => continue,
            };
            assert!(
                mounted_clear_against(&room, o, &structure),
                "seed {seed} {o:?}"
            );
            assert!(!room.camera_clear(o.position + Vec3::Y * (o.size.y * 0.5)));
            if o.kind == ObjectKind::WirelessAccessPoint {
                let pipe = o.position - Vec3::Y * 0.24;
                let obstruction = [(pipe - Vec3::splat(0.025), pipe + Vec3::splat(0.025))];
                assert!(!mounted_clear_against(&room, o, &obstruction));
            }
            assert!(
                room.layout != IndoorLayout::Courtyard
                    && !(index == 0 && room.layout == IndoorLayout::LockerRoom)
            );
            count[index] += 1;
            kinds[index] += 1;
            examples[index].get_or_insert((seed, layout));
            let ceiling = room.ceiling_installation.as_ref().unwrap();
            roofs[if ceiling.exposed_slab {
                0
            } else if ceiling.room_grid.is_some() {
                1
            } else {
                2
            }] += 1;
            let mut moved = o.clone();
            moved.position.y -= 0.05;
            assert!(!mounted_clear_against(&room, &moved, &structure));
        }
        if count.iter().all(|&n| n > 0) {
            both.get_or_insert((seed, layout));
        }
        for j in 0..2 {
            assert!(count[j] <= 2);
            multiple[j] += usize::from(count[j] == 2);
        }
        let expected: Vec<_> = room
            .objects
            .iter()
            .filter(|o| {
                matches!(
                    o.kind,
                    ObjectKind::WirelessAccessPoint | ObjectKind::SecurityCamera
                )
            })
            .cloned()
            .collect();
        let split = expected.first().map_or(room.objects.len(), |o| o.id);
        room.objects.truncate(split);
        let version = room.generator_version;
        room.generator_version = ceiling_device::VERSION - 1;
        let structure = PlacementStructure::new();
        room.furnish_ceiling_devices(&structure);
        assert_eq!(room.objects.len(), split);
        assert!(structure.get().is_none());
        room.generator_version = version;
        let start = std::time::Instant::now();
        room.furnish_ceiling_devices(&structure);
        placement_us.push(start.elapsed().as_micros());
        assert_eq!(&room.objects[split..], expected);
    }
    assert!(kinds.iter().all(|&n| n >= 25) && roofs.into_iter().all(|n| n > 0));
    let (seed, layout) = both.unwrap();
    let plain = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.).unwrap();
    let rig = IndoorManifest::generate_with_humans(seed, layout, 0.65, 2, 0.).unwrap();
    assert_eq!(rig.cameras.len(), 2);
    assert_eq!(plain.objects, rig.objects);
    validate_geometry(&rig).unwrap();
    placement_us.sort_unstable();
    eprintln!("160 sampled rooms. devices CCTV/AP {kinds:?}, two-device rooms by kind {multiple:?}, devices on exposed/grid/finished roofs {roofs:?}. first samples {examples:?}, paired fixture {seed} {layout:?}. Device placement p50/p95 {} / {} us.", placement_us[80], placement_us[152]);
}
