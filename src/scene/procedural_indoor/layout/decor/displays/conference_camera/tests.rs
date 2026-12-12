use super::*;

#[test]
fn meeting_installation_replays_with_bounded_trials_and_independent_rigs() {
    use ObjectKind::*;
    let is_av = |o: &IndoorObject| {
        matches!(
            o.kind,
            ConferenceCamera | TableMicrophoneArray | CeilingMicrophoneArray
        )
    };
    let mut times = Vec::new();
    let mut positive = 0;
    let mut rig_replay = false;
    for i in 0..72 {
        let layout = [
            IndoorLayout::Conference,
            IndoorLayout::Training,
            IndoorLayout::LectureHall,
        ][i % 3];
        let seed = 41300 + i as u64;
        let mut room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.).unwrap();
        let original = room
            .objects
            .iter()
            .filter(|o| is_av(o))
            .cloned()
            .collect::<Vec<_>>();
        if !original.is_empty() {
            positive += 1;
            if !rig_replay {
                if let Ok(rigged) = IndoorManifest::generate_with_humans(seed, layout, 0.65, 2, 0.)
                {
                    assert_eq!(rigged.cameras.len(), 2);
                    assert!(rigged.objects.iter().filter(|o| is_av(o)).eq(&original));
                    rig_replay = true;
                }
            }
        }
        let split = room
            .objects
            .iter()
            .position(|o| {
                is_av(o)
                    || matches!(
                        o.kind,
                        FireExtinguisher | SecurityCamera | WirelessAccessPoint
                    )
            })
            .unwrap_or(room.objects.len());
        room.objects.truncate(split);
        let structure = PlacementStructure::new();
        let generated_version = room.generator_version;
        room.generator_version = av::VERSION - 1;
        room.furnish_conference_camera();
        room.furnish_meeting_microphones(&structure);
        assert_eq!(room.objects.len(), split);
        assert!(structure.get().is_none());
        // Rebuild against the same ceiling and display stock as the original.
        // The AV introduction version predates the fixture layout in room 41306.
        room.generator_version = generated_version;
        let start = std::time::Instant::now();
        room.furnish_conference_camera();
        room.furnish_meeting_microphones(&structure);
        times.push(start.elapsed().as_micros());
        assert_eq!(room.objects[split..], original, "room {seed}");
    }
    assert!(positive >= 28 && rig_replay);
    times.sort_unstable();
    eprintln!("72 furnished rooms, {positive} with new AV equipment. Incremental camera and array placement p50/p95/max {}/{}/{} microseconds",times[36],times[68],times[71]);
}
