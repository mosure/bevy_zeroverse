use super::*;
use crate::scene::procedural_indoor::validation;

#[test]
fn fitted_bars_follow_actual_screens_audiences_and_wall_clearance() {
    use IndoorLayout::*;
    let layouts = [
        Conference,
        Training,
        Coworking,
        OpenOffice,
        Classroom,
        LectureHall,
        Reception,
    ];
    let mut forms = std::collections::BTreeSet::new();
    let mut first = None;
    let mut total = 0;
    let mut mounts = [false; 2];
    let mut first_mic = [false; 2];
    for layout in layouts {
        let mut installations = [0; 5];
        let mut display_rooms = 0;
        let mut upper = 0;
        let mut lower = 0;
        let mut partitions = 0;
        for seed in 7200..7248 {
            let people = if seed % 4 == 0 { 0.24 } else { 0. };
            let room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, people).unwrap();
            assert!(room.cameras.is_empty());
            let mut types = [false; 5];
            for o in &room.objects {
                match o.kind {
                    ObjectKind::TableMicrophoneArray => {
                        types[0] = true;
                        let table = &room.objects[o.support.unwrap()];
                        assert!(room.prop_clear(o, table, 0.001));
                        assert!((table.position.y + table.size.y - o.position.y).abs() < 0.001);
                        if !first_mic[0] {
                            validation::validate_geometry(&room).unwrap();
                            first_mic[0] = true;
                        }
                    }
                    ObjectKind::CeilingMicrophoneArray => {
                        types[1] = true;
                        assert!(crate::scene::procedural_indoor::layout::equipment::services::mounted_clear(&room,o));
                        if !first_mic[1] {
                            validation::validate_geometry(&room).unwrap();
                            first_mic[1] = true;
                        }
                    }
                    ObjectKind::ConferenceCamera => {
                        let mount = o.variant as usize;
                        types[2 + mount] = true;
                        assert!(room.conference_camera_mounted(o));
                        if !mounts[mount] {
                            validation::validate_geometry(&room).unwrap();
                            if let Some(id) = o.interaction_target {
                                use crate::scene::procedural_indoor::{
                                    envelope::ray_triangle, objects::build_object,
                                };
                                let tv = &room.objects[id];
                                let mesh = build_object(tv);
                                for side in [-1., 1.] {
                                    // Independent downward hits through both mounting shoes must
                                    // meet the rendered panel crest at its true installed height.
                                    let contact = o
                                        .transform()
                                        .transform_point(Vec3::X * (side * o.size.x * 0.25));
                                    let origin = tv
                                        .transform()
                                        .compute_affine()
                                        .inverse()
                                        .transform_point3(contact + Vec3::Y * 0.04);
                                    let hit = mesh
                                        .parts
                                        .values()
                                        .flat_map(|g| {
                                            g.indices.as_chunks::<3>().0.iter().filter_map(
                                                move |t| {
                                                    ray_triangle(
                                                        origin,
                                                        Vec3::NEG_Y,
                                                        t.map(|i| {
                                                            Vec3::from_array(
                                                                g.positions[i as usize],
                                                            )
                                                        }),
                                                    )
                                                },
                                            )
                                        })
                                        .min_by(f32::total_cmp)
                                        .unwrap();
                                    assert!(
                                        (hit - 0.04).abs() < 0.0005,
                                        "TV fixing gap {} mm",
                                        (hit - 0.04) * 1000.
                                    );
                                }
                            }
                            let mut broken = o.clone();
                            broken.position += o.transform().rotation * Vec3::Z * 0.055;
                            assert!(!room.conference_camera_mounted(&broken));
                            let replay: IndoorManifest =
                                serde_json::from_slice(&serde_json::to_vec(&room).unwrap())
                                    .unwrap();
                            assert!(replay.conference_camera_mounted(&replay.objects[o.id]));
                            mounts[mount] = true;
                        }
                    }
                    ObjectKind::Speaker if o.size.x > 2.5 * o.size.y => types[4] = true,
                    _ => {}
                }
            }
            for (total, present) in installations.iter_mut().zip(types) {
                *total += usize::from(present);
            }
            let bars: Vec<_> = room
                .objects
                .iter()
                .filter(|o| o.kind == ObjectKind::VideoBar)
                .collect();
            assert!(bars.len() <= 1);
            display_rooms += usize::from(
                room.objects
                    .iter()
                    .any(|o| Backing::for_display(&room, o).is_some()),
            );
            let Some(&o) = bars.first() else { continue };
            assert_ne!(layout, Reception);
            assert!(room.video_bar_mounted(o) && room.wall_attachment_clear(o));
            let tv = &room.objects[o.interaction_target.unwrap()];
            let backing = Backing::for_display(&room, tv).unwrap();
            let p = bar::Program::fit(o);
            let tf = o.transform();
            let lens = tf.transform_point(p.primary_lens(o));
            let forward = tf.rotation * p.transform(o).rotation * Vec3::Z;
            let audience = Audience::sample(&room);
            assert!(audience
                .eyes
                .iter()
                .all(|(id, _)| id.is_some_and(|id| matches!(
                    room.objects[id].kind,
                    ObjectKind::Chair | ObjectKind::Sofa | ObjectKind::Bench
                ))));
            assert!(
                audience
                    .score_facing(
                        &room,
                        o,
                        &MountSpace::sample(&room),
                        backing.host,
                        lens,
                        forward
                    )
                    .is_some(),
                "seed {seed} layout {layout:?}"
            );
            assert!(o.size.x < tv.size.x && o.support.is_none());
            if forms.insert((p.optics as u8, o.variant)) {
                validation::validate_geometry(&room).unwrap();
                let replay: IndoorManifest =
                    serde_json::from_slice(&serde_json::to_vec(&room).unwrap()).unwrap();
                assert!(replay.video_bar_mounted(&replay.objects[o.id]));
            }
            if first.is_none() {
                first = Some((seed, layout, people, o.id, serde_json::to_value(o).unwrap()));
            }
            if o.variant & bar::ABOVE_DISPLAY != 0 {
                upper += 1
            } else {
                lower += 1
            }
            partitions += usize::from(backing.host.is_some());
        }
        eprintln!("meeting equipment layout={layout:?} rooms=48 table_array={} ceiling_array={} wall_camera={} tv_camera={} speaker_bar={}",installations[0],installations[1],installations[2],installations[3],installations[4]);
        if layout == Reception {
            assert_eq!(installations[..4], [0; 4]);
        }
        if matches!(layout, Conference | Training | LectureHall) {
            assert!(
                installations[0] + installations[1] >= 14
                    && installations[2] + installations[3] >= 5,
                "{layout:?} {installations:?}"
            );
        }
        total += upper + lower;
        eprintln!("bar installations layout={layout:?} rooms=48 eligible_wall_tv_rooms={display_rooms} above={upper} below={lower} partition={partitions}");
    }
    assert!(
        total > 20 && forms.len() == 6,
        "installations={total} forms={forms:?}"
    );
    assert!(mounts.into_iter().chain(first_mic).all(|present| present));
    let (seed, layout, people, id, serialized) = first.unwrap();
    let mut room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, people).unwrap();
    let o = room.objects[id].clone();
    assert_eq!(serialized, serde_json::to_value(&o).unwrap());
    validation::validate_layout(&room).unwrap();
    let mut bad = o.clone();
    bad.position += o.transform().rotation * Vec3::Z * 0.027;
    assert!(!room.video_bar_mounted(&bad));
    bad = o.clone();
    bad.yaw += 0.17;
    assert!(!room.video_bar_mounted(&bad));
    bad = o.clone();
    bad.position.y = room.objects[o.interaction_target.unwrap()].position.y;
    assert!(!room.video_bar_mounted(&bad));
    bad = o.clone();
    bad.interaction_target = Some(o.id);
    room.objects[id] = bad;
    assert!(validation::validate_layout(&room)
        .unwrap_err()
        .contains("video bar"));
    room.objects.truncate(id);
    room.generator_version = bar::VERSION - 1;
    room.furnish_video_bar();
    assert_eq!(room.objects.len(), id);
    room.generator_version = bar::VERSION;
    room.density = 0.;
    room.furnish_video_bar();
    assert_eq!(room.objects.len(), id);
}
