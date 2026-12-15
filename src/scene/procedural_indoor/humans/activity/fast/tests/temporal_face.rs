use super::*;
use crate::scene::procedural_indoor::humans::body::build_for_scene;

fn config(frames: usize) -> HumanMotionConfig {
    HumanMotionConfig {
        frames,
        max_actors: 16,
        locomotion_fraction: 0.,
        ..policy()
    }
}

fn kind(a: &SupportedActivity) -> usize {
    match a.action {
        SupportedAction::Seated { .. } => 0,
        SupportedAction::Pedal { .. } => 1,
        SupportedAction::BeltWalk => 2,
        SupportedAction::Stretch => 3,
    }
}

#[test]
fn supported_faces_have_their_own_time_and_stay_inside_the_admitted_sweep() {
    let frames = crate::human_motion::MAX_CLIP_FRAMES;
    let cfg = config(frames);
    for (station, layout) in [
        IndoorLayout::Conference,
        IndoorLayout::CyclingStudio,
        IndoorLayout::FitnessRoom,
        IndoorLayout::YogaStudio,
    ]
    .into_iter()
    .enumerate()
    {
        let (room, mut a) = (93000..93032)
            .find_map(|seed| {
                let mut room =
                    IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 1.).unwrap();
                select(&mut room, &cfg);
                let a = room
                    .supported_activities
                    .iter()
                    .find(|a| {
                        kind(a) == station
                            && (station != 0 || a.facial_motion.is_some_and(|p| p.speaking))
                    })?
                    .clone();
                Some((room, a))
            })
            .expect("fixture has a supported actor");
        let h = room.humans.iter().find(|h| h.id == a.actor_id).unwrap();
        let body = build_for_scene(&room, h);
        assert!(fit_pedals(&mut a, h, &body.local_joints));
        let clip = Clip::new(&a, h, &body);
        let track = facial::Timeline::new(&a, &body).unwrap();
        let replay = facial::Timeline::new(
            &serde_json::from_slice(&serde_json::to_vec(&a).unwrap()).unwrap(),
            &body,
        )
        .unwrap();
        assert_eq!(
            track.seconds(),
            (frames - 1) as f32 / crate::human_motion::POSE_HZ
        );
        assert_eq!(a.facial_motion.unwrap().speaking, station == 0);
        assert!(clip.0.iter().all(|f| f.face.is_none()));
        let skin = body.activity_skin.as_ref().unwrap();
        let rig = a.take_rig(&body);
        let bounds = skin.envelopes(&clip, rig);
        assert_eq!(bounds, skin.envelopes_impl::<false>(&clip, rig));

        // Reselect on the previous generator. Compare the entire fitted
        // skeleton and drive, rather than only the end points of the gesture.
        let mut old = room.clone();
        old.generator_version = facial::TAKE_VERSION - 1;
        select(&mut old, &cfg);
        let mut prior = old
            .supported_activities
            .iter()
            .find(|x| x.actor_id == h.id)
            .unwrap()
            .clone();
        let fitted = build_for_scene(&old, h);
        assert!(fit_pedals(&mut prior, h, &fitted.local_joints));
        assert!(facial::Timeline::new(&prior, &fitted).is_none());
        assert_eq!(prior.facial_motion.is_some(), station == 0);
        let control = Clip::new(&prior, h, &fitted);
        assert_eq!(control.0.len(), clip.0.len());
        for (x, y) in clip.0.iter().zip(&control.0) {
            assert_eq!(
                (&x.joints, &x.bones, x.head, &x.fingers),
                (&y.joints, &y.bones, y.head, &y.fingers)
            );
        }
        let mut scratch = clip.0[0].clone();
        let mut blinks = 0;
        let mut blink = false;
        let mut aperture = 0_f32;
        let mut storage = None;
        let mut vertices = 0;
        for i in 0..frames {
            let t = i as f32 / (frames - 1) as f32;
            assert_eq!(prior.phase(t), a.phase(t));
            let pose = track.at(t);
            blinks += usize::from(pose.blink > 0.5 && !blink);
            blink = pose.blink > 0.5;
            aperture = aperture.max(pose.jaw);
            if station != 0 {
                assert_eq!((pose.tongue, pose.upper_lip_lift), (0., 0.));
                assert!(pose.jaw <= 0.33);
            }
            assert_eq!(track.at(1. - t), replay.at(1. - t));
            assert_eq!(pose, track.at(t));
            if i % 79 != 0 && i + 1 != frames {
                continue;
            }
            clip.sample_into(a.phase(t) / TAU, &mut scratch);
            track.apply(t, &mut scratch);
            let ptr = scratch.face.as_deref().unwrap() as *const _;
            assert_eq!(*storage.get_or_insert(ptr), ptr);
            let palette: Vec<_> = skin.palette.iter().map(|b| b.matrix(&scratch)).collect();
            let (lo, hi) = bounds.0;
            for (part, ids) in &skin.parts {
                for (&id, &p) in ids.iter().zip(&body.parts[part].positions) {
                    let v = palette[id as usize].transform_point3(Vec3::from(p));
                    assert!(
                        v.cmpge(lo - 0.00001).all() && v.cmple(hi + 0.00001).all(),
                        "{layout:?} {part:?} {v:?} at {t}"
                    );
                    vertices += 1;
                }
            }
        }
        assert!(vertices > 10000 && blinks >= 6 && aperture > 0.04);
        eprintln!("FACE_STATION {layout:?} actor={} body_keys={} blinks={blinks} peak_jaw={aperture:.3} vertices={vertices}",h.id,clip.0.len());
    }
}

#[test]
fn changing_body_cadence_does_not_repeat_expressions_or_resynchronize_people() {
    let mut room =
        IndoorManifest::generate_with_humans(93006, IndoorLayout::Conference, 0.65, 0, 1.).unwrap();
    select(&mut room, &config(640));
    let mut a = room
        .supported_activities
        .iter()
        .find(|a| kind(a) == 0)
        .unwrap()
        .clone();
    let h = room.humans.iter().find(|h| h.id == a.actor_id).unwrap();
    let body = build_for_scene(&room, h);
    let mut distinct = std::collections::BTreeSet::new();
    let mut changed = 0;
    let mut starts = 0;
    for seed in 0..96 {
        let motion = a.facial_motion.as_mut().unwrap();
        motion.seed = seed;
        motion.speaking = seed % 2 == 0;
        a.cycles = 8.;
        a.cadence_variation = 0.;
        a.start_cycle = 0.25;
        let track = facial::Timeline::new(&a, &body).unwrap();
        let mut other = a.clone();
        other.cycles = 14.;
        other.start_cycle = 0.76;
        other.cadence_variation = 0.18;
        let shifted = facial::Timeline::new(&other, &body).unwrap();
        starts += usize::from(track.at(0.) != facial::Action::default());
        let mut blink = vec![];
        for i in 0..256 {
            let t = i as f32 / 256.;
            let p = track.at(t);
            assert_eq!(p, shifted.at(t));
            if p.blink > 0.5 {
                blink.push(i);
            }
            if i < 224 {
                assert_eq!(a.phase(t), a.phase(t + 0.125));
                changed += usize::from(p != track.at(t + 0.125));
            }
        }
        distinct.insert(blink);
    }
    assert_eq!(distinct.len(), 96);
    assert!((15..90).contains(&starts) && changed > 10000);
    eprintln!("FACE_REPETITION subjects=96 active_starts={starts} unique_blink_sequences={} changed={changed}/{}", distinct.len(), 96*224);
}

#[test]
#[ignore = "paired full-room admission, body key storage and CPU cost"]
fn paired_seating_and_exercise_admission() {
    use crate::scene::procedural_indoor::{motion, preparation::SceneGeometry};
    use std::{collections::BTreeSet, time::Instant};
    let cfg = config(320);
    let mut totals = [[0; 4]; 2];
    let mut animated = [[0; 4]; 2];
    let mut timing = [[0.; 2]; 2];
    let mut keys = [[0; 2]; 2];
    let mut changed = 0;
    let mut rooms = 0;
    for layout in [
        IndoorLayout::Conference,
        IndoorLayout::Cafeteria,
        IndoorLayout::LectureHall,
        IndoorLayout::FitnessRoom,
        IndoorLayout::YogaStudio,
        IndoorLayout::CyclingStudio,
    ] {
        for seed in 93000..93004 {
            let mut base =
                IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.9).unwrap();
            stage(&mut base, &cfg);
            base.sample_cameras(1).unwrap();
            let mut ids = [BTreeSet::new(), BTreeSet::new()];
            for i in [rooms % 2, 1 - rooms % 2] {
                let mut room = base.clone();
                room.generator_version = facial::TAKE_VERSION - 1 + i as u32;
                select(&mut room, &cfg);
                let start = Instant::now();
                let (mut geometry, _) = bevy::tasks::block_on(SceneGeometry::build(&room));
                timing[i][0] += start.elapsed().as_secs_f64();
                let start = Instant::now();
                motion::prepare(&mut room, &mut geometry);
                timing[i][1] += start.elapsed().as_secs_f64();
                room.fast_human_motion
                    .as_ref()
                    .unwrap()
                    .validate(&room)
                    .unwrap();
                for a in &room.supported_activities {
                    let j = room.humans.iter().position(|h| h.id == a.actor_id).unwrap();
                    let body = &geometry.humans[j];
                    let clip = body.fast_clip.as_ref().unwrap();
                    let k = kind(a);
                    assert!(a.swept_bounds.is_some());
                    totals[i][k] += 1;
                    animated[i][k] += usize::from(a.facial_motion.is_some());
                    keys[i][0] += clip.0.len();
                    keys[i][1] += clip.0.iter().filter(|f| f.face.is_some()).count();
                    ids[i].insert((a.actor_id, k));
                }
            }
            changed += ids[0].symmetric_difference(&ids[1]).count();
            rooms += 1;
        }
    }
    eprintln!("FACE_PANEL rooms={rooms} admitted={totals:?} faces={animated:?} changed_ids={changed} body_and_face_keys={keys:?} build_and_admission_seconds={timing:?}");
    assert!(animated[1].iter().all(|&n| n > 0));
    assert_eq!(keys[1][1], 0);
}

#[test]
fn equipment_cadence_survives_long_takes_and_changes_in_cast_ownership() {
    use crate::scene::procedural_indoor::motion;
    let mut count = [0; 4];
    let mut cycles = [[0_f32; 2]; 4];
    for layout in [
        IndoorLayout::CyclingStudio,
        IndoorLayout::FitnessRoom,
        IndoorLayout::YogaStudio,
    ] {
        for seed in 93000..93006 {
            let base = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 1.).unwrap();
            let draw = |version, frames, fraction| {
                let mut room = base.clone();
                room.generator_version = version;
                room.indoor_motion = Some(motion::IndoorMotionReport::new(
                    motion::IndoorMotionConfig {
                        supported_person_fraction: 1.,
                        ..default()
                    },
                ));
                let mut cfg = config(frames);
                cfg.fraction = fraction;
                select(&mut room, &cfg);
                if fraction == 0. {
                    assert!(room.fast_human_motion.as_ref().unwrap().selected.is_empty());
                }
                room.supported_activities
            };
            let version = facial::TAKE_VERSION;
            let long = draw(version, 1200, 0.);
            let short = draw(version, 160, 0.);
            let direct = draw(version, 1200, 1.);
            let old = draw(version - 1, 1200, 0.);
            assert_eq!(old.len(), long.len());
            for a in long.iter().filter(|a| kind(a) > 0) {
                let k = kind(a);
                let b = short.iter().find(|x| x.actor_id == a.actor_id).unwrap();
                let prior = old.iter().find(|x| x.actor_id == a.actor_id).unwrap();
                if let Some(actor) = direct.iter().find(|x| x.actor_id == a.actor_id) {
                    assert_eq!(a, actor);
                }
                assert_eq!(a.start_cycle, b.start_cycle);
                assert!(a.start_cycle > 0.);
                assert!((a.cycles / 59.95 - b.cycles / 7.95).abs() < 1e-5);
                assert!(prior.facial_motion.is_none());
                assert!(!a.facial_motion.unwrap().speaking);
                assert_eq!(a.facial_motion.unwrap().seed, b.facial_motion.unwrap().seed);
                let range = match k {
                    1 => 0.62..1.43,
                    2 => 0.62..1.11,
                    _ => 0.08..0.24,
                };
                assert!(range.contains(&(a.cycles / 59.95)));
                count[k] += 1;
                cycles[k][0] += prior.cycles;
                cycles[k][1] += a.cycles;
            }
        }
    }
    eprintln!("STATION_DURATION counts={count:?} cycles_over_59_95_s={cycles:?}");
    assert!(count[1..].iter().all(|&n| n > 0));
}
