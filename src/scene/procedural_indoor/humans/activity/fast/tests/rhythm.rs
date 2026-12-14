use super::*;
use crate::scene::procedural_indoor::{motion, preparation::SceneGeometry};

fn prompt(action: Action) -> HumanMotionConfig {
    let mut cfg = policy();
    cfg.locomotion_fraction = 0.;
    cfg.frames = 160;
    let w = &mut cfg.prompt_sampling;
    w.gesture = 0.;
    w.idle = 0.;
    w.floor = 0.;
    w.dance = if action == Action::Sway { 1. } else { 0. };
    w.exercise = if action == Action::Stretch { 1. } else { 0. };
    cfg
}

#[test]
fn exercise_and_dance_respect_energy_and_occupied_counters() {
    let mut room = (2600..2664)
        .find_map(|seed| {
            let room =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Kitchen, 0.65, 0, 0.75)
                    .unwrap();
            room.humans
                .iter()
                .any(|h| h.workstation.is_some())
                .then_some(room)
        })
        .unwrap();
    let worker = room
        .humans
        .iter()
        .find(|h| h.workstation.is_some())
        .unwrap()
        .clone();
    room.humans = vec![worker.clone()];
    let actor = |room: &mut IndoorManifest, cfg: &HumanMotionConfig| {
        select(room, cfg);
        room.fast_human_motion
            .as_ref()
            .unwrap()
            .actors
            .first()
            .cloned()
    };
    for action in [Action::Stretch, Action::Sway] {
        let mut cfg = prompt(action);
        room.humans[0] = worker.clone();
        assert!(actor(&mut room, &cfg).is_none());
        room.generator_version = STANDING_VERSION - 1;
        assert_eq!(actor(&mut room, &cfg).unwrap().action, action);
        let previous = room.fast_human_motion.as_ref().unwrap();
        previous.validate(&room).unwrap();
        room.generator_version = STANDING_VERSION;
        assert!(previous
            .validate(&room)
            .unwrap_err()
            .contains("free standing actor"));
        cfg.prompt_sampling.gesture = 1.;
        assert_eq!(actor(&mut room, &cfg).unwrap().action, Action::Reach);
        cfg.prompt_sampling.gesture = 0.;
        room.humans[0] = crate::scene::procedural_indoor::humans::standing_at(
            &worker,
            worker.position,
            worker.yaw,
            worker.neighbor,
        );
        assert!(room.humans[0].workstation.is_none());
        cfg.energetic_fraction = 0.;
        let slow = actor(&mut room, &cfg).unwrap();
        assert_eq!(slow.action, action);
        assert_eq!(slow, actor(&mut room, &cfg).unwrap());
        cfg.energetic_fraction = 1.;
        let fast = actor(&mut room, &cfg).unwrap();
        assert_eq!(fast.action, action);
        assert_eq!(
            (fast.phase, fast.lead, fast.amplitude),
            (slow.phase, slow.lead, slow.amplitude)
        );
        assert!(fast.frequency_hz > slow.frequency_hz);
    }
}

fn travel(clip: &Clip) -> f32 {
    clip.0
        .windows(2)
        .map(|pair| {
            [8, 12]
                .iter()
                .map(|&k| pair[0].joints[k].distance(pair[1].joints[k]))
                .sum::<f32>()
        })
        .sum()
}

#[test]
fn independent_standing_arms_follow_fitted_limbs_and_retries_reduce_motion() {
    let mut peak_step = [0_f32; 2];
    let mut min_clearance = [f32::INFINITY; 2];
    let mut asymmetric = [[0; 2]; 2];
    let mut smaller = [[0; 2]; 2];
    for seed in 80..104 {
        let pose = [
            HumanPoseKind::StandingRelaxed,
            HumanPoseKind::StandingReading,
            HumanPoseKind::StandingWalking,
            HumanPoseKind::StandingPresenting,
        ][seed % 4];
        let h = sample_person(seed as u64, 0, Vec3::ZERO, 0., pose, None, false);
        let body = build_human(&h);
        let j = &body.local_joints;
        for (i, action) in [Action::Stretch, Action::Sway].into_iter().enumerate() {
            let mut t = take(action);
            t.lead = if seed % 2 == 0 { 1. } else { -1. };
            t.frequency_hz = [0.26, 0.90][i];
            t.phase = seed as f32 * 0.29;
            let mut reduced = t.clone();
            reduced.amplitude *= 0.6;
            for (version_index, version) in [STANDING_VERSION - 1, STANDING_VERSION]
                .into_iter()
                .enumerate()
            {
                let clip = t.clip_at_version(160, &h, &body, version);
                let retry = reduced.clip_at_version(160, &h, &body, version);
                smaller[i][version_index] += usize::from(travel(&retry) < 0.85 * travel(&clip));
                asymmetric[i][version_index] += usize::from(clip.0.iter().any(|f| {
                    let elevation = |k: usize| f.joints[k + 2].y - f.joints[k].y;
                    (elevation(5) - elevation(9)).abs() > 0.08
                }));
                if version_index == 0 {
                    continue;
                }
                let replay: Take =
                    serde_json::from_slice(&serde_json::to_vec(&t).unwrap()).unwrap();
                let replay = replay.clip(160, &h, &body);
                let moving = clip.moving_bones();
                assert!(!moving[15] && !moving[19]);
                for (f, again) in clip.0.iter().zip(&replay.0) {
                    assert_eq!(f.joints, again.joints);
                    assert_eq!(f.bones, again.bones);
                    assert!(f
                        .bones
                        .iter()
                        .all(|m| m.is_finite() && m.determinant() > 0.98));
                    for k in [15, 19] {
                        assert_eq!(f.joints[k..k + 2], j[k..k + 2]);
                    }
                    for k in [5, 9, 13, 17] {
                        for b in k..k + 3 {
                            let error = (f.joints[b].distance(f.joints[b + 1])
                                - j[b].distance(j[b + 1]))
                            .abs();
                            assert!(error < 0.0003, "{seed} {action:?} {b} {error}");
                        }
                    }
                    for hand in [8, 12] {
                        min_clearance[i] =
                            min_clearance[i].min(f.joints[hand].distance(f.joints[4]));
                    }
                }
                for pair in clip.0.windows(2) {
                    for k in [4, 6, 7, 8, 10, 11, 12, 14, 18] {
                        peak_step[i] =
                            peak_step[i].max(pair[0].joints[k].distance(pair[1].joints[k]));
                    }
                }
            }
        }
    }
    eprintln!("RHYTHM stretch/sway, each 24 fits. old/new asymmetric={asymmetric:?} smaller={smaller:?}, peak_50ms_m={peak_step:?} hand_head_min_m={min_clearance:?}");
    for i in 0..2 {
        assert!(asymmetric[i][1] >= 14);
        assert_eq!(smaller[i][1], 24);
        assert!(peak_step[i] < 0.21 && min_clearance[i] > 0.15);
    }
}

#[test]
#[ignore = "paired CPU qualification on furnished rooms"]
fn paired_standing_rhythm() {
    use std::time::Instant;
    for action in [Action::Stretch, Action::Sway] {
        let cfg = prompt(action);
        let mut counts = [[0; 3]; 2];
        let mut ms = [0.; 2];
        for layout in [
            IndoorLayout::OpenOffice,
            IndoorLayout::Gallery,
            IndoorLayout::Coworking,
        ] {
            for seed in 93000..93004 {
                let mut base =
                    IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.85).unwrap();
                stage(&mut base, &cfg);
                base.sample_cameras(1).unwrap();
                for i in [seed as usize % 2, 1 - seed as usize % 2] {
                    let mut room = base.clone();
                    room.generator_version = STANDING_VERSION - 1 + i as u32;
                    select(&mut room, &cfg);
                    counts[i][0] += room.fast_human_motion.as_ref().unwrap().actors.len();
                    let (mut geo, _) = bevy::tasks::block_on(SceneGeometry::build(&room));
                    let start = Instant::now();
                    motion::prepare(&mut room, &mut geo);
                    ms[i] += start.elapsed().as_secs_f64() * 1e3;
                    let fast = room.fast_human_motion.as_ref().unwrap();
                    fast.validate(&room).unwrap();
                    for take in &fast.actors {
                        assert_eq!(take.action, action);
                        counts[i][1] += 1;
                        counts[i][2] += usize::from(take.amplitude < 0.63);
                        assert!(!take.swept_bounds.is_empty());
                    }
                    eprintln!(
                        "RHYTHM {layout:?} {seed} version={} admitted={}",
                        room.generator_version,
                        fast.actors.len()
                    );
                }
            }
        }
        eprintln!("RHYTHM_PANEL {action:?} proposed/admitted/reduced={counts:?} prepare_ms={ms:?}");
        assert!(counts[1][1] > 0 && counts[0][0] == counts[1][0]);
    }
}

#[test]
#[ignore = "interleaved CPU cost of fitting 8 s and 60 s standing clips"]
fn paired_standing_clip_cost() {
    use std::{hint::black_box, time::Instant};
    let h = sample_person(
        422,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingWalking,
        None,
        false,
    );
    let body = build_human(&h);
    for action in [Action::Stretch, Action::Sway] {
        let mut t = take(action);
        if action == Action::Sway {
            t.frequency_hz = 0.9;
        }
        for frames in [160, 1200] {
            let mut times = [vec![], vec![]];
            for pair in 0..18 {
                t.phase = 0.73 * pair as f32;
                for i in [pair % 2, 1 - pair % 2] {
                    let start = Instant::now();
                    let clip = black_box(t.clip_at_version(
                        frames,
                        &h,
                        &body,
                        STANDING_VERSION - 1 + i as u32,
                    ));
                    let ms = start.elapsed().as_secs_f64() * 1e3;
                    if pair >= 2 {
                        times[i].push(ms);
                    }
                    assert_eq!(clip.0.len(), frames);
                    // Regression check for a long seek. Prefixes cannot
                    // depend on the number of later frames requested.
                    if frames == 1200 && i == 1 {
                        let short = t.clip_at_version(160, &h, &body, STANDING_VERSION);
                        for (a, b) in short.0.iter().zip(&clip.0) {
                            assert_eq!(a.bones, b.bones);
                        }
                    }
                }
            }
            let median = times.map(|mut v| {
                v.sort_by(f64::total_cmp);
                0.5 * (v[7] + v[8])
            });
            eprintln!("RHYTHM_CPU {action:?} keys={frames} old/new median_ms={median:?}");
        }
    }
}

fn standing_exercise_room(seed: u64, layout: IndoorLayout, action: Action) -> IndoorManifest {
    let mut room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.85).unwrap();
    let cfg = prompt(action);
    stage(&mut room, &cfg);
    select(&mut room, &cfg);
    room
}

#[test]
fn standing_stretches_keep_their_actual_sweep_clear_next_to_the_stairs() {
    let base = standing_exercise_room(93003, IndoorLayout::OpenOffice, Action::Stretch);
    let (mut geometry, _) = bevy::tasks::block_on(SceneGeometry::build(&base));
    let mut room = base.clone();
    motion::prepare_world(&mut room, &mut geometry);
    let fast = room.fast_human_motion.as_ref().unwrap();
    fast.validate(&room).unwrap();
    assert_eq!(fast.actors.len(), 2);
    assert!(fast.actors.iter().any(|a| a.amplitude >= 0.63));
    for actor in &fast.actors {
        assert_eq!(actor.action, Action::Stretch);
        let person = room
            .humans
            .iter()
            .position(|h| h.id == actor.actor_id)
            .unwrap();
        let tf = room.humans[person].transform();
        let body = &geometry.humans[person];
        let clip = body.fast_clip.as_ref().unwrap();
        let skin = body.activity_skin.as_ref().unwrap();
        let moving = clip.moving_bones();
        let &[(lo, hi)] = actor.swept_bounds.as_slice() else {
            panic!("one continuous reservation per stationary reach");
        };
        assert!(room.motion_reservations().any(|b| b == (lo, hi)));
        // The first failures on bone boxes were on blocks 0, 7 and 8.
        // Include the shared endpoints, fully raised arm and last hold.
        let last = (fast.frames - 1) * 2;
        let mut count = 0;
        for half in [0, 5, 10, 70, 75, 80, 85, 90, last / 2, last - 1, last] {
            let frame = clip.normalized(half as f32 / last as f32);
            let palette: Vec<_> = skin
                .palette
                .iter()
                .map(|b| b.first_moving_bone(&moving).map(|_| b.matrix(&frame)))
                .collect();
            for (part, ids) in &skin.parts {
                for (&id, &p) in ids.iter().zip(&body.parts[part].positions) {
                    let Some(m) = palette[id as usize] else {
                        continue;
                    };
                    let v = tf.transform_point(m.transform_point3(p.into()));
                    assert!(
                        v.cmpge(lo - 0.00003).all() && v.cmple(hi + 0.00003).all(),
                        "actor {} key {half}/{last} {part:?} {v}",
                        actor.actor_id
                    );
                    count += 1;
                }
            }
        }
        assert!(count > 10_000);
    }
    // A genuine obstruction must still reject both amplitudes. Move the
    // second standing person onto the first, without resampling either take.
    let mut blocked = base;
    let first = room
        .humans
        .iter()
        .position(|h| h.id == fast.actors[0].actor_id)
        .unwrap();
    let second = room
        .humans
        .iter()
        .position(|h| h.id == fast.actors[1].actor_id)
        .unwrap();
    blocked.humans[second].position = blocked.humans[first].position;
    motion::prepare_world(&mut blocked, &mut geometry);
    assert!(blocked.fast_human_motion.unwrap().actors.is_empty());
    for i in [first, second] {
        assert!(geometry.humans[i].fast_clip.is_none());
    }
}

#[test]
#[ignore = "paired clearance and CPU timing on the same people and furnished rooms"]
fn fitted_standing_population() {
    for action in [Action::Stretch, Action::Sway] {
        let mut counts = [[0; 3]; 2];
        let mut elapsed = [0.; 2];
        let mut support_differences = 0;
        for layout in [
            IndoorLayout::OpenOffice,
            IndoorLayout::Gallery,
            IndoorLayout::Coworking,
        ] {
            for seed in 93000..93016 {
                let room = standing_exercise_room(seed, layout, action);
                let proposals = room.fast_human_motion.as_ref().unwrap().actors.len();
                if proposals == 0 {
                    continue;
                }
                let (mut geometry, _) = bevy::tasks::block_on(SceneGeometry::build(&room));
                let mut supports = None;
                for i in [seed as usize % 2, 1 - seed as usize % 2] {
                    let mut trial = room.clone();
                    trial.generator_version = [493, 494][i];
                    let start = std::time::Instant::now();
                    motion::prepare_world(&mut trial, &mut geometry);
                    elapsed[i] += start.elapsed().as_secs_f64() * 1e3;
                    let fast = trial.fast_human_motion.as_ref().unwrap();
                    fast.validate(&trial).unwrap();
                    assert!(fast
                        .actors
                        .iter()
                        .all(|t| t.action == action && t.swept_bounds.len() == 1));
                    let full = fast.actors.iter().filter(|t| t.amplitude >= 0.63).count();
                    counts[i][0] += proposals;
                    counts[i][1] += fast.actors.len();
                    counts[i][2] += full;
                    if let Some(first) = &supports {
                        support_differences += usize::from(first != &trial.supported_activities);
                    } else {
                        supports = Some(trial.supported_activities);
                    }
                }
            }
        }
        eprintln!("STANDING_CLEARANCE {action:?} proposed_admitted_full={counts:?} prepare_ms={elapsed:?} other_station_changes={support_differences}");
        assert!(counts[0][0] >= 50 && counts[0][0] == counts[1][0]);
        assert!(counts[1][1] >= counts[0][1]);
    }
}
