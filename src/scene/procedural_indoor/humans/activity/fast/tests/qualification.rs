use super::*;
use crate::scene::procedural_indoor::{motion, preparation::SceneGeometry};

#[test]
fn furnished_walkers_keep_admitted_phrases_and_quiet_routes() {
    let cfg = HumanMotionConfig {
        locomotion_fraction: 1.,
        ..policy()
    };
    let mut counts = [0; 3];
    for seed in 93000..93024 {
        let mut room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Hallway, 0.65, 0, 0.85)
                .unwrap();
        stage(&mut room, &cfg);
        select(&mut room, &cfg);
        let (mut geometry, _) = bevy::tasks::block_on(SceneGeometry::build(&room));
        motion::prepare(&mut room, &mut geometry);
        let motion = room.fast_human_motion.as_ref().unwrap();
        motion.validate(&room).unwrap();
        for a in motion.actors.iter().filter(|a| a.action == Action::Walk) {
            counts[usize::from(a.gestures.is_some())] += 1;
            assert!(!a.swept_bounds.is_empty());
            if let Some(s) = a.gestures.as_ref().and_then(|g| {
                g.strokes.iter().find(|s| {
                    s.kind == StrokeKind::Greeting
                        && s.start_s >= 0.
                        && (s.start_s + s.duration_s) * 20. < (motion.frames - 1) as f32
                })
            }) {
                let actor = room.humans.iter().position(|h| h.id == a.actor_id).unwrap();
                let clip = geometry.humans[actor].fast_clip.as_ref().unwrap();
                let start = (s.start_s * 20.).round() as usize;
                let end = ((s.start_s + s.duration_s) * 20.).round() as usize;
                let distance = clip.0[start].joints[0]
                    .xz()
                    .distance(clip.0[end].joints[0].xz());
                if distance > 0.4 {
                    counts[2] += 1;
                    eprintln!("WALK_GREETING room={seed} actor={} start_s={:.3} duration_s={:.3} travel_m={distance:.2}", a.actor_id,s.start_s,s.duration_s);
                }
            }
        }
        if counts.iter().all(|&n| n >= 2) {
            break;
        }
    }
    assert!(
        counts.iter().all(|&n| n >= 2),
        "admitted quiet, gesturing, travelling greetings: {counts:?}"
    );
}

#[test]
#[ignore = "bounded full-mesh admission and CPU timing panel"]
fn fast_furnished_room_panel() {
    use std::{collections::BTreeMap, time::Instant};
    let mut accepted = BTreeMap::new();
    let mut mat_flows = BTreeMap::new();
    let mut cardio = BTreeMap::new();
    let mut total = 0;
    let mut selected_count = 0;
    let (mut phrases, mut listeners, mut strokes) = (0, 0, 0);
    let mut floor_heights = [Vec::new(), Vec::new()];
    let mut timings = Vec::new();
    let mut walk_seeds = Vec::new();
    let mut pickups = Vec::new();
    let mut pickup_proposals = Vec::new();
    for layout in [
        IndoorLayout::Hallway,
        IndoorLayout::Coworking,
        IndoorLayout::Conference,
        IndoorLayout::Gymnasium,
        IndoorLayout::CyclingStudio,
        IndoorLayout::FitnessRoom,
        IndoorLayout::YogaStudio,
    ] {
        let end = if layout == IndoorLayout::Gymnasium {
            93024
        } else {
            93006
        };
        for seed in 93000..end {
            let mut room =
                IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.85).unwrap();
            let mut cfg = HumanMotionConfig {
                locomotion_fraction: if layout == IndoorLayout::Gymnasium {
                    0.
                } else {
                    0.55
                },
                ..policy()
            };
            if layout == IndoorLayout::Gymnasium {
                cfg.prompt_sampling.floor = 12.;
            }
            let start = Instant::now();
            stage(&mut room, &cfg);
            let staging = start.elapsed();
            room.sample_cameras(1).unwrap();
            let begin = Instant::now();
            select(&mut room, &cfg);
            let selected = staging + begin.elapsed();
            let start = Instant::now();
            let (mut g, _) = bevy::tasks::block_on(SceneGeometry::build(&room));
            let build = start.elapsed();
            if layout == IndoorLayout::Gymnasium {
                for t in &room.fast_human_motion.as_ref().unwrap().actors {
                    if let Some(p) = t.pickup {
                        let i = room.humans.iter().position(|h| h.id == t.actor_id).unwrap();
                        let clip = t.clip(cfg.frames, &room.humans[i], &g.humans[i]);
                        pickup_proposals.push((
                            seed,
                            t.actor_id,
                            p.clears_body(&clip, t.frequency_hz),
                        ));
                    }
                }
            }
            let start = Instant::now();
            motion::prepare(&mut room, &mut g);
            let admission = start.elapsed();
            let m = room.fast_human_motion.as_ref().unwrap();
            m.validate(&room).unwrap();
            for a in &m.actors {
                if let Some(g) = &a.gestures {
                    phrases += 1;
                    listeners += usize::from(g.listener.is_some());
                    strokes += g.strokes.len();
                }
                if let Some(p) = a.pickup {
                    pickups.push((seed, a.actor_id, p.object_id));
                    let ball = pickup::LiftedBall::new(
                        m,
                        p.object_id,
                        room.objects[p.object_id].transform(),
                    )
                    .unwrap();
                    let i = room.humans.iter().position(|h| h.id == a.actor_id).unwrap();
                    assert!(p.clears_body(g.humans[i].fast_clip.as_ref().unwrap(), a.frequency_hz));
                    assert!(
                        ball.transform(0.5 / (a.frequency_hz * (m.frames - 1) as f32 / 20.))
                            .translation
                            .y
                            > 0.5
                    );
                }
            }
            let r = m.report(&room);
            total += r.procedural_actors.len();
            selected_count += m.selected.len();
            assert_eq!(
                r.rejected.len() + r.procedural_actors.len(),
                m.selected.len()
            );
            for a in &m.actors {
                *accepted.entry(format!("{:?}", a.action)).or_insert(0) += 1;
                if a.action == Action::Walk {
                    walk_seeds.push((format!("{layout:?}"), seed, a.actor_id));
                }
                let i = room.humans.iter().position(|h| h.id == a.actor_id).unwrap();
                let clip = g.humans[i].fast_clip.as_ref().unwrap();
                if let Some(motion) = &a.floor_motion {
                    let heights = &mut floor_heights[usize::from(a.action == Action::FloorReach)];
                    for e in &motion.efforts {
                        let frame = 20.
                            * (e.start_s
                                + (e.descent_fraction + 0.5 * e.hold_fraction) * e.duration_s);
                        if (0.0..=(m.frames - 1) as f32).contains(&frame) {
                            heights.push(
                                clip.0[frame.round() as usize].joints
                                    [8 + 4 * usize::from(e.right_hand)]
                                .y,
                            );
                        }
                    }
                }
            }
            for a in &room.supported_activities {
                if a.cardio_form.is_some() {
                    let station = if a.action == SupportedAction::BeltWalk {
                        "treadmill"
                    } else {
                        "cycle"
                    };
                    *cardio.entry(station).or_insert(0_usize) += 1;
                    assert!(a.swept_bounds.is_some());
                }
                if let Some(flow) = a.mat_flow {
                    mat_flows
                        .entry(format!("{flow:?}"))
                        .or_insert_with(Vec::new)
                        .push((seed, a.actor_id));
                }
                *accepted
                    .entry(
                        match a.action {
                            SupportedAction::Seated { .. } => "Seated",
                            SupportedAction::Pedal { .. } => "Cycle",
                            SupportedAction::BeltWalk => "Treadmill",
                            SupportedAction::Stretch => "Yoga",
                        }
                        .into(),
                    )
                    .or_insert(0) += 1;
            }
            timings.push([
                selected.as_secs_f64() * 1000.,
                build.as_secs_f64() * 1000.,
                admission.as_secs_f64() * 1000.,
            ]);
        }
    }
    eprintln!("GESTURE_ROOM admitted_takes={phrases} with_listener={listeners} strokes={strokes}");
    for (kind, mut heights) in ["bend", "floor_reach"].into_iter().zip(floor_heights) {
        heights.sort_by(f32::total_cmp);
        let n = heights.len();
        assert!(n > 10);
        eprintln!(
            "FLOOR_ROOMS action={kind} completed={n} hand_landmark_height_p10_p50_p90_m={:?}",
            [10, 50, 90].map(|p| heights[(n - 1) * p / 100])
        );
    }
    let percentile = |col: usize, idx: usize| {
        let mut v: Vec<_> = timings.iter().map(|t| t[col]).collect();
        v.sort_by(f64::total_cmp);
        v[(v.len() - 1) * idx / 100]
    };
    eprintln!(
        "PANEL {}",
        serde_json::json!({"rooms":timings.len(),"requested":selected_count,"accepted":total,"actions":accepted,"mat_flows":mat_flows,"cardio":cardio,"walks":walk_seeds,"pickups":pickups,"pickup_proposals":pickup_proposals,"median_ms":[percentile(0,50),percentile(1,50),percentile(2,50)],"p95_ms":[percentile(0,95),percentile(1,95),percentile(2,95)]})
    );
    for a in ["Walk", "Yoga", "Treadmill", "Cycle", "Seated", "PickUp"] {
        assert!(accepted.contains_key(a), "missing {a}");
    }
}

#[test]
#[ignore = "CPU pose construction timing for fitted actors"]
fn fast_clip_cost_at_eight_and_sixty_seconds() {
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
    let body = crate::scene::procedural_indoor::humans::body::build_gesturing(&h);
    for frames in [160, 1200] {
        let mut walking = take(Action::Walk);
        walking.gaze_lead_seconds = 0.5;
        let d = if frames == 160 { 5.4 } else { 14.3 };
        walking.route = vec![
            RouteKey {
                frame: 0,
                position: Vec2::ZERO,
                yaw: 0.,
                distance_m: 0.,
            },
            RouteKey {
                frame: frames - 1,
                position: Vec2::new(0., -d),
                yaw: 0.,
                distance_m: d,
            },
        ];
        let mut rolling = walking.clone();
        rolling.walking_form = Some(WalkingForm::sample(true, 399, &mut stream(1, 0)));
        let mut gesturing = rolling.clone();
        gesturing.sample_gestures(490, &h, frames, 399);
        let mut adapted = walking.clone();
        adapted.walking_form = Some(WalkingForm::sample(true, 400, &mut stream(1, 0)));
        let mut expressive = adapted.clone();
        expressive.sample_gestures(490, &h, frames, 400);
        let mut balanced = walking.clone();
        balanced.walking_form = Some(WalkingForm::sample(true, 401, &mut stream(1, 0)));
        let mut calling = balanced.clone();
        calling.sample_gestures(490, &h, frames, 401);
        let mut paced = walking.clone();
        paced.walking_form = Some(WalkingForm::sample(true, 402, &mut stream(1, 0)));
        let mut waving = paced.clone();
        waving.sample_gestures(490, &h, frames, 402);
        let mut dense = rolling.clone();
        dense.route = (0..frames)
            .map(|frame| {
                let distance_m = d * (frame as f32 / (frames - 1) as f32);
                RouteKey {
                    frame,
                    position: Vec2::new(0., -distance_m),
                    yaw: 0.,
                    distance_m,
                }
            })
            .collect();
        let mut dense_old = dense.clone();
        dense_old.walking_form = None;
        let cases = [
            ("wave", take(Action::Wave)),
            ("previous_walk", walking),
            ("399_walk", rolling),
            ("400_walk", adapted),
            ("401_walk", balanced),
            ("402_walk", paced),
            ("399_gesturing_walk", gesturing),
            ("400_gesturing_walk", expressive),
            ("401_gesturing_walk", calling),
            ("402_gesturing_walk", waving),
            ("previous_dense_walk", dense_old),
            ("rolling_dense_walk", dense),
        ];
        let mut timings = vec![Vec::new(); cases.len()];
        for round in 0..48 {
            for j in 0..cases.len() {
                let i = (j + round) % cases.len();
                let start = Instant::now();
                let clip = black_box(cases[i].1.clip(frames, &h, &body));
                timings[i].push(start.elapsed().as_secs_f64() * 1000.);
                assert_eq!(clip.0.len(), frames);
            }
        }
        for ((label, _), mut ms) in cases.into_iter().zip(timings) {
            ms.sort_by(f64::total_cmp);
            eprintln!(
                "POSE {label} {frames} frames median {:.3} ms p95 {:.3} ms",
                ms[24], ms[45]
            );
        }
    }
}

#[test]
#[ignore = "CPU preparation cost for one fitted chair occupant"]
fn seated_phrase_cost_is_bounded_by_its_period() {
    use std::{hint::black_box, time::Instant};
    let h = sample_person(
        422,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::SeatedTalking,
        Some(0),
        false,
    );
    let body = crate::scene::procedural_indoor::humans::body::build_gesturing(&h);
    let mut old = SupportedActivity::sample(&h, 1.).unwrap();
    old.seated_gesture = Some(SeatedGesture::Explain);
    let mut new = old.clone();
    new.seated_gesture = None;
    new.seated_phrases =
        (0..64).find_map(|i| SeatedPhrases::sample(&h, &new, 0.30, 1., &mut stream(h.seed, i)));
    let period = new.seated_phrases.as_ref().unwrap().period_s;
    let reference = Clip::new(&new, &h, &body);
    assert!(reference.0.len() <= 146);
    for duration in [8., 60.] {
        new.cycles = duration / period;
        let long = Clip::new(&new, &h, &body);
        assert_eq!(long.0.len(), reference.0.len());
        assert!(long
            .0
            .iter()
            .zip(&reference.0)
            .all(|(a, b)| a.bones == b.bones && a.fingers == b.fingers));
    }
    let mut elapsed = [vec![], vec![]];
    for i in 0..64 {
        for k in [i % 2, 1 - i % 2] {
            let start = Instant::now();
            black_box(Clip::new([&old, &new][k], &h, &body));
            elapsed[k].push(start.elapsed().as_secs_f64() * 1000.);
        }
    }
    for (i, samples) in elapsed.iter_mut().enumerate() {
        samples.sort_by(f64::total_cmp);
        eprintln!(
            "SEATED_CPU variant={} median_ms={:.4} p95_ms={:.4} keys={}",
            ["single", "two_strokes"][i],
            samples[32],
            samples[60],
            if i == 0 { STEPS + 1 } else { reference.0.len() }
        );
    }
}

#[test]
#[ignore = "CPU bounded clearance timing on the actual dressed skin"]
fn early_and_complete_sweeps_on_a_sixty_second_pose_sequence() {
    use std::{hint::black_box, time::Instant};
    let mut room =
        IndoorManifest::generate_with_humans(93002, IndoorLayout::Hallway, 0.65, 0, 0.85).unwrap();
    let cfg = policy();
    stage(&mut room, &cfg);
    select(&mut room, &cfg);
    let actor = &room.fast_human_motion.as_ref().unwrap().actors[0];
    let h = room.humans.iter().find(|h| h.id == actor.actor_id).unwrap();
    let body = crate::scene::procedural_indoor::humans::body::build_for_scene(&room, h);
    let clip = take(Action::Wave).clip(1200, h, &body);
    let skin = body.activity_skin.as_ref().unwrap();
    let full: Vec<_> = skin.pose_sweeps(&clip).collect();
    assert_eq!(full.len(), 240);
    let mut timings = [vec![], vec![]];
    for _ in 0..32 {
        let start = Instant::now();
        assert_eq!(black_box(skin.pose_sweeps(&clip).next()), Some(full[0]));
        timings[0].push(start.elapsed().as_secs_f64() * 1000.);
        let start = Instant::now();
        assert_eq!(
            black_box(skin.pose_sweeps(&clip).last()),
            full.last().copied()
        );
        timings[1].push(start.elapsed().as_secs_f64() * 1000.);
    }
    let medians = timings.map(|mut v| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    });
    eprintln!(
        "SWEEP_MEDIAN_MS first_block={} whole_clip={}",
        medians[0], medians[1]
    );
}

#[test]
#[ignore = "CPU admission timing of archived and current gaits in the same furnished rooms"]
fn paired_furnished_walk_admission() {
    use std::time::Instant;
    let mut rows = Vec::new();
    let cfg = HumanMotionConfig {
        locomotion_fraction: 0.55,
        ..policy()
    };
    for layout in [
        IndoorLayout::Hallway,
        IndoorLayout::Conference,
        IndoorLayout::Coworking,
        IndoorLayout::FitnessRoom,
    ] {
        for seed in 93000..93006 {
            let mut template =
                IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.85).unwrap();
            stage(&mut template, &cfg);
            template.sample_cameras(1).unwrap();
            select(&mut template, &cfg);
            let proposed = template
                .fast_human_motion
                .as_ref()
                .unwrap()
                .actors
                .iter()
                .filter(|t| t.walking_form.is_some())
                .count();
            if proposed == 0 {
                continue;
            }
            // Re-run selection with each recipe version on the identical
            // furnished layout and actor cast. Alternate the order by room.
            let mut ms = [0.; 2];
            let mut walkers = [0; 2];
            for arm in (0..2).map(|i| (i + rows.len()) % 2) {
                let mut room = template.clone();
                room.generator_version = 401 + arm as u32;
                select(&mut room, &cfg);
                let (mut geometry, _) = bevy::tasks::block_on(SceneGeometry::build(&room));
                let start = Instant::now();
                motion::prepare(&mut room, &mut geometry);
                ms[arm] = 1000. * start.elapsed().as_secs_f64();
                let motion = room.fast_human_motion.as_ref().unwrap();
                motion.validate(&room).unwrap();
                walkers[arm] = motion
                    .actors
                    .iter()
                    .filter(|t| t.action == Action::Walk)
                    .count();
            }
            rows.push(serde_json::json!({"layout":format!("{layout:?}"),"seed":seed,"proposed":proposed,"walkers":walkers,"admission_ms":ms}));
        }
    }
    assert!(rows.len() >= 8);
    eprintln!("PAIRED_ADMISSION {}", serde_json::to_string(&rows).unwrap());
}
