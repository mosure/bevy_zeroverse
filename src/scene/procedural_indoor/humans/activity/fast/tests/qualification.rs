use super::*;
use crate::scene::procedural_indoor::{motion, preparation::SceneGeometry};

#[test]
fn furnished_walkers_keep_admitted_phrases_and_quiet_routes() {
    let cfg = HumanMotionConfig {
        locomotion_fraction: 1.,
        ..policy()
    };
    let mut counts = [0; 3];
    let has_greeting = |a: &Take, frames: usize| {
        a.gestures.as_ref().is_some_and(|g| {
            g.strokes.iter().any(|s| {
                s.kind == StrokeKind::Greeting
                    && s.start_s >= 0.
                    && (s.start_s + s.duration_s) * 20. < (frames - 1) as f32
            })
        })
    };
    for seed in 93000..93128 {
        let mut room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Hallway, 0.65, 0, 0.85)
                .unwrap();
        stage(&mut room, &cfg);
        select(&mut room, &cfg);
        let candidates = room.fast_human_motion.as_ref().unwrap();
        // Once the two common cases are qualified, only build a room
        // that can add a full travelling greeting to this panel.
        if counts[0] >= 2
            && counts[1] >= 2
            && !candidates
                .actors
                .iter()
                .any(|a| a.action == Action::Walk && has_greeting(a, candidates.frames))
        {
            continue;
        }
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
    let mut envelope_cost = [0.; 2];
    let mut envelopes = 0;
    let verify_holds = std::env::var_os("ZEROVERSE_CHECK_POSE_BOUNDS").is_some();
    let mut eye_tracks = 0;
    let mut visible_follow = 0;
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
            check_shared_aisles(m);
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
                if a.action == Action::Look
                    && clip
                        .0
                        .iter()
                        .any(|f| f.joints[5].distance(g.humans[i].local_joints[5]) > 0.004)
                {
                    visible_follow += 1;
                }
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
            for (id, clock) in m
                .actors
                .iter()
                .map(|t| (t.actor_id, t.facial_motion))
                .chain(
                    room.supported_activities
                        .iter()
                        .map(|t| (t.actor_id, t.facial_motion)),
                )
            {
                let i = room.humans.iter().position(|h| h.id == id).unwrap();
                let body = &g.humans[i];
                let clip = body.fast_clip.as_ref().unwrap();
                eye_tracks += usize::from(
                    clock.is_some()
                        && (clip.moving_bones()[4]
                            || room
                                .supported_activities
                                .iter()
                                .any(|a| a.actor_id == id && a.take_rig(body).is_some()))
                        && body
                            .facial_rig
                            .as_ref()
                            .is_some_and(|r| r.attention() && r.optics.is_some()),
                );
            }
            if verify_holds {
                for a in &room.supported_activities {
                    let i = room.humans.iter().position(|h| h.id == a.actor_id).unwrap();
                    let body = &g.humans[i];
                    let skin = body.activity_skin.as_ref().unwrap();
                    let clip = body.fast_clip.as_ref().unwrap();
                    let mut reference = None;
                    for path in [envelopes % 2, 1 - envelopes % 2] {
                        let t = Instant::now();
                        let result = if path == 0 {
                            skin.envelopes_impl::<false>(clip, a.take_rig(body))
                        } else {
                            skin.envelopes(clip, a.take_rig(body))
                        };
                        envelope_cost[path] += t.elapsed().as_secs_f64();
                        if let Some(bounds) = reference {
                            assert_eq!(bounds, result);
                        } else {
                            reference = Some(result);
                        }
                    }
                    envelopes += 1;
                }
            }
            timings.push([
                selected.as_secs_f64() * 1000.,
                build.as_secs_f64() * 1000.,
                admission.as_secs_f64() * 1000.,
            ]);
        }
    }
    if verify_holds {
        eprintln!("ENVELOPES actors={envelopes} seconds_dense_and_skip={envelope_cost:?}");
    }
    eprintln!("ATTENTION_ROOM moving_eye_candidates={eye_tracks} looks_with_shoulder_follow={visible_follow}");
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
    let full: Vec<_> = skin.pose_sweeps(&clip, None).collect();
    assert_eq!(full.len(), 240);
    let mut timings = [vec![], vec![]];
    for _ in 0..32 {
        let start = Instant::now();
        assert_eq!(
            black_box(skin.pose_sweeps(&clip, None).next()),
            Some(full[0])
        );
        timings[0].push(start.elapsed().as_secs_f64() * 1000.);
        let start = Instant::now();
        assert_eq!(
            black_box(skin.pose_sweeps(&clip, None).last()),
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

#[test]
#[ignore = "furnished social orientation and fast motion population panel"]
fn furnished_conversation_panel() {
    use crate::scene::procedural_indoor::{envelope::polygon, layout::segment_hits_box};
    let policy = policy();
    let eye = |h: &IndoorHuman| h.transform().transform_point(h.joints[4]);
    let facing = |h: &IndoorHuman, target: Vec3| {
        let forward = h.transform().rotation * rig::head_rotation(&h.joints, h) * Vec3::NEG_Z;
        forward.dot((target - eye(h)).normalize_or_zero()) > 0.8660254
    };
    let mut totals = [0usize; 9];
    for layout in [
        IndoorLayout::OpenOffice,
        IndoorLayout::Coworking,
        IndoorLayout::Conference,
        IndoorLayout::LectureHall,
        IndoorLayout::Cafeteria,
        IndoorLayout::Restaurant,
        IndoorLayout::Gallery,
        IndoorLayout::Hallway,
    ] {
        // People, conversational poses, clear peer, one-way and mutual facing,
        // proposed conversations, addressed, reciprocated, proposed walks.
        let mut counts = [0usize; 9];
        let mut elapsed = [std::time::Duration::ZERO; 2];
        for seed in 94300..94324 {
            let start = std::time::Instant::now();
            let mut room =
                IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.85).unwrap();
            elapsed[0] += start.elapsed();
            crate::scene::procedural_indoor::humans::validate(&room)
                .unwrap_or_else(|e| panic!("{layout:?} {seed}: {e}"));
            let obstacles = room.camera_obstacles();
            let clear = |h: &IndoorHuman, peer: &IndoorHuman| {
                let a = eye(h);
                let b = eye(peer);
                peer.id != h.id
                    && h.neighbor == peer.neighbor
                    && (0.8..=3.5).contains(&a.distance(b))
                    && room
                        .envelope
                        .as_ref()
                        .is_none_or(|e| polygon::segment_inside(&e.footprint, a.xz(), b.xz(), 0.))
                    && !obstacles
                        .iter()
                        .copied()
                        .chain(room.objects.iter().map(|o| o.bounds()))
                        .chain(
                            room.humans
                                .iter()
                                .filter(|p| p.id != h.id && p.id != peer.id)
                                .map(|p| p.bounds()),
                        )
                        .any(|(lo, hi)| segment_hits_box(a, b, lo, hi))
            };
            counts[0] += room.humans.len();
            for h in room
                .humans
                .iter()
                .filter(|h| h.pose == HumanPoseKind::StandingConversation && !h.neighbor)
            {
                counts[1] += 1;
                let mut best = 0;
                for peer in room.humans.iter().filter(|p| clear(h, p)) {
                    let level = if !facing(h, eye(peer)) {
                        1
                    } else if facing(peer, eye(h)) {
                        3
                    } else {
                        2
                    };
                    best = best.max(level);
                }
                for count in &mut counts[2..2 + best] {
                    *count += 1;
                }
            }
            let start = std::time::Instant::now();
            stage(&mut room, &policy);
            select(&mut room, &policy);
            elapsed[1] += start.elapsed();
            for t in &room.fast_human_motion.as_ref().unwrap().actors {
                if t.action == Action::Walk {
                    counts[8] += 1;
                }
                if t.action != Action::Converse {
                    continue;
                }
                counts[5] += 1;
                if let Some(l) = t.gestures.as_ref().and_then(|g| g.listener) {
                    counts[6] += 1;
                    let peer = room.humans.iter().find(|p| p.id == l.actor_id).unwrap();
                    let h = room.humans.iter().find(|p| p.id == t.actor_id).unwrap();
                    if facing(peer, eye(h)) {
                        counts[7] += 1;
                    }
                }
            }
        }
        for (total, count) in totals.iter_mut().zip(counts) {
            *total += count;
        }
        eprintln!(
            "SOCIAL {layout:?} {counts:?} ms {:?}",
            elapsed.map(|x| x.as_millis())
        );
    }
    // Require both genuine exchanges and people free to look elsewhere.
    assert!(
        totals[4] >= 20 && totals[4] < totals[2] && totals[2] < totals[1],
        "{totals:?}"
    );
    assert!(totals[8] > 450, "{totals:?}");
}

/// Every walking participant sees the same normalized time. No two fitted
/// sweeps may intersect in the same quarter second or an adjacent one.
fn check_shared_aisles(m: &FastHumanMotion) {
    for (i, a) in m
        .actors
        .iter()
        .enumerate()
        .filter(|(_, a)| a.action == Action::Walk)
    {
        assert_eq!(a.swept_bounds.len(), (m.frames - 1).div_ceil(5));
        for b in m.actors[..i].iter().filter(|b| b.action == Action::Walk) {
            for (j, &(lo, hi)) in a.swept_bounds.iter().enumerate() {
                for (k, &(min, max)) in b
                    .swept_bounds
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| k.abs_diff(j) <= 1)
                {
                    assert!(
                        !lo.cmplt(max).all() || !hi.cmpgt(min).all(),
                        "actors {} and {} at blocks {j} and {k}",
                        a.actor_id,
                        b.actor_id
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "paired fitted walking admission across furnished crowds"]
fn furnished_shared_aisles_panel() {
    let cfg = HumanMotionConfig {
        max_actors: 12,
        locomotion_fraction: 0.92,
        ..policy()
    };
    for layout in [
        IndoorLayout::Cafeteria,
        IndoorLayout::Coworking,
        IndoorLayout::Gallery,
        IndoorLayout::LectureHall,
    ] {
        for seed in 94300..94306 {
            let mut room =
                IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.85).unwrap();
            stage(&mut room, &cfg);
            select(&mut room, &cfg);
            let (mut geometry, _) = bevy::tasks::block_on(SceneGeometry::build(&room));
            let version = room.generator_version;
            let mut results = [(0, 0, 0); 3];
            let proposals = room
                .fast_human_motion
                .as_ref()
                .unwrap()
                .actors
                .iter()
                .filter(|t| t.action == Action::Walk)
                .count();
            // Same bodies, clocks and motion proposals. Alternate which
            // admission rule gets the first access to the fitted assemblies.
            for arm in (0..3).map(|i| (seed as usize + i) % 3) {
                let v = [457, 458, version][arm];
                let mut trial = room.clone();
                trial.generator_version = v;
                if v < 459 {
                    trial
                        .fast_human_motion
                        .as_mut()
                        .unwrap()
                        .clearance_fallbacks
                        .retain(|&a| a != Action::Reach);
                }
                let start = std::time::Instant::now();
                motion::prepare_world(&mut trial, &mut geometry);
                let ms = start.elapsed().as_millis();
                let m = trial.fast_human_motion.as_ref().unwrap();
                m.validate(&trial).unwrap();
                check_shared_aisles(m);
                let mut walked = 0.;
                let mut fallback = [0; 4];
                for t in &m.actors {
                    if let Some(last) = t.route.last() {
                        walked += last.distance_m;
                    }
                    if t.proposed == Some(Action::Walk) {
                        if v >= 459 {
                            assert!(
                                t.action != Action::Converse
                                    || t.gestures.as_ref().unwrap().listener.is_some()
                            );
                            if t.action == Action::Reach {
                                eprintln!("STRETCH_ROOM {layout:?} {seed} actor={}", t.actor_id);
                            }
                        }
                        fallback[match t.action {
                            Action::Converse
                                if t.gestures.as_ref().is_some_and(|g| g.listener.is_some()) =>
                            {
                                0
                            }
                            Action::Converse => 1,
                            Action::Look => 2,
                            _ => 3,
                        }] += 1;
                    }
                }
                eprintln!("WALK_ARM {layout:?} {seed} {v} {proposals} {walked:.3} {fallback:?}");
                results[arm] = (
                    m.actors.iter().filter(|t| t.action == Action::Walk).count(),
                    m.actors.len(),
                    ms,
                );
            }
            eprintln!("AISLES {layout:?} {seed} {results:?}");
        }
    }
}

#[test]
#[ignore = "paired free-motion admission and dressed boundary checks"]
fn paired_free_attention_admission() {
    use std::{collections::BTreeMap, time::Instant};
    let cfg = HumanMotionConfig {
        locomotion_fraction: 0.52,
        ..policy()
    };
    let mut admitted = [0; 2];
    let mut walking = [0; 2];
    let mut active = [[0; 2]; 2];
    let mut ms = [[[0.; 2]; 2]; 2];
    let (mut changed, mut vertices, mut rooms) = (0, 0usize, 0);
    for layout in [
        IndoorLayout::OpenOffice,
        IndoorLayout::Hallway,
        IndoorLayout::Gallery,
        IndoorLayout::Coworking,
    ] {
        for seed in 93000..93004 {
            let mut base =
                IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.85).unwrap();
            stage(&mut base, &cfg);
            base.sample_cameras(1).unwrap();
            let mut actors = [BTreeMap::new(), BTreeMap::new()];
            // Repeat in reverse order on the identical room. Each policy
            // goes first once, including on the most expensive rooms.
            let mut saved = [None, None];
            let first = rooms % 2;
            let second = 1 - first;
            for (pass, i) in [(0, first), (0, second), (1, second), (1, first)] {
                let mut room = base.clone();
                room.generator_version = 461 + i as u32;
                select(&mut room, &cfg);
                let start = Instant::now();
                let (mut geo, _) = bevy::tasks::block_on(SceneGeometry::build(&room));
                ms[pass][i][0] += start.elapsed().as_secs_f64() * 1e3;
                let start = Instant::now();
                motion::prepare(&mut room, &mut geo);
                ms[pass][i][1] += start.elapsed().as_secs_f64() * 1e3;
                let fast = room.fast_human_motion.as_ref().unwrap();
                fast.validate(&room).unwrap();
                if pass == 1 {
                    assert_eq!(saved[i].as_ref(), Some(fast));
                    continue;
                }
                saved[i] = Some(fast.clone());
                for take in &fast.actors {
                    admitted[i] += 1;
                    walking[i] += usize::from(take.action == Action::Walk);
                    actors[i].insert(take.actor_id, take.action);
                    let person = room
                        .humans
                        .iter()
                        .position(|h| h.id == take.actor_id)
                        .unwrap();
                    let tf = room.humans[person].transform();
                    let body = &geo.humans[person];
                    let clip = body.fast_clip.as_ref().unwrap();
                    let skin = body.activity_skin.as_ref().unwrap();
                    let moving = clip.moving_bones();
                    assert_eq!(clip.0.len(), fast.frames);
                    for (edge, (f, &(lo, hi))) in [
                        (&clip.0[0], take.swept_bounds.first().unwrap()),
                        (clip.0.last().unwrap(), take.swept_bounds.last().unwrap()),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        active[i][edge] += usize::from(f.face.is_some());
                        let palette: Vec<_> = skin
                            .palette
                            .iter()
                            .map(|b| b.first_moving_bone(&moving).map(|_| b.matrix(f)))
                            .collect();
                        for (part, ids) in &skin.parts {
                            for (&id, &p) in ids.iter().zip(&body.parts[part].positions) {
                                let Some(m) = palette[id as usize] else {
                                    continue;
                                };
                                let v = tf.transform_point(m.transform_point3(p.into()));
                                assert!(
                                    v.cmpge(lo - 0.00003).all() && v.cmple(hi + 0.00003).all(),
                                    "seed {seed} actor {} {part:?} endpoint {edge} {v} vs {lo} {hi}",
                                    take.actor_id
                                );
                                vertices += 1;
                            }
                        }
                    }
                }
            }
            changed += usize::from(actors[0] != actors[1]);
            rooms += 1;
        }
    }
    eprintln!("FREE_ADMISSION rooms={rooms} accepted={admitted:?} walking={walking:?} changed_rooms={changed} endpoint_faces={active:?} swept_vertices={vertices} build_fit_ms={ms:?}");
    assert!(
        vertices > 0 && walking[1] > 0 && active[0] == [0; 2] && active[1].iter().all(|&v| v > 0)
    );
}
