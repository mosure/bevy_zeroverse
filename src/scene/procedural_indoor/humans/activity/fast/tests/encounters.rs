use super::*;
use crate::scene::procedural_indoor::humans::activity::pose::Frame;
use crate::scene::procedural_indoor::{motion, preparation::SceneGeometry};

fn flexion(j: &[Vec3; 21], k: usize) -> f32 {
    (j[k + 1] - j[k])
        .angle_between(j[k + 2] - j[k + 1])
        .to_degrees()
}

#[test]
fn free_elbows_relax_at_a_stop_and_share_the_forward_swing_with_the_shoulders() {
    let mut rest = [Vec::new(), Vec::new()];
    let mut reach = [0_f32; 2];
    let mut arc = Vec::new();
    let mut face = f32::INFINITY;
    let mut lean = Vec::new();
    for seed in [5, 22, 81, 106, 241, 422, 773, 1950] {
        let h = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingWalking,
            None,
            false,
        );
        let body = build_human(&h);
        let current = walking::walk_version(&h, seed, 402);
        let prev = walking::walk_version(&h, seed, 401);
        let new = current.clip(180, &h, &body);
        let old = prev.clip(180, &h, &body);
        let mut pitch_change = 0.0_f32;
        for (f, base) in new.0.iter().zip(&old.0) {
            assert_eq!(f.joints[13..], base.joints[13..]);
            // Thigh, shin and foot carry skin weights. Each toe tip is a
            // landmark transformed by the foot, already compared above.
            for k in [13, 17] {
                assert_eq!(f.bones[k..k + 3], base.bones[k..k + 3]);
            }
            assert_eq!(f.joints[..2], base.joints[..2]);
            pitch_change = pitch_change.max(
                (f.bones[2].transform_vector3(Vec3::Y))
                    .angle_between(base.bones[2].transform_vector3(Vec3::Y))
                    .to_degrees(),
            );
            for k in [5, 9] {
                for i in k..k + 3 {
                    assert!(
                        (f.joints[i].distance(f.joints[i + 1])
                            - body.local_joints[i].distance(body.local_joints[i + 1]))
                        .abs()
                            < 0.0003
                    );
                    assert!(f.bones[i].is_finite() && f.bones[i].determinant() > 0.98);
                }
                face = face.min(f.joints[k + 3].distance(f.joints[4]));
            }
        }
        lean.push(pitch_change);
        let arms = current.walking_form.unwrap().carriage.unwrap();
        for (i, k) in [5, 9].into_iter().enumerate() {
            if arms.response.unwrap().arm_hold[i] != 0. {
                continue;
            }
            for (n, clip) in [&old, &new].into_iter().enumerate() {
                rest[n].push(flexion(&clip.0[178].joints, k));
            }
            let mut span = [f32::INFINITY, f32::NEG_INFINITY];
            for f in &new.0[16..56] {
                let d = f.joints[k + 2].z - f.joints[k].z;
                span = [span[0].min(d), span[1].max(d)];
                assert!((4.0..96.).contains(&flexion(&f.joints, k)));
            }
            arc.push(span[1] - span[0]);
        }
        // Measured displacement on the same route, shortened or lengthened
        // in metric space. The foot clock and the fitting are otherwise shared.
        for (i, scale) in [0.56, 1.43].into_iter().enumerate() {
            let mut t = current.clone();
            for v in &mut t.route {
                v.position *= scale;
                v.distance_m *= scale;
            }
            let clip = t.clip(180, &h, &body);
            for k in [5, 9] {
                let (lo, hi) = clip.0[16..58]
                    .iter()
                    .map(|f| f.joints[k + 2].z - f.joints[k].z)
                    .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), p| {
                        (a.min(p), b.max(p))
                    });
                reach[i] += hi - lo;
            }
        }
        let replay: Take = serde_json::from_str(&serde_json::to_string(&current).unwrap()).unwrap();
        assert_eq!(
            replay.clip(180, &h, &body).normalized(0.43).bones,
            new.normalized(0.43).bones
        );
    }
    for v in &mut rest {
        v.sort_by(f32::total_cmp);
    }
    arc.sort_by(f32::total_cmp);
    let med = rest.each_ref().map(|v| v[v.len() / 2]);
    eprintln!("SWING free_arms={} resting_median_deg={med:?} resting_range_deg={:?} straight_line_arc_m={:?} slow_brisk_mean_wrist_travel_m={:?} min_face_m={face:.3}",
        arc.len(),[rest[1][0],*rest[1].last().unwrap()],[arc[0],*arc.last().unwrap()],reach.map(|v|v/16.));
    assert!(rest[1].iter().all(|v| (7.0..34.).contains(v)) && med[0] - med[1] > 14.);
    assert!(reach[1] > 1.2 * reach[0] && face > 0.36 && arc.last().unwrap() - arc[0] > 0.12);
    lean.sort_by(f32::total_cmp);
    eprintln!(
        "PACE_PITCH peak_range_deg={:?}",
        [lean[0], *lean.last().unwrap()]
    );
    assert!(lean[0] > 0.7 && *lean.last().unwrap() < 8.);
}

fn pass_fixture() -> (IndoorManifest, Take) {
    let mut scene =
        IndoorManifest::generate_with_humans(93000, IndoorLayout::Hallway, 0.65, 0, 1.).unwrap();
    scene.envelope = None;
    scene.program = None;
    scene.objects.clear();
    scene.humans = vec![
        sample_person(
            22,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingWalking,
            None,
            false,
        ),
        sample_person(
            115,
            1,
            Vec3::new(1.2, 0., -3.45),
            0.8,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        ),
    ];
    let mut t = walking::walk_version(&scene.humans[0], 22, 402);
    t.sample_gestures(12, &scene.humans[0], 180, 402);
    let g = t.gestures.as_mut().unwrap();
    g.strokes.truncate(1);
    let s = &mut g.strokes[0];
    s.start_s = 1.1;
    s.duration_s = 1.9;
    s.kind = StrokeKind::Beat;
    s.wave_arc = None;
    s.other_hand = 0.;
    s.right_lead = false;
    (scene, t)
}

#[test]
fn walkers_direct_a_greeting_at_a_visible_stationary_peer_before_raising_the_near_hand() {
    let (mut scene, template) = pass_fixture();
    for sign in [-1., 1.] {
        scene.humans[1].position.x = sign * 1.2;
        let mut t = template.clone();
        gesture::assign_listeners(&scene, std::slice::from_mut(&mut t));
        let p = t.gestures.as_ref().unwrap();
        let cue = p.passing_greeting.unwrap();
        assert_eq!(cue.listener.actor_id, 1);
        assert_eq!(cue.stroke, 0);
        assert_eq!(p.strokes[0].right_lead, sign > 0.);
        assert!(p.valid(&t, 180, &scene));
        let mut invalid = p.clone();
        invalid.passing_greeting.as_mut().unwrap().stroke = p.strokes.len();
        assert!(!invalid.valid(&t, 180, &scene));
        invalid.passing_greeting.as_mut().unwrap().stroke = 0;
        invalid.passing_greeting.as_mut().unwrap().listener.actor_id = t.actor_id;
        assert!(!invalid.valid(&t, 180, &scene));
        let h = &scene.humans[0];
        let body = crate::scene::procedural_indoor::humans::body::build_gesturing(h);
        let clip = t.clip(180, h, &body);
        let mut plain = t.clone();
        plain.gestures.as_mut().unwrap().passing_greeting = None;
        let base = plain.clip(180, h, &body);
        let mut frames = 0;
        for (a, b) in clip.0.iter().zip(&base.0) {
            assert_eq!(a.joints[13..], b.joints[13..]);
            frames += 1;
        }
        let angle = |f: &Frame| {
            (f.head * Vec3::NEG_Z)
                .angle_between(cue.listener.head_local_m - f.joints[4])
                .to_degrees()
        };
        let at = |sec: f32| ((sec * 20.).round()) as usize;
        let s = &p.strokes[0];
        let before = at(s.start_s - 0.05);
        let mid = at(s.start_s + 0.50 * s.duration_s);
        let (before_error, unaddressed) = (angle(&clip.0[before]), angle(&base.0[before]));
        // A walker who already faces the peer needs a smaller adjustment.
        assert!(
            before_error <= 0.78 * unaddressed + 0.35,
            "side {sign} before lift: {before_error} versus {unaddressed} degrees"
        );
        assert!(angle(&clip.0[mid]) < 5., "error {}", angle(&clip.0[mid]));
        assert_eq!(clip.0[at(3.6)].bones, base.0[at(3.6)].bones);
        let wrist = if sign > 0. { 11 } else { 7 };
        let hand_toward = sign * (clip.0[mid].joints[wrist].x - base.0[mid].joints[wrist].x);
        assert!(
            hand_toward > 0.018,
            "gesture hand advanced only {hand_toward} m towards peer"
        );
        let replay: Take = serde_json::from_slice(&serde_json::to_vec(&t).unwrap()).unwrap();
        assert_eq!(
            clip.normalized(0.4).bones,
            replay.clip(180, h, &body).normalized(0.4).bones
        );
        eprintln!("PASS side={sign} peak_error_deg={:.2} undirected_deg={:.2} lead_deg={:.2} near_hand_towards_peer_m={hand_toward:.3} identical_leg_keys={frames}",
            angle(&clip.0[mid]),angle(&base.0[mid]),angle(&base.0[before])-angle(&clip.0[before]));
    }
    let check = |scene: &IndoorManifest, others: &[Take]| {
        let mut takes = vec![template.clone()];
        takes.extend_from_slice(others);
        gesture::assign_listeners(scene, &mut takes);
        takes[0].gestures.as_ref().unwrap().passing_greeting
    };
    let mut moving = template.clone();
    moving.actor_id = 1;
    assert!(check(&scene, &[moving]).is_none());
    scene.humans[1].neighbor = true;
    assert!(check(&scene, &[]).is_none());
    scene.humans[1].neighbor = false;
    scene.humans[1].position.z = 2.;
    assert!(check(&scene, &[]).is_none());
    scene.humans[1].position.z = -3.45;
    scene.generator_version = 401;
    assert!(check(&scene, &[]).is_none());
    scene.generator_version = 402;
    let mut wall = IndoorManifest::generate(13, IndoorLayout::Hallway, 0.65, 0)
        .unwrap()
        .objects[0]
        .clone();
    wall.position = Vec3::new(0.65, 1.5, -2.2);
    wall.size = Vec3::new(0.28, 3., 4.);
    wall.yaw = 0.;
    scene.objects.push(wall);
    assert!(check(&scene, &[]).is_none());
}

#[test]
fn greetings_have_different_sweep_rhythms_on_the_same_stroke_clock() {
    let mut rates = [f32::INFINITY, f32::NEG_INFINITY];
    let mut gains = rates;
    let (scene, _) = pass_fixture();
    let h = &scene.humans[0];
    let mut n = 0;
    let mut finger_styles = [0; 3];
    for seed in 0..96 {
        let mut a = take(Action::Wave);
        a.sample_gestures(seed, h, 160, 401);
        let mut b = take(Action::Wave);
        b.sample_gestures(seed, h, 160, 402);
        for (s, t) in a
            .gestures
            .unwrap()
            .strokes
            .into_iter()
            .zip(b.gestures.unwrap().strokes)
        {
            assert_eq!(
                (s.kind, s.start_s, s.duration_s, s.right_lead),
                (t.kind, t.start_s, t.duration_s, t.right_lead)
            );
            if let Some(old) = s.wave_arc {
                let new = t.wave_arc.unwrap();
                let r = new.rhythm.unwrap();
                finger_styles[if r.finger_roll == 0. {
                    0
                } else if r.finger_roll > 0. {
                    1
                } else {
                    2
                }] += 1;
                assert!(old.rhythm.is_none());
                assert_eq!(new.frequency_hz, old.frequency_hz);
                rates = [
                    rates[0].min(r.initial_rate_bias),
                    rates[1].max(r.initial_rate_bias),
                ];
                gains = [
                    gains[0].min(r.amplitude_change),
                    gains[1].max(r.amplitude_change),
                ];
                let span = 1. / new.frequency_hz.abs();
                assert!(new.sweep(span, span).abs() < 1e-5);
                if (new.sweep(0.25 * span, span) - old.sweep(0.25 * span, span)).abs() > 0.05 {
                    n += 1;
                }
            }
        }
    }
    assert!(rates[0] < -0.30 && rates[1] > 0.34 && gains[0] < -0.39 && gains[1] > 0.25 && n > 50);
    assert!(
        finger_styles[0] > finger_styles[1] + finger_styles[2]
            && finger_styles[1..].iter().all(|&k| k > 3)
    );
    eprintln!("WAVE_RHYTHM sampled_rate_bias={rates:?} amplitude_change={gains:?} clearly_changed_quarter_cycles={n} open_index_little_first={finger_styles:?}");
}

#[test]
#[ignore = "sample furnished routes, then fit and clear the actual actors who greet a peer"]
fn furnished_passing_greetings() {
    let mut counts = [0; 4];
    let mut examples = 0;
    let cfg = HumanMotionConfig {
        locomotion_fraction: 0.66,
        ..policy()
    };
    for layout in [
        IndoorLayout::Hallway,
        IndoorLayout::Conference,
        IndoorLayout::OpenOffice,
        IndoorLayout::Cafeteria,
    ] {
        for seed in 93000..93024 {
            let mut scene =
                IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.85).unwrap();
            stage(&mut scene, &cfg);
            select(&mut scene, &cfg);
            counts[0] += 1;
            let actors = &scene.fast_human_motion.as_ref().unwrap().actors;
            counts[1] += actors.iter().filter(|t| t.action == Action::Walk).count();
            counts[2] += actors
                .iter()
                .filter(|t| t.action == Action::Walk && t.gestures.is_some())
                .count();
            let mut targets = actors
                .iter()
                .filter(|t| {
                    t.gestures
                        .as_ref()
                        .is_some_and(|g| g.passing_greeting.is_some())
                })
                .peekable();
            if targets.peek().is_none() {
                continue;
            }
            counts[3] += targets.count();
            if examples >= 4 {
                continue;
            }
            scene.sample_cameras(1).unwrap();
            let (mut geometry, _) = bevy::tasks::block_on(SceneGeometry::build(&scene));
            motion::prepare_world(&mut scene, &mut geometry);
            let m = scene.fast_human_motion.as_ref().unwrap();
            m.validate(&scene).unwrap();
            for actor in &m.actors {
                if let Some((g, cue)) = actor
                    .gestures
                    .as_ref()
                    .and_then(|g| Some((g, g.passing_greeting?)))
                {
                    examples += 1;
                    eprintln!("FURNISHED_PASS {layout:?} seed={seed} actor={} listener={} kind={:?} start_s={:.3}",actor.actor_id,cue.listener.actor_id,g.strokes[cue.stroke].kind,g.strokes[cue.stroke].start_s);
                }
            }
        }
    }
    eprintln!("PASS_PANEL rooms_walkers_expressive_addressed={counts:?} verified_after_clearance={examples}");
    assert!(counts[1] > counts[2] && counts[2] > counts[3] && examples > 0);
}

/// Reverse the second route so both people approach on opposite sides of
/// the aisle. The fitted recipient is moving, never a fixed world point.
#[test]
fn walking_recipient_tracks_fitted_head_only_after_clearance() {
    let (mut room, original) = pass_fixture();
    room.generator_version = 460;
    let speaker = &room.humans[0];
    let body = crate::scene::procedural_indoor::humans::body::build_gesturing(speaker);
    let mut errors = [0_f32; 3];
    for side in [-1., 1.] {
        let other = sample_person(
            115,
            1,
            Vec3::new(1.32 * side, 0., -6.45),
            PI,
            HumanPoseKind::StandingWalking,
            None,
            false,
        );
        let mut walk = walking::walk_version(&other, 115, 460);
        walk.actor_id = 1;
        for key in &mut walk.route {
            key.position = 2. * other.position.xz() - key.position;
            key.yaw += PI;
        }
        let recipient = build_human(&other);
        let fitted = walk.clip(180, &other, &recipient);
        let mut scene = room.clone();
        scene.humans[1] = other;
        let prepare = |r: &IndoorManifest, clip: &Clip| {
            let mut t = original.clone();
            Audience::new(&[walk.clone(), t.clone()]).fit_encounter(
                r,
                &r.humans[0],
                &mut t,
                std::iter::once((&r.humans[1], clip)),
            );
            t
        };
        let mut t = prepare(&scene, &fitted);
        let g = t.gestures.as_ref().unwrap();
        let cue = g.passing_greeting.unwrap();
        let s = &g.strokes[cue.stroke];
        assert!(cue.moving_head_local_m.is_some() && g.valid(&t, 180, &scene));
        assert_eq!(s.right_lead, side > 0.);
        assert_eq!(t.route, original.route);
        let json = serde_json::to_vec(&t).unwrap();
        let replay: Take = serde_json::from_slice(&json).unwrap();
        assert_eq!(replay, t);
        let clip = t.clip(180, speaker, &body);
        let control = original.clip(180, speaker, &body);
        let other_tf = scene.humans[1].transform();
        let mut checks = 0;
        for (i, f) in clip.0.iter().enumerate() {
            assert_eq!(f.joints[13..], control.0[i].joints[13..]);
            let elapsed = i as f32 / crate::human_motion::POSE_HZ - s.start_s;
            if i > 0 && elapsed.abs() < 0.3 + s.duration_s {
                errors[2] = errors[2].max(f.head.angle_between(clip.0[i - 1].head).to_degrees());
            }
            if !(0.32..=0.64).contains(&(elapsed / s.duration_s)) {
                continue;
            }
            let target = other_tf.transform_point(fitted.0[i].joints[4]);
            errors[0] = errors[0].max(cue.target(s, elapsed).distance(target));
            errors[1] = errors[1].max(
                (f.head * Vec3::NEG_Z)
                    .angle_between(target - f.joints[4])
                    .to_degrees(),
            );
            checks += 1;
        }
        assert!(checks >= 8);
        let mut m = FastHumanMotion {
            frames: 180,
            selected: vec![0, 1],
            strict: false,
            actors: vec![walk.clone(), t.clone()],
            clearance_fallbacks: vec![],
        };
        m.validate(&scene).unwrap();
        m.actors.swap(0, 1);
        assert!(m.validate(&scene).is_err());
        let mut invalid = g.clone();
        invalid
            .passing_greeting
            .as_mut()
            .unwrap()
            .moving_head_local_m
            .as_mut()
            .unwrap()[3]
            .x = f32::NAN;
        assert!(!invalid.valid(&t, 180, &scene));
        scene.generator_version = 459;
        assert!(!g.valid(&t, 180, &scene));
        scene.generator_version = 460;
        // In a new clearance pass a dropped recipient cannot remain a target.
        t.swept_bounds.push((Vec3::ZERO, Vec3::ONE));
        let admitted = t.clone();
        Audience::new(&[]).fit_encounter(
            &scene,
            speaker,
            &mut t,
            std::iter::once((&scene.humans[1], &fitted)),
        );
        assert_eq!(admitted, t);
        Audience::new(&[]).fit_encounter(&scene, speaker, &mut t, std::iter::empty());
        assert!(t.gestures.unwrap().passing_greeting.is_none());
        scene.humans[1].neighbor = true;
        assert!(prepare(&scene, &fitted)
            .gestures
            .unwrap()
            .passing_greeting
            .is_none());
        scene.humans[1].neighbor = false;
        let mut fixed = fitted.clone();
        fixed.0.fill(fitted.0[25].clone());
        assert!(prepare(&scene, &fixed)
            .gestures
            .unwrap()
            .passing_greeting
            .is_none());
        let mut wall = IndoorManifest::generate(13, IndoorLayout::Hallway, 0.65, 0)
            .unwrap()
            .objects[0]
            .clone();
        wall.position = Vec3::new(side * 0.61, 1.5, -3.);
        wall.size = Vec3::new(0.14, 3., 9.);
        wall.yaw = 0.;
        scene.objects.push(wall);
        assert!(prepare(&scene, &fitted)
            .gestures
            .unwrap()
            .passing_greeting
            .is_none());
    }
    eprintln!("WALK_PAIR max_target_m_gaze_deg_head_step_deg={errors:?}");
    assert!(
        errors[0] < 0.085 && errors[1] < 6. && errors[2] < 12.,
        "{errors:?}"
    );
}

#[test]
#[ignore = "matched 72-room motion and social exposure panel"]
fn fitted_encounters_panel() {
    let mut counts = [[0usize; 7]; 2];
    let mut timing = [Vec::new(), Vec::new()];
    for (n, layout) in [
        IndoorLayout::Cafeteria,
        IndoorLayout::Coworking,
        IndoorLayout::Gallery,
        IndoorLayout::LectureHall,
        IndoorLayout::Hallway,
        IndoorLayout::OpenOffice,
    ]
    .into_iter()
    .enumerate()
    {
        for seed in (93000..93008).chain(94300..if n < 4 { 94306 } else { 94300 }) {
            let crowded = seed >= 94300;
            let cfg = HumanMotionConfig {
                max_actors: if crowded { 12 } else { 8 },
                locomotion_fraction: if crowded { 0.92 } else { 0.66 },
                ..policy()
            };
            let mut room =
                IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.85).unwrap();
            stage(&mut room, &cfg);
            select(&mut room, &cfg);
            let (mut geometry, _) = bevy::tasks::block_on(SceneGeometry::build(&room));
            let mut control = None;
            for arm in [0, 1].map(|i| (seed as usize + n + i) % 2) {
                let mut scene = room.clone();
                scene.generator_version = 459 + arm as u32;
                let start = std::time::Instant::now();
                motion::prepare_world(&mut scene, &mut geometry);
                let us = start.elapsed().as_micros();
                timing[arm].push(us);
                let motion = scene.fast_human_motion.as_ref().unwrap();
                motion.validate(&scene).unwrap();
                let paths = motion
                    .actors
                    .iter()
                    .map(|t| (t.actor_id, t.action, t.route.clone(), t.walking_form))
                    .collect::<Vec<_>>();
                if let Some(first) = &control {
                    assert_eq!(first, &paths, "{layout:?} {seed}");
                } else {
                    control = Some(paths);
                }
                let mut row = [0usize; 7];
                row[0] = motion.actors.len();
                for t in &motion.actors {
                    if t.action != Action::Walk {
                        continue;
                    }
                    row[1] += 1;
                    let Some(g) = &t.gestures else { continue };
                    row[2] += 1;
                    for (i, s) in g.strokes.iter().enumerate() {
                        if let Some(cue) = g.passing_greeting.filter(|p| p.stroke == i) {
                            row[3] += 1;
                            if cue.moving_head_local_m.is_some() {
                                row[4] += 1;
                                let index =
                                    |id| scene.humans.iter().position(|h| h.id == id).unwrap();
                                let mid = (s.start_s + 0.50 * s.duration_s)
                                    * crate::human_motion::POSE_HZ
                                    / (motion.frames - 1) as f32;
                                let at = |i: usize| {
                                    geometry.humans[i]
                                        .fast_clip
                                        .as_ref()
                                        .unwrap()
                                        .normalized(mid)
                                };
                                let a = index(t.actor_id);
                                let b = index(cue.listener.actor_id);
                                let speaker = at(a);
                                let tf = scene.humans[a].transform();
                                let relative =
                                    scene.humans[b].transform().transform_point(at(b).joints[4])
                                        - tf.transform_point(speaker.joints[4]);
                                let error = (tf.rotation * speaker.head * Vec3::NEG_Z)
                                    .angle_between(relative)
                                    .to_degrees();
                                eprintln!("MOVING_PAIR {layout:?} seed={seed} actor={} peer={} kind={:?} mid_error_deg={error:.3}",t.actor_id,cue.listener.actor_id,s.kind);
                                assert!(error < 12.);
                            }
                        } else if s.kind.is_wave() || s.kind == StrokeKind::Beckon {
                            row[5] += 1;
                        } else if s.kind == StrokeKind::HandStretch {
                            row[6] += 1;
                            eprintln!("MOVING_HAND {layout:?} seed={seed} actor={}", t.actor_id);
                        }
                    }
                }
                eprintln!(
                    "SOCIAL {layout:?} {seed} {} {row:?} {us}",
                    scene.generator_version
                );
                for (x, y) in counts[arm].iter_mut().zip(row) {
                    *x += y;
                }
            }
        }
    }
    for t in &mut timing {
        t.sort_unstable();
    }
    eprintln!("SOCIAL_PANEL accepted_walks_expressive_addressed_moving_unaimed_flex={counts:?} median_p95_total_us={:?}", timing.map(|v| [v[35].midpoint(v[36]),v[67],v.iter().sum()]));
    assert!(counts[1][4] > 0 && counts[1][6] > 0 && counts[1][5] * 2 < counts[0][5]);
}
