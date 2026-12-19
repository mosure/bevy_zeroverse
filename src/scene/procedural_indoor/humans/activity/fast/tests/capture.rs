use super::*;

#[test]
#[ignore = "native optical replay of a real fast walking take"]
fn fast_walk_rgb_semantics_depth_and_pose_rewind_together() {
    optical(if std::env::var_os("ZEROVERSE_FAST_BALL").is_some() {
        Subject::Pickup
    } else {
        Subject::Walk
    });
}

#[test]
#[ignore = "native optical replay of a free standing turn and shoulder follow"]
fn standing_look_rewinds_rgb_depth_flow_and_projected_pose() {
    optical(Subject::Look);
}

#[test]
#[ignore = "native optical replay of standing hand gestures"]
fn standing_gestures_rewind_rgb_depth_flow_and_projected_pose() {
    optical(Subject::Gesture);
}

#[test]
#[ignore = "native optical replay of a speaker and a nearby listener"]
fn standing_conversation_rewinds_rgb_depth_flow_and_listener_pose() {
    optical(Subject::Conversation);
}

#[test]
#[ignore = "native optical replay of an admitted greeting during travel"]
fn walking_greeting_rewinds_rgb_depth_flow_and_projected_pose() {
    optical(Subject::WalkingGreeting);
}

#[test]
#[ignore = "native optical replay of a walker greeting an actual nearby person"]
fn passing_greeting_rewinds_rgb_depth_flow_pose_and_social_sightline() {
    optical(Subject::PassingGreeting);
}
#[test]
#[ignore = "native optical replay of a greeting between two moving people"]
fn moving_greeting_rewinds_both_walkers_and_their_sightline() {
    optical(Subject::MovingGreeting);
}
#[test]
#[ignore = "native optical replay of a walker glancing down at a moving hand"]
fn walking_hand_rewinds_rgb_depth_flow_and_projected_pose() {
    optical(Subject::WalkingHand);
}
#[test]
#[ignore = "native optical capture of a furnished route before, during and after a stop"]
fn walking_restart_rewinds_rgb_depth_flow_and_projected_pose() {
    optical(Subject::WalkingRestart);
}

mod dialogue;
mod hand;
mod oral_pixels;
mod seated;

#[test]
#[ignore = "native optical replay of a furnished floor reach"]
fn floor_reach_rewinds_rgb_depth_flow_and_projected_pose() {
    optical(Subject::FloorReach);
}

#[test]
#[ignore = "native optical replay of a blocked walker flexing their hand"]
fn waiting_hand_rewinds_rgb_depth_flow_and_projected_pose() {
    optical(Subject::Waiting);
}

#[test]
#[ignore = "native optical replay of standing exercise"]
fn standing_stretch_rewinds_rgb_depth_flow_and_projected_pose() {
    optical(Subject::Stretch);
}

#[test]
#[ignore = "native optical replay of standing dance"]
fn rhythmic_sway_rewinds_rgb_depth_flow_and_projected_pose() {
    optical(Subject::Sway);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Subject {
    Stretch,
    Sway,
    Waiting,
    Look,
    Walk,
    WalkingGreeting,
    PassingGreeting,
    MovingGreeting,
    WalkingHand,
    WalkingRestart,
    Pickup,
    Gesture,
    Conversation,
    FloorReach,
}
impl Subject {
    fn matches(self, take: &Take) -> bool {
        match self {
            Self::Stretch => take.action == Action::Stretch && take.amplitude >= 0.63,
            Self::Sway => take.action == Action::Sway && take.amplitude >= 0.63,
            Self::Waiting => {
                take.proposed == Some(Action::Walk)
                    && take
                        .gestures
                        .as_ref()
                        .is_some_and(|g| g.strokes[0].kind == StrokeKind::HandStretch)
            }
            Self::Look => take.action == Action::Look && take.amplitude > 0.6,
            Self::Walk => take.action == Action::Walk,
            Self::WalkingGreeting => take.action == Action::Walk && greeting(take).is_some(),
            Self::WalkingHand => take.action == Action::Walk && walking_hand(take).is_some(),
            Self::PassingGreeting | Self::MovingGreeting => {
                take.action == Action::Walk
                    && passing(take).is_some_and(|(cue, _)| {
                        cue.moving_head_local_m.is_some() == (self == Self::MovingGreeting)
                    })
            }
            Self::WalkingRestart => take.action == Action::Walk && pause(take).is_some(),
            Self::Pickup => take.action == Action::PickUp,
            Self::Gesture => take.gestures.is_some(),
            Self::Conversation => {
                take.action == Action::Converse
                    && take.gestures.as_ref().is_some_and(|g| g.listener.is_some())
            }
            Self::FloorReach => take.action == Action::FloorReach && take.floor_motion.is_some(),
        }
    }
}

fn walking_hand(take: &Take) -> Option<&Stroke> {
    take.gestures
        .as_ref()?
        .strokes
        .iter()
        .find(|s| s.kind == StrokeKind::HandStretch)
}
fn passing(take: &Take) -> Option<(PassingGreeting, &Stroke)> {
    let program = take.gestures.as_ref()?;
    let cue = program.passing_greeting?;
    Some((cue, &program.strokes[cue.stroke]))
}
fn pause(take: &Take) -> Option<(usize, usize)> {
    let last = take.route.last()?.frame;
    take.route.windows(2).find_map(|keys| {
        let (a, b) = (&keys[0], &keys[1]);
        (a.distance_m == b.distance_m
            && a.distance_m > 0.
            && a.frame >= 15
            && b.frame + 15 <= last
            && b.frame - a.frame >= 10)
            .then_some((a.frame, b.frame))
    })
}

fn greeting(take: &Take) -> Option<&Stroke> {
    let last = take.route.last()?.frame as f32;
    take.gestures.as_ref()?.strokes.iter().find(|s| {
        s.kind == StrokeKind::Greeting
            && s.start_s >= 0.
            && (s.start_s + s.duration_s) * 20. < last
            && gait::at(&take.route, s.start_s * 20., |k| k.frame as f32)
                .0
                .distance(
                    gait::at(&take.route, (s.start_s + s.duration_s) * 20., |k| {
                        k.frame as f32
                    })
                    .0,
                )
                > 0.4
    })
}

fn optical(subject: Subject) {
    use crate::scene::procedural_indoor::motion::capture_tests::{
        aim, capture_from, load, save_color_gallery, SAMPLER,
    };
    use crate::{
        app::BevyZeroverseConfig,
        render::{semantic::SemanticLabel, RenderMode},
        scene::ZeroverseSceneType,
    };
    let _guard = SAMPLER.lock().unwrap();
    let looking = subject == Subject::Look;
    let dialogue = subject == Subject::Conversation;
    let waiting = subject == Subject::Waiting;
    let gestures = subject == Subject::Gesture || dialogue || waiting;
    let moving = subject == Subject::MovingGreeting;
    let solo = subject == Subject::WalkingHand;
    let encounter = subject == Subject::PassingGreeting || moving;
    let greeting_walk = subject == Subject::WalkingGreeting || encounter || solo;
    let restart = subject == Subject::WalkingRestart;
    let floor = subject == Subject::FloorReach;
    let ball = subject == Subject::Pickup;
    let gallery_file = if floor {
        "ZEROVERSE_FAST_FLOOR_PNG"
    } else if gestures || greeting_walk {
        "ZEROVERSE_FAST_GESTURE_PNG"
    } else {
        "ZEROVERSE_FAST_STRIDE_PNG"
    };
    let gallery = !ball && !looking && std::env::var_os(gallery_file).is_some();
    let crowded = moving && std::env::var_os("ZEROVERSE_FAST_CROWD").is_some();
    let rhythm = matches!(subject, Subject::Stretch | Subject::Sway);
    let policy = if rhythm {
        serde_json::json!({"engine":"procedural","fraction":1,"max_actors":8,"locomotion_fraction":0,"frames":160,
            "prompt_sampling":{"gesture":0,"exercise":u8::from(subject == Subject::Stretch),"dance":u8::from(subject == Subject::Sway),"idle":0,"floor":0}})
    } else if waiting || crowded {
        serde_json::json!({"engine":"procedural","fraction":1,"max_actors":12,"locomotion_fraction":0.92})
    } else if looking {
        serde_json::json!({"engine":"procedural","fraction":1,"max_actors":8,"locomotion_fraction":0,
            "prompt_sampling":{"gesture":0,"exercise":0,"dance":0,"idle":1,"floor":0}})
    } else if floor {
        serde_json::json!({"engine":"procedural","fraction":1,"max_actors":8,"locomotion_fraction":0,"frames":320,
            "prompt_sampling":{"gesture":0,"exercise":0,"dance":0,"idle":0,"floor":1}})
    } else if gestures {
        serde_json::json!({"engine":"procedural","fraction":1,"max_actors":8,"locomotion_fraction":0,
            "prompt_sampling":{"gesture":1,"exercise":0,"dance":0,"idle":0,"floor":0}})
    } else if encounter || solo {
        serde_json::json!({"engine":"procedural","fraction":1,"max_actors":8,"locomotion_fraction":0.66})
    } else if restart {
        serde_json::json!({"engine":"procedural","fraction":1,"max_actors":8,"locomotion_fraction":1,
            "sequence_fraction":1,"prompt_sampling":{"gesture":0}})
    } else {
        serde_json::json!({"engine":"procedural","fraction":1,"max_actors":8,"locomotion_fraction":if ball{0}else{1},"prompt_sampling":{"floor":if ball{12.}else{0.35}}})
    };
    let gallery_frames = if floor {
        0..32
    } else if restart || greeting_walk {
        0..48
    } else if gestures {
        0..20
    } else {
        8..32
    };
    let modes = vec![
        RenderMode::Color,
        RenderMode::Depth,
        RenderMode::Semantic,
        RenderMode::OpticalFlow,
    ];
    let layout = if moving && !crowded {
        IndoorLayout::Gallery
    } else if encounter || waiting || solo {
        IndoorLayout::Cafeteria
    } else if dialogue {
        IndoorLayout::Gallery
    } else if gestures || floor || looking || rhythm {
        IndoorLayout::OpenOffice
    } else if ball {
        IndoorLayout::Gymnasium
    } else {
        IndoorLayout::Hallway
    };
    // The floor prompt also samples bends. These fixtures retain the named
    // action after the production body, camera and furniture clearance checks.
    let seed = std::env::var("ZEROVERSE_FAST_SEED")
        .ok()
        .map(|s| s.parse().expect("ZEROVERSE_FAST_SEED is a room seed"))
        .unwrap_or(match subject {
            Subject::Waiting => 94301,
            Subject::FloorReach => 93017,
            Subject::Gesture | Subject::Look | Subject::Stretch | Subject::Sway => 93003,
            Subject::Conversation => 94300,
            Subject::WalkingGreeting => 93075,
            Subject::PassingGreeting => 93013,
            Subject::MovingGreeting => {
                if crowded {
                    94305
                } else {
                    93006
                }
            }
            Subject::WalkingHand => 93001,
            Subject::WalkingRestart => 93002,
            Subject::Pickup | Subject::Walk => 93002,
        });
    let (mut app, scene) = load(BevyZeroverseConfig {
        indoor_seed: Some(seed),
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_density: 0.65,
        indoor_human_density: 0.85,
        human_motion: Some(policy.to_string()),
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        num_cameras: 1,
        width: 320.,
        height: 320.,
        playback_steps: if gallery {
            4 + gallery_frames.len() as u32
        } else {
            4
        },
        render_modes: modes.clone(),
        initialize_scene: false,
        headless: true,
        editor: false,
        keybinds: false,
        gizmos: false,
        image_copiers: true,
        ..default()
    });
    let report = app.world().resource::<HumanMotionReport>();
    assert_eq!(report.engine, HumanMotionEngine::Procedural);
    assert_eq!(report.stage, "Ready");
    assert_eq!(
        (
            report.model_loads,
            report.generated_batches,
            report.embedding_hits
        ),
        (0, 0, 0)
    );
    let fast = scene.fast_human_motion.as_ref().unwrap();
    let a = fast
        .actors
        .iter()
        .find(|a| subject.matches(a))
        .unwrap_or_else(|| panic!("seed {seed}: {:?}", fast.actors));
    assert_eq!(
        a.walking_form.is_some(),
        subject == Subject::Walk || greeting_walk || restart
    );
    let h = scene.humans.iter().find(|h| h.id == a.actor_id).unwrap();
    let body = crate::scene::procedural_indoor::humans::body::build_for_scene(&scene, h);
    let clip = a.clip(fast.frames, h, &body);
    if floor {
        let skin = body.activity_skin.as_ref().unwrap();
        let surface = HumanSurface::Skin;
        let hands: Vec<_> = body.parts[&surface]
            .positions
            .iter()
            .zip(&skin.parts[&surface])
            .filter_map(|(v, &i)| {
                let b = skin.palette[i as usize];
                matches!(b.bones[0], 7 | 11).then_some((Vec3::from_array(*v), i as usize))
            })
            .collect();
        assert!(hands.len() > 100);
        let mut lowest = f32::INFINITY;
        let mut highest = f32::NEG_INFINITY;
        for frame in &clip.0 {
            let matrices: Vec<_> = skin.palette.iter().map(|b| b.matrix(frame)).collect();
            let floor = hands
                .iter()
                .map(|&(point, i)| matrices[i].transform_point3(point).y)
                .fold(f32::INFINITY, f32::min);
            lowest = lowest.min(floor);
            highest = highest.max(floor);
        }
        eprintln!(
            "FLOOR_SKIN hand_vertices={} source_frames={} lowest_m={lowest:.5} highest_m={highest:.5}",
            hands.len(),
            clip.0.len()
        );
        assert!(lowest >= -0.001 && lowest < body.local_joints[14].y && highest - lowest > 0.24);
    }
    let effort = a.floor_motion.as_ref().map(|f| {
        f.efforts
            .iter()
            .find(|e| e.start_s >= 0. && (e.start_s + e.duration_s) * 20. < fast.frames as f32)
            .expect("one complete lowering and recovery")
    });
    let rear_view = floor && std::env::var_os("ZEROVERSE_FAST_REAR_VIEW").is_some();
    let stop = restart.then(|| pause(a).unwrap());
    if solo {
        let s = walking_hand(a).unwrap();
        let mid =
            clip.normalized((s.start_s + 0.52 * s.duration_s) * 20. / (fast.frames - 1) as f32);
        let k = 7 + usize::from(s.right_lead) * 4;
        let hand = mid.joints[k].midpoint(mid.joints[k + 1]) - mid.joints[4];
        let error = (mid.head * Vec3::NEG_Z).angle_between(hand).to_degrees();
        eprintln!(
            "WALK_HAND seed={seed} actor={} aim_deg={error:.3}",
            a.actor_id
        );
        assert!(error < 20.);
    }
    let encounter = encounter.then(|| passing(a).unwrap());
    let walk_stroke = if solo {
        walking_hand(a)
    } else if greeting_walk {
        Some(
            encounter
                .map(|(_, s)| s)
                .unwrap_or_else(|| greeting(a).unwrap()),
        )
    } else {
        None
    };
    let gesture = gestures.then(|| {
        a.gestures
            .as_ref()
            .unwrap()
            .strokes
            .iter()
            .find(|s| s.start_s >= 0. && (s.start_s + s.duration_s) * 20. < fast.frames as f32)
            .expect("one complete stroke")
    });
    let encounter = encounter.map(|(cue, s)| (cue.listener, s)).or_else(|| {
        dialogue.then(|| {
            (
                a.gestures.as_ref().unwrap().listener.unwrap(),
                gesture.unwrap(),
            )
        })
    });
    let mut faces = Vec::new();
    let mut framing = Vec::new();
    if let Some((cue, s)) = encounter {
        let at =
            |f| clip.normalized((s.start_s + f * s.duration_s) * 20. / (fast.frames - 1) as f32);
        let mid = at(0.48);
        let target = cue.head_local_m;
        let error = (mid.head * Vec3::NEG_Z)
            .angle_between(target - mid.joints[4])
            .to_degrees();
        eprintln!(
            "PASS_OPTICAL seed={seed} actor={} peer={} kind={:?} actual_head_error_deg={error:.2}",
            a.actor_id, cue.actor_id, s.kind
        );
        assert!(error < 16.);
        faces.push(h.transform().transform_point(target));
        let peer = scene.humans.iter().find(|p| p.id == cue.actor_id).unwrap();
        if moving {
            let body = crate::scene::procedural_indoor::humans::body::build_for_scene(&scene, peer);
            let other = fast.actors.iter().find(|t| t.actor_id == peer.id).unwrap();
            assert_eq!(other.action, Action::Walk);
            let clip = other.clip(fast.frames, peer, &body);
            for u in [0., 0.48, 1.] {
                let frame = clip
                    .normalized((s.start_s + u * s.duration_s) * 20. / (fast.frames - 1) as f32);
                framing.extend(
                    frame
                        .joints
                        .iter()
                        .map(|&p| peer.transform().transform_point(p)),
                );
            }
        } else {
            framing.extend(
                peer.joints
                    .iter()
                    .map(|&p| peer.transform().transform_point(p)),
            );
        }
        for f in [0., 0.48, 1.] {
            let key = at(f);
            framing.extend(key.joints.iter().map(|&p| h.transform().transform_point(p)));
            faces.push(h.transform().transform_point(key.joints[4]));
            faces.push(h.transform().transform_point(key.joints[0]));
        }
        if moving {
            let cue = passing(a).unwrap().0;
            for fraction in [0., 0.48, 1.] {
                faces.push(
                    h.transform()
                        .transform_point(cue.target(s, fraction * s.duration_s)),
                );
            }
        }
    }
    let camtarget = h
        .transform()
        .transform_point(if let Some((arrival, _)) = stop {
            clip.0[arrival].joints[0]
        } else if rear_view {
            let (lo, hi) = clip
                .0
                .iter()
                .map(|f| f.joints[2].lerp(f.joints[4], 0.40))
                .fold(
                    (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                    |(a, b), p| (a.min(p), b.max(p)),
                );
            lo.midpoint(hi)
        } else if greeting_walk {
            let s = walk_stroke.unwrap();
            let mid = (s.start_s + 0.5 * s.duration_s) * 20. / (fast.frames - 1) as f32;
            clip.normalized(mid).joints[0] + Vec3::Y * 0.12
        } else if gestures || looking {
            clip.0[0].joints[2].lerp(clip.0[0].joints[4], 0.22)
        } else if rhythm {
            Vec3::Y * (0.60 * h.stature)
        } else if ball || floor {
            Vec3::Y * (0.48 * h.stature)
        } else {
            clip.normalized(0.105).joints[0]
        });
    let camtarget = if framing.is_empty() {
        camtarget
    } else {
        let (lo, hi) = framing.iter().fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(a, b), &p| (a.min(p), b.max(p)),
        );
        lo.midpoint(hi)
    };
    let axis = Quat::from_rotation_y(if let Some((arrival, _)) = stop {
        gait::at(&a.route, arrival as f32, |k| k.frame as f32).1
    } else if greeting_walk {
        let s = walk_stroke.unwrap();
        gait::at(&a.route, (s.start_s + 0.5 * s.duration_s) * 20., |k| {
            k.frame as f32
        })
        .1
    } else {
        a.route.first().map_or(h.yaw, |k| k.yaw)
    });
    let obstacles = scene.camera_obstacles();
    let side_view = floor && std::env::var_os("ZEROVERSE_FAST_PROFILE_VIEW").is_some();
    let clear = |p| {
        scene.camera_clear(p)
            && !obstacles
                .iter()
                .filter(|(lo, hi)| !(lo.cmple(camtarget).all() && hi.cmpge(camtarget).all()))
                .any(|&(lo, hi)| {
                    crate::scene::procedural_indoor::layout::segment_hits_box(p, camtarget, lo, hi)
                })
    };
    let eye = if let Some((cue, _)) = encounter {
        let across = (faces[0] - faces[3]).with_y(0.).normalize_or(Vec3::X);
        let normal = across.cross(Vec3::Y);
        let mut blockers = obstacles.clone();
        blockers.extend(scene.objects.iter().flat_map(|o| o.obstacle_bounds()));
        blockers.extend(
            scene
                .humans
                .iter()
                .filter(|v| v.id != h.id && v.id != cue.actor_id)
                .map(|v| v.bounds()),
        );
        [0.20_f32, -0.20, 0.62, -0.62, 1.03, -1.03]
            .into_iter()
            .find_map(|angle| {
                let heading = Quat::from_rotation_y(angle) * normal;
                [1., -1.].into_iter().find_map(|side| {
                    [4., 3.3, 2.8, 2.25, 1.75].into_iter().find_map(|r| {
                        [0.32, 0.65, 1.]
                            .into_iter()
                            .map(|up| camtarget + side * r * heading + Vec3::Y * up)
                            .find(|&p| {
                                clear(p)
                                    && faces.iter().all(|&f| {
                                        !blockers.iter().any(|&(lo, hi)| {
                                        crate::scene::procedural_indoor::layout::segment_hits_box(
                                            p, f, lo, hi,
                                        )
                                    })
                                    })
                            })
                    })
                })
            })
    } else if let Some((arrival, departure)) = stop {
        // Keep the feet and shoulders visible throughout the restart, including
        // when a second walker crosses the inspection camera's sightline.
        let mut blockers = obstacles.clone();
        blockers.extend(scene.objects.iter().flat_map(|o| o.obstacle_bounds()));
        for other in scene.humans.iter().filter(|o| o.id != h.id) {
            let motion = fast
                .actors
                .iter()
                .find(|t| t.actor_id == other.id && !t.swept_bounds.is_empty());
            if let Some(t) = motion {
                blockers.extend_from_slice(&t.swept_bounds);
            } else {
                blockers.push(other.bounds());
            }
        }
        let mut points = Vec::new();
        for key in [arrival - 15, arrival, departure, departure + 15] {
            for joint in [0, 4, 5, 9, 15, 19] {
                points.push(h.transform().transform_point(clip.0[key].joints[joint]));
            }
        }
        let mut best = None;
        for angle in [
            0.70_f32, -0.70, 1.05, -1.05, 0.38, -0.38, 1.40, -1.40, 0., 1.8, -1.8, PI,
        ] {
            let (s, c) = angle.sin_cos();
            for distance in [3., 2.5, 3.5, 2.1, 1.8] {
                let eye = camtarget + axis * Vec3::new(s * distance, 0.22, -c * distance);
                if !clear(eye) {
                    continue;
                }
                let visible = points
                    .iter()
                    .filter(|&&p| {
                        !blockers.iter().any(|&(lo, hi)| {
                            crate::scene::procedural_indoor::layout::segment_hits_box(
                                eye, p, lo, hi,
                            )
                        })
                    })
                    .count();
                if best.is_none_or(|(n, _)| visible > n) {
                    best = Some((visible, eye));
                }
            }
        }
        best.map(|(_, eye)| eye)
    } else if rear_view {
        // A rear wall or a desk can obstruct a hip-height shot. Find a clear
        // view of the upper back within the room, allowing a higher eye.
        let mut candidates = (0..13).flat_map(|step| {
            [-1., 1.].into_iter().flat_map(move |side| {
                let (s, c) = (PI * (0.5 + side * (step as f32 / 30.))).sin_cos();
                [1.75, 1.4, 2.2, 1.1, 0.9, 0.7, 0.56]
                    .into_iter()
                    .flat_map(move |r| {
                        [0.16, 0.4, 0.67, 0.9]
                            .map(|rise| camtarget + axis * Vec3::new(r * c, rise, r * s))
                    })
            })
        });
        candidates.find(|&p| clear(p))
    } else if greeting_walk {
        let side = if walk_stroke.unwrap().right_lead {
            1.
        } else {
            -1.
        };
        // Leave room for the approach and sight the raised hand beside
        // the face even when it swings forward from the shoulder.
        [-0.36, 0., -0.78, 0.36, 0.78, -1.18, 1.18, -1.55, 1.55, PI]
            .into_iter()
            .find_map(|angle| {
                let (sin, cos) = (side * angle).sin_cos();
                [4.2, 3.7, 3.2, 2.7, 2.2, 1.8]
                    .into_iter()
                    .map(|d| camtarget + axis * Vec3::new(d * sin, 0.24, -d * cos))
                    .find(|&p| clear(p))
            })
    } else if side_view {
        [0.0_f32, -0.13, 0.13, -0.28, 0.28, -0.48, 0.48]
            .into_iter()
            .find_map(|tilt| {
                [PI, 0.].into_iter().find_map(|base| {
                    [2.5, 2., 3.2, 1.65, 1.45].into_iter().find_map(|r| {
                        let (s, c) = (base + tilt).sin_cos();
                        let p = camtarget + axis * Vec3::new(r * c, 0.18, r * s);
                        clear(p).then_some(p)
                    })
                })
            })
    } else {
        [2.5, 2., 1.6, 3.2].into_iter().find_map(|distance| {
            (0..40).find_map(|i| {
                let angle = (if let Some(e) = effort {
                    if e.right_hand {
                        -0.72
                    } else {
                        -2.42
                    }
                } else if gestures || looking || rhythm {
                    -1.13
                } else if ball {
                    -0.76
                } else {
                    0.9
                }) + TAU * i as f32 / 40.;
                let p = camtarget
                    + axis * Vec3::new(distance * angle.cos(), 0.28, distance * angle.sin());
                clear(p).then_some(p)
            })
        })
    }
    .expect("clear inspection view");
    if floor {
        eprintln!(
            "FLOOR_CAMERA direction={:?}",
            axis.inverse() * (eye - camtarget).normalize()
        );
    }
    let fov = if encounter.is_some() {
        let view = Transform::from_translation(eye)
            .looking_at(camtarget, Vec3::Y)
            .rotation
            .inverse();
        let tangent = framing
            .iter()
            .map(|&p| {
                let v = view * (p - eye);
                (v.x.abs().max(v.y.abs()) + 0.16) / (-v.z).max(0.1)
            })
            .fold(0_f32, f32::max);
        (2. * tangent.atan().to_degrees()).clamp(27., 116.)
    } else if restart {
        2. * (1.22 / eye.distance(camtarget)).atan().to_degrees()
    } else if rear_view {
        (2. * (0.62 / eye.distance(camtarget)).atan().to_degrees()).clamp(40., 85.)
    } else if rhythm {
        (2. * (0.76 * h.stature / eye.distance(camtarget))
            .atan()
            .to_degrees())
        .clamp(38., 110.)
    } else if looking {
        (2. * (0.49 / eye.distance(camtarget)).atan().to_degrees()).clamp(17., 65.)
    } else if side_view {
        62.
    } else {
        54.
    };
    aim(&mut app, &[(eye, camtarget)], fov);
    let cycle = 20. / (a.frequency_hz * (fast.frames - 1) as f32);
    let mut times = if looking || rhythm {
        // A take can start mid-turn. Select a distinct interior pose relative
        // to the actual first exposure, then seek to the end and back.
        let joints: &[usize] = if rhythm { &[8, 12] } else { &[5] };
        let motion = |key: usize| {
            joints
                .iter()
                .map(|&j| clip.0[key].joints[j].distance_squared(clip.0[0].joints[j]))
                .sum::<f32>()
        };
        let key = (1..fast.frames - 1)
            .max_by(|&a, &b| motion(a).total_cmp(&motion(b)))
            .unwrap();
        assert!(motion(key) > 0.004_f32.powi(2));
        let turn = key as f32 / (fast.frames - 1) as f32;
        vec![0., turn, 1., 0.]
    } else if let Some((arrival, departure)) = stop {
        let at = |i| i as f32 / (fast.frames - 1) as f32;
        vec![
            at(arrival - 15),
            at(arrival),
            at(departure + 15),
            at(arrival - 15),
        ]
    } else if let Some(e) = effort {
        let at = |fraction| (e.start_s + e.duration_s * fraction) * 20. / (fast.frames - 1) as f32;
        vec![
            at(0.),
            at(e.descent_fraction + 0.5 * e.hold_fraction),
            at(0.84),
            at(0.),
        ]
    } else if gestures || greeting_walk {
        let s = walk_stroke.or(gesture).unwrap();
        let at = |fraction| (s.start_s + s.duration_s * fraction) * 20. / (fast.frames - 1) as f32;
        vec![at(0.), at(0.52), at(0.81), at(0.)]
    } else if ball {
        vec![0., 0.245 * cycle, 0.54 * cycle, 0.]
    } else {
        vec![0., 0.125, 0.26, 0.]
    };
    if gallery {
        if let Some((arrival, departure)) = stop {
            let seconds = (departure - arrival + 30) as f32 / crate::human_motion::POSE_HZ;
            eprintln!(
                "WALK_RESTART duration_s={seconds:.4} arrival={arrival} departure={departure}"
            );
            let last = (gallery_frames.len() - 1) as f32;
            let (from, to) = (times[0], times[2]);
            times.extend(gallery_frames.map(|i| from + (to - from) * i as f32 / last));
        } else if let Some(e) = effort {
            eprintln!(
                "FLOOR_VIEW duration_s={:.4} frames={} knee_share={:.3} right_hand={}",
                e.duration_s,
                gallery_frames.len(),
                e.knee_share,
                e.right_hand
            );
            times.extend(gallery_frames.map(|i| {
                (e.start_s + e.duration_s * i as f32 / 31.) * 20. / (fast.frames - 1) as f32
            }));
        } else if gestures || greeting_walk {
            let start = times[0];
            let duration = (times[1] - start) / 0.52;
            eprintln!(
                "GESTURE_VIEW duration_s={:.4} frames={}",
                duration * (fast.frames - 1) as f32 / 20.,
                gallery_frames.len()
            );
            let intervals = (gallery_frames.len() - 1) as f32;
            times.extend(gallery_frames.map(|i| start + duration * i as f32 / intervals));
        } else {
            times.extend(gallery_frames.map(|i| i as f32 / (fast.frames - 1) as f32));
        }
    }
    let sample = capture_from(&mut app, times[0], times[1..].to_vec(), modes);
    save_color_gallery(&sample, 1, &[0, 1, 2], "ZEROVERSE_FAST_PNG");
    let id = sample
        .human_instance_ids
        .iter()
        .position(|&i| i == a.actor_id as i64)
        .unwrap();
    let tf = Transform::from_rotation(Quat::from_rotation_y(scene.world_yaw))
        .mul_transform(h.transform());
    assert_eq!(sample.human_pose_steps.len(), times.len());
    if let Some((cue, _)) = encounter {
        let peer = sample
            .human_instance_ids
            .iter()
            .position(|&i| i == cue.actor_id as i64)
            .unwrap();
        let mid = &sample.human_pose_steps[1];
        if moving {
            for actor in [id, peer] {
                let root =
                    |i: usize| Vec3::from(sample.human_pose_steps[i][actor].bone_positions[0]);
                assert_eq!(root(0), root(3));
                assert!(root(0).distance(root(2)) > 0.20);
            }
            let (cue, s) = passing(a).unwrap();
            for (i, &at) in times.iter().enumerate() {
                let elapsed = at * (fast.frames - 1) as f32 / 20. - s.start_s;
                let predicted = tf.transform_point(cue.target(s, elapsed));
                let reported = Vec3::from(sample.human_pose_steps[i][peer].bone_positions[4]);
                assert!(predicted.distance(reported) < 0.10);
            }
        }
        let actual =
            Vec3::from(mid[peer].bone_positions[4]) - Vec3::from(mid[id].bone_positions[4]);
        let gaze = Quat::from_array(mid[id].bone_rotations[4]) * Vec3::NEG_Z;
        let angle = gaze.angle_between(actual).to_degrees();
        assert!(
            angle < 16.,
            "exported gaze is {angle} degrees from recipient"
        );
        eprintln!(
            "PASS_EXPORT mid_gaze_error_deg={angle:.2} distance_m={:.2}",
            actual.length()
        );
    }
    for (&t, poses) in times.iter().zip(&sample.human_pose_steps) {
        let frame = clip.normalized(t);
        for (&point, &j) in poses[id].bone_positions.iter().zip(&frame.joints) {
            assert!(Vec3::from(point).distance(tf.transform_point(j)) < 0.001);
        }
        assert!(
            Quat::from_array(poses[id].bone_rotations[4])
                .dot(tf.rotation * frame.head)
                .abs()
                > 0.99999
        );
    }
    let v = &sample.views;
    assert_eq!(v.len(), times.len());
    assert!(v[0].color == v[3].color && v[0].depth == v[3].depth && v[0].semantic == v[3].semantic);
    let person = SemanticLabel::Person.color().to_linear().to_f32_array();
    let pixels = |v: &[u8]| {
        bytemuck::cast_slice::<_, [f32; 4]>(v)
            .iter()
            .map(|p| *p == person)
            .collect::<Vec<_>>()
    };
    let (first, mid) = (pixels(&v[0].semantic), pixels(&v[1].semantic));
    let changed = first.iter().zip(&mid).filter(|(a, b)| a != b).count();
    let rgb = bytemuck::cast_slice::<_, [f32; 4]>(&v[0].color)
        .iter()
        .zip(bytemuck::cast_slice::<_, [f32; 4]>(&v[1].color))
        .enumerate()
        .filter(|(i, (a, b))| {
            (first[*i] || mid[*i])
                && a[..3]
                    .iter()
                    .zip(b[..3].iter())
                    .any(|(a, b)| (a - b).abs() > 0.004)
        })
        .count();
    assert!(changed > 40 && rgb > 60, "{changed} silhouette, {rgb} RGB");
    let moving_pixels = |v: &crate::sample::View, color: [f32; 4]| {
        bytemuck::cast_slice::<u8, [f32; 4]>(&v.semantic)
            .iter()
            .zip(bytemuck::cast_slice::<u8, [f32; 4]>(&v.optical_flow))
            .filter(|(l, f)| **l == color && f[2] == 1. && f[0].hypot(f[1]) > 1.)
            .count()
    };
    let flow = moving_pixels(&v[0], person).max(moving_pixels(&v[1], person));
    assert!(flow > 35, "only {flow} moving person flow pixels");
    let wall = SemanticLabel::Wall.color().to_linear().to_f32_array();
    assert!(moving_pixels(&v[0], wall) < 5);
    if let Some(grasp) = a.pickup {
        let color = SemanticLabel::from_label(scene.objects[grasp.object_id].kind.class_name())
            .unwrap()
            .color()
            .to_linear()
            .to_f32_array();
        let mask = |v: &[u8]| {
            bytemuck::cast_slice::<u8, [f32; 4]>(v)
                .iter()
                .map(|p| *p == color)
                .collect::<Vec<_>>()
        };
        let (rest, held) = (mask(&v[0].semantic), mask(&v[2].semantic));
        let changed = rest.iter().zip(&held).filter(|(a, b)| a != b).count();
        assert!(changed > 35, "only {changed} moving ball pixels");
        assert!(
            moving_pixels(&v[1], color) > 15,
            "missing optical flow on the lifted ball"
        );
    }
    if gallery {
        let columns: Vec<_> = (4..sample.views.len()).collect();
        save_color_gallery(&sample, 1, &columns, gallery_file);
    }
    eprintln!(
        "OPTICAL room {seed} actor {} {:?}, {changed} changed silhouette pixels, {rgb} changed RGB pixels, {flow} person flow pixels; lossless RGB/depth/semantics and joints rewind",
        h.id, a.action
    );
}
