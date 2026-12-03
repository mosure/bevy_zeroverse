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
#[ignore = "native optical replay of standing hand gestures"]
fn standing_gestures_rewind_rgb_depth_flow_and_projected_pose() {
    optical(Subject::Gesture);
}

#[test]
#[ignore = "native optical replay of a furnished floor reach"]
fn floor_reach_rewinds_rgb_depth_flow_and_projected_pose() {
    optical(Subject::FloorReach);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Subject {
    Walk,
    Pickup,
    Gesture,
    FloorReach,
}
impl Subject {
    fn matches(self, take: &Take) -> bool {
        match self {
            Self::Walk => take.action == Action::Walk,
            Self::Pickup => take.action == Action::PickUp,
            Self::Gesture => take.gestures.is_some(),
            Self::FloorReach => take.action == Action::FloorReach && take.floor_motion.is_some(),
        }
    }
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
    let gestures = subject == Subject::Gesture;
    let floor = subject == Subject::FloorReach;
    let ball = subject == Subject::Pickup;
    let gallery_file = if floor {
        "ZEROVERSE_FAST_FLOOR_PNG"
    } else if gestures {
        "ZEROVERSE_FAST_GESTURE_PNG"
    } else {
        "ZEROVERSE_FAST_STRIDE_PNG"
    };
    let gallery = !ball && std::env::var_os(gallery_file).is_some();
    let policy = if floor {
        serde_json::json!({"engine":"procedural","fraction":1,"max_actors":8,"locomotion_fraction":0,"frames":320,
            "prompt_sampling":{"gesture":0,"exercise":0,"dance":0,"idle":0,"floor":1}})
    } else if gestures {
        serde_json::json!({"engine":"procedural","fraction":1,"max_actors":8,"locomotion_fraction":0,
            "prompt_sampling":{"gesture":1,"exercise":0,"dance":0,"idle":0,"floor":0}})
    } else {
        serde_json::json!({"engine":"procedural","fraction":1,"max_actors":8,"locomotion_fraction":if ball{0}else{1},"prompt_sampling":{"floor":if ball{12.}else{0.35}}})
    };
    let gallery_frames = if floor {
        0..32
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
    let layout = if gestures || floor {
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
            Subject::FloorReach => 93007,
            Subject::Gesture => 93003,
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
    assert_eq!(a.walking_form.is_some(), subject == Subject::Walk);
    let h = scene.humans.iter().find(|h| h.id == a.actor_id).unwrap();
    let body = if floor {
        crate::scene::procedural_indoor::humans::body::build_for_scene(&scene, h)
    } else {
        build_human(h)
    };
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
            let matrices: Vec<_> = skin
                .palette
                .iter()
                .map(|b| b.matrix(&frame.bones))
                .collect();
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
    let camtarget = h.transform().transform_point(if rear_view {
        let (lo, hi) = clip
            .0
            .iter()
            .map(|f| f.joints[2].lerp(f.joints[4], 0.40))
            .fold(
                (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                |(a, b), p| (a.min(p), b.max(p)),
            );
        lo.midpoint(hi)
    } else if gestures {
        clip.0[0].joints[2].lerp(clip.0[0].joints[4], 0.22)
    } else if ball || floor {
        Vec3::Y * (0.48 * h.stature)
    } else {
        clip.normalized(0.105).joints[0]
    });
    let axis = Quat::from_rotation_y(a.route.first().map_or(h.yaw, |k| k.yaw));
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
    let eye = if rear_view {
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
                } else if gestures {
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
    let fov = if rear_view {
        (2. * (0.62 / eye.distance(camtarget)).atan().to_degrees()).clamp(40., 85.)
    } else if side_view {
        62.
    } else {
        54.
    };
    aim(&mut app, &[(eye, camtarget)], fov);
    let cycle = 20. / (a.frequency_hz * (fast.frames - 1) as f32);
    let mut times = if let Some(e) = effort {
        let at = |fraction| (e.start_s + e.duration_s * fraction) * 20. / (fast.frames - 1) as f32;
        vec![
            at(0.),
            at(e.descent_fraction + 0.5 * e.hold_fraction),
            at(0.84),
            at(0.),
        ]
    } else if gestures {
        let s = a
            .gestures
            .as_ref()
            .unwrap()
            .strokes
            .iter()
            .find(|s| s.start_s >= 0. && (s.start_s + s.duration_s) * 20. < fast.frames as f32)
            .expect("one complete stroke");
        let at = |fraction| (s.start_s + s.duration_s * fraction) * 20. / (fast.frames - 1) as f32;
        vec![at(0.), at(0.52), at(0.81), at(0.)]
    } else if ball {
        vec![0., 0.245 * cycle, 0.54 * cycle, 0.]
    } else {
        vec![0., 0.125, 0.26, 0.]
    };
    if gallery {
        if let Some(e) = effort {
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
        } else if gestures {
            let start = times[0];
            let duration = (times[1] - start) / 0.52;
            eprintln!(
                "GESTURE_VIEW duration_s={:.4} frames={}",
                duration * (fast.frames - 1) as f32 / 20.,
                gallery_frames.len()
            );
            times.extend(gallery_frames.map(|i| start + duration * i as f32 / 19.));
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
