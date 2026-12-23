use super::*;

mod support;

pub(super) const MEETING_CAMERA: &str = r#"{"duration_seconds":16,"primary_room":false,"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#;

#[test]
#[ignore = "native optical replay of two seated strokes, rest and rewind"]
fn seated_exchange_skin_and_pose_seek_together() {
    seated_take(false);
}

#[test]
#[ignore = "native optical replay with one hand resting on the tabletop"]
fn a_supported_palm_stays_on_the_table_while_the_other_arm_moves() {
    seated_take(true);
}

fn seated_config(seed: u64, supported: bool, n: usize) -> crate::app::BevyZeroverseConfig {
    use crate::{
        app::BevyZeroverseConfig,
        render::{depth::DepthFormat, RenderMode},
        scene::ZeroverseSceneType,
    };
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_seed: Some(seed),
        indoor_layout: if supported {
            IndoorLayout::Mixed
        } else {
            IndoorLayout::Conference
        },
        indoor_density: if supported { 0.7 } else { 0.65 },
        indoor_human_density: if supported { 0.7 } else { 0.85 },
        human_motion: Some(transitions::SEATED_POLICY.into()),
        indoor_camera: Some(MEETING_CAMERA.into()),
        num_cameras: 1,
        depth_format: DepthFormat::Linear,
        z_depth: true,
        width: 288.,
        height: 288.,
        playback_steps: n as u32 + 1,
        render_modes: modes,
        initialize_scene: false,
        headless: true,
        editor: false,
        keybinds: false,
        gizmos: false,
        image_copiers: true,
        ..default()
    }
}

fn seated_take(supported: bool) {
    use crate::render::semantic::SemanticLabel;
    use crate::scene::procedural_indoor::{
        humans::body::build_for_scene,
        motion::capture_tests::{aim, capture_from, load, save_color_gallery, SAMPLER},
    };
    let _guard = SAMPLER.lock().unwrap();
    let seed = if supported {
        // Mixed seating with a planted palm and a free speaking arm.
        std::env::var("ZEROVERSE_REACH_SEED")
            .ok()
            .map(|s| s.parse().unwrap())
            .unwrap_or(support::SEED)
    } else {
        std::env::var("ZEROVERSE_FAST_SEED")
            .ok()
            .map(|s| s.parse().unwrap())
            .unwrap_or(93006)
    };
    let strip = if supported {
        "ZEROVERSE_REACH_STRIP"
    } else {
        "ZEROVERSE_SEATED_STRIP"
    };
    let gallery = std::env::var_os(strip).is_some();
    let n = if gallery { 96 } else { 8 };
    let config = seated_config(seed, supported, n);
    let modes = config.render_modes.clone();
    let (mut app, scene) = load(config);
    let (a, h) = if supported {
        support::participant(&scene)
    } else {
        transitions::seated_speaker(&scene).expect("seed retains a full seated gesture")
    };
    let body = build_for_scene(&scene, h);
    let clip = Clip::new(a, h, &body);
    let palm = supported.then(|| support::check_arms(h, &body, &clip));
    let p = a.seated_phrases.as_ref().unwrap();
    let tf = h.transform();
    let target = tf.transform_point(body.local_joints[2].lerp(body.local_joints[4], 0.24));
    let contact = palm.map(|j| tf.transform_point(body.local_joints[j]));
    let target = contact.map_or(target, |hand| target.lerp(hand, 0.18));
    let eye =
        eye_for_sitter(&scene, h, target, contact).expect("clear view of the seated participant");
    aim(
        &mut app,
        &[(eye, target)],
        2. * (0.64 / eye.distance(target)).atan().to_degrees(),
    );
    let start = a.start_cycle.ceil();
    assert!(a.drive_cycles(1.) >= start + 1.);
    let time_for = |phase: f32| {
        let (mut lo, mut hi) = (0., 1.);
        for _ in 0..24 {
            let mid = (lo + hi) * 0.5;
            if a.drive_cycles(mid) < phase {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };
    let (first, last) = (time_for(start), time_for(start + 1.));
    let mut times: Vec<_> = (0..n)
        .map(|i| first + (last - first) * i as f32 / (n - 1) as f32)
        .collect();
    times.push(first);
    let sample = capture_from(&mut app, first, times[1..].to_vec(), modes);
    assert_eq!(sample.views.len(), n + 1);
    let view = &sample.views[0];
    let end = &sample.views[n];
    assert!(view.color == end.color && view.depth == end.depth && view.semantic == end.semantic);
    assert_eq!(sample.human_pose_steps[0], sample.human_pose_steps[n]);
    let id = sample
        .human_instance_ids
        .iter()
        .position(|&id| id == h.id as i64)
        .unwrap();
    let transform =
        Transform::from_rotation(Quat::from_rotation_y(scene.world_yaw)).mul_transform(tf);
    let person = SemanticLabel::Person.color().to_linear().to_f32_array();

    let base = rgba(&view.semantic);
    let initial = rgba(&view.depth);
    let mut changes = [0_usize; 2];
    let mut visible = usize::MAX;
    for (i, &t) in times.iter().enumerate() {
        let frame = clip.at(a.phase(t));
        let captured = &sample.human_pose_steps[i][id];
        if let Some(support) = &h.worktop_contact {
            for (side, planted) in support.palms.into_iter().enumerate() {
                if planted {
                    for j in [7 + 4 * side, 8 + 4 * side] {
                        assert!(frame.joints[j].distance(body.local_joints[j]) < 1e-5);
                    }
                }
            }
        }
        for (p, &j) in captured.bone_positions.iter().zip(&frame.joints) {
            assert!(Vec3::from(*p).distance(transform.transform_point(j)) < 0.001);
        }
        let v = &sample.views[i];
        assert_eq!(
            (&view.calibration, &view.world_from_view),
            (&v.calibration, &v.world_from_view)
        );
        if let Some(j) = palm {
            let center = Vec3::from(captured.bone_positions[j]);
            visible = visible.min(support::visible_pixels(v, center, person));
        }
        let (depth, mask) = (rgba(&v.depth), rgba(&v.semantic));
        let mut changed = [0; 2];
        for j in 0..base.len() {
            changed[0] += usize::from(
                (base[j] == person || mask[j] == person)
                    && (depth[j][0] - initial[j][0]).abs() > 0.003,
            );
            changed[1] += usize::from((base[j] == person) != (mask[j] == person));
        }
        for k in 0..2 {
            changes[k] = changes[k].max(changed[k]);
        }
    }
    if supported {
        eprintln!("Minimum visible palm pixels at seed {seed}: {visible}");
        assert!(visible >= 12, "supported hand obscured at seed {seed}");
    }
    assert!(
        changes[0] > 180 && changes[1] > 100,
        "visible depth and silhouette changes {changes:?}"
    );
    save_color_gallery(&sample, 1, &(0..n).collect::<Vec<_>>(), strip);
    save_color_gallery(
        &sample,
        1,
        &[0, n / 4, n / 2, 3 * n / 4],
        if supported {
            "ZEROVERSE_REACH_PNG"
        } else {
            "ZEROVERSE_SEATED_PNG"
        },
    );
    eprintln!("SEATED_OPTICAL seed={seed} actor={} strokes={:?},{:?} max_depth_mask={changes:?} frames={n} duration_s={:.4}",h.id,p.strokes[0].kind,p.strokes[1].kind,(last-first)*16.);
}

#[test]
#[ignore = "optical replay of two participants at the same conference table"]
fn meeting_participants_move_and_rewind_at_the_same_exposures() {
    use crate::scene::procedural_indoor::{
        humans::body::build_for_scene,
        motion::capture_tests::{aim, capture_from, load, save_color_gallery, SAMPLER},
    };
    use crate::{
        app::BevyZeroverseConfig,
        render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
        scene::ZeroverseSceneType,
    };
    let _guard = SAMPLER.lock().unwrap();
    let seed = std::env::var("ZEROVERSE_MEETING_SEED")
        .ok()
        .map(|s| s.parse().unwrap())
        .unwrap_or(93001);
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let n = if std::env::var_os("ZEROVERSE_MEETING_STRIP").is_some() {
        33
    } else {
        7
    };
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_seed: Some(seed),
        indoor_layout: IndoorLayout::Conference,
        indoor_density: 0.65,
        indoor_human_density: 0.85,
        human_motion: Some(transitions::SEATED_POLICY.into()),
        indoor_camera: Some(MEETING_CAMERA.into()),
        depth_format: DepthFormat::Linear,
        z_depth: true,
        num_cameras: 2,
        width: 320.,
        height: 320.,
        playback_steps: n as u32 + 1,
        render_modes: modes.clone(),
        initialize_scene: false,
        headless: true,
        editor: false,
        keybinds: false,
        gizmos: false,
        image_copiers: true,
        ..default()
    });
    let mut seated = Vec::new();
    for a in &scene.supported_activities {
        let Some(h) = scene
            .humans
            .iter()
            .find(|h| h.id == a.actor_id && !h.neighbor)
        else {
            continue;
        };
        if a.table_attention.is_none() {
            continue;
        }
        let table = scene.objects[h.chair.unwrap()].interaction_target.unwrap();
        let body = build_for_scene(&scene, h);
        let target = h
            .transform()
            .transform_point(body.local_joints[2].lerp(body.local_joints[4], 0.12));
        if let Some(eye) = eye_for_sitter(&scene, h, target, None) {
            seated.push((table, a, h, (eye, target), Clip::new(a, h, &body)));
        }
    }
    let (i, j) = (0..seated.len())
        .flat_map(|i| (i + 1..seated.len()).map(move |j| (i, j)))
        .filter(|&(i, j)| seated[i].0 == seated[j].0)
        .max_by_key(|&(i, j)| {
            let pair = [&seated[i], &seated[j]];
            (
                seated[i].2.pose != seated[j].2.pose,
                pair.iter()
                    .any(|p| p.2.pose == HumanPoseKind::SeatedTalking),
                // Include an admitted moving hand when the room has one.
                // Each view must independently pass the depth and replay checks.
                pair.iter()
                    .filter(|p| {
                        let rest = &p.4 .0[0].joints;
                        p.4 .0.iter().any(|f| {
                            [7, 11]
                                .iter()
                                .any(|&k| f.joints[k].distance(rest[k]) > 0.08)
                        })
                    })
                    .count(),
            )
        })
        .expect("two moving participants at one table");
    let pair = [&seated[i], &seated[j]];
    aim(&mut app, &pair.map(|p| p.3), 46.);
    let mut times: Vec<_> = (0..n).map(|i| 0.38 * i as f32 / (n - 1) as f32).collect();
    times.push(0.);
    let sample = capture_from(&mut app, times[0], times[1..].to_vec(), modes);
    assert_eq!(sample.views.len(), 2 * times.len());
    save_color_gallery(
        &sample,
        2,
        &(0..n).collect::<Vec<_>>(),
        "ZEROVERSE_MEETING_STRIP",
    );
    assert_eq!(sample.human_pose_steps[0], sample.human_pose_steps[n]);
    let person = SemanticLabel::Person.color().to_linear().to_f32_array();
    let yaw = Transform::from_rotation(Quat::from_rotation_y(scene.world_yaw));
    for (cam, &(_, a, h, _, ref clip)) in pair.iter().copied().enumerate() {
        let id = sample
            .human_instance_ids
            .iter()
            .position(|&i| i == h.id as i64)
            .unwrap();
        let transform = yaw.mul_transform(h.transform());
        let first = &sample.views[cam];
        let last = &sample.views[2 * n + cam];
        assert!(
            first.color == last.color
                && first.depth == last.depth
                && first.semantic == last.semantic
        );
        let base_depth: &[[f32; 4]] = bytemuck::cast_slice(&first.depth);
        let base_mask: &[[f32; 4]] = bytemuck::cast_slice(&first.semantic);
        let calibration = first.calibration.as_ref().unwrap();
        let width = calibration.image_size[0] as usize;
        let room_from_view =
            yaw.to_matrix().inverse() * Mat4::from_cols_array_2d(&first.world_from_view);
        let (lo, hi) = a.swept_bounds.unwrap();
        let inside_actor = |p: usize, z: f32| {
            let uv = [(p % width) as f32 + 0.5, (p / width) as f32 + 0.5];
            calibration.unproject(uv, z).is_some_and(|point| {
                let point = room_from_view.transform_point3(Vec3::from_array(point));
                point.cmpge(lo).all() && point.cmple(hi).all()
            })
        };
        let mut changed = 0;
        for (step, &t) in times.iter().enumerate() {
            let v = &sample.views[2 * step + cam];
            assert_eq!(
                (&v.calibration, v.world_from_view),
                (&first.calibration, first.world_from_view)
            );
            let frame = clip.at(a.phase(t));
            let captured = &sample.human_pose_steps[step][id];
            for (j, &p) in captured.bone_positions.iter().zip(&frame.joints) {
                assert!(Vec3::from(*j).distance(transform.transform_point(p)) < 0.001);
            }
            let mask: &[[f32; 4]] = bytemuck::cast_slice(&v.semantic);
            let depth: &[[f32; 4]] = bytemuck::cast_slice(&v.depth);
            changed = changed.max(
                (0..depth.len())
                    .filter(|&p| {
                        (base_depth[p][0] - depth[p][0]).abs() > 0.003
                            && ((base_mask[p] == person && inside_actor(p, base_depth[p][0]))
                                || (mask[p] == person && inside_actor(p, depth[p][0])))
                    })
                    .count(),
            );
        }
        assert!(
            changed > 120,
            "room {seed} actor {} changed {changed} person-depth pixels",
            h.id
        );
        eprintln!("MEETING_OPTICAL room={seed} actor={} pose={:?} table={} changed_actor_depth_pixels={changed} torso_share={:.2}",h.id,h.pose,pair[cam].0,a.table_attention.unwrap().torso_share);
    }
}

fn eye_for_sitter(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    target: Vec3,
    contact: Option<Vec3>,
) -> Option<Vec3> {
    use crate::scene::procedural_indoor::layout::segment_hits_box;
    let tf = h.transform();
    let clearance = crate::scene::procedural_indoor::cameras::clearance::Clearance::default();
    let mut obstacles = scene.camera_obstacles();
    obstacles.extend(scene.objects.iter().flat_map(|o| o.obstacle_bounds()));
    obstacles.extend(
        scene
            .humans
            .iter()
            .filter(|other| other.id != h.id)
            .map(IndoorHuman::bounds),
    );
    // A representative can be sitting at a deep desk or against a partition.
    // Search from head height first, then allow a higher or wider opening.
    [0.20, 0.42, 0.68, 0.88]
        .into_iter()
        .find_map(|elevation: f32| {
            for distance in [1.82, 2.2, 1.45, 1.05, 0.85, 2.8, 3.6] {
                for i in 0_i32..33 {
                    let angle = (i + 1) / 2 * if i % 2 == 0 { -1 } else { 1 };
                    let (s, c) = (angle as f32 * PI / 16.).sin_cos();
                    let (up, flat) = elevation.sin_cos();
                    let eye =
                        target + tf.rotation * (distance * Vec3::new(flat * s, up, -flat * c));
                    // A monitor can hide the hand even with an unobstructed face.
                    let clear = |aim: Vec3| {
                        !obstacles.iter().any(|&(lo, hi)| {
                            !(lo.cmple(aim).all() && hi.cmpge(aim).all())
                                && segment_hits_box(eye, aim, lo, hi)
                        })
                    };
                    if clearance.point_clear(scene, eye)
                        && clear(target)
                        && contact.is_none_or(clear)
                    {
                        return Some(eye);
                    }
                }
            }
            None
        })
}

#[test]
#[ignore = "offscreen conference portrait with same-pose expression ablation and rewind"]
fn seated_expressions_change_first_surface_rgb_and_depth() {
    portrait(false);
}

#[test]
#[ignore = "offscreen eye motion, depth invariance and exact rewind"]
fn seated_gaze_changes_only_color() {
    portrait(true);
}

fn portrait(gaze: bool) {
    use crate::scene::procedural_indoor::{
        humans::{activity::runtime::Participant, body::build_for_scene, oral::Tissue},
        motion::capture_tests::{aim, capture_from, load, save_color_gallery, SAMPLER},
    };
    use crate::{
        app::BevyZeroverseConfig,
        render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
        scene::ZeroverseSceneType,
    };
    let _guard = SAMPLER.lock().unwrap();
    let seed = std::env::var("ZEROVERSE_PORTRAIT_SEED").map_or(93006, |v| v.parse().unwrap());
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_seed: Some(seed),
        indoor_layout: IndoorLayout::Conference,
        indoor_density: 0.65,
        indoor_human_density: 0.85,
        human_motion: Some(transitions::SEATED_POLICY.into()),
        indoor_camera: Some(MEETING_CAMERA.into()),
        depth_format: DepthFormat::Linear,
        z_depth: true,
        num_cameras: 1,
        width: 320.,
        height: 320.,
        playback_steps: 4,
        render_modes: modes.clone(),
        initialize_scene: false,
        headless: true,
        editor: false,
        keybinds: false,
        gizmos: false,
        image_copiers: true,
        ..default()
    });
    // Listeners can raise their hands or wave too. A mouth replay needs
    // a talking participant as well as a full seated gesture.
    let (activity, h) = transitions::seated_gestures(&scene)
        .find(|(a, _)| a.facial_motion.is_some_and(|face| face.speaking))
        .expect("furnished portrait retains a speaking participant");
    let face = activity.facial_motion.unwrap();
    assert!(face.speaking);
    let body = build_for_scene(&scene, h);
    let fit = body.facial_rig.as_ref().unwrap();
    let clip = Clip::new(activity, h, &body);
    // Use the admitted pair's timing, including a reply to a tablemate.
    let world = app.world_mut();
    let track = world
        .query::<(&IndoorHumanInstance, &Participant)>()
        .iter(world)
        .find(|(i, _)| i.id == h.id)
        .unwrap()
        .1
        .face_timeline
        .as_deref()
        .unwrap()
        .clone();
    let n = scene.fast_human_motion.as_ref().unwrap().frames - 1;
    let time = |key: usize| key as f32 / n as f32;
    let neutral = (0..n)
        .find(|&i| track.at(time(i)) == facial::Action::default())
        .unwrap();
    let peak = |score: fn(facial::Action) -> f32| -> usize {
        (0..n)
            .max_by(|&a, &b| {
                score(track.at(a as f32 / n as f32))
                    .total_cmp(&score(track.at(b as f32 / n as f32)))
            })
            .unwrap()
    };
    let blink = peak(|a| a.blink);
    let speech = peak(|a| a.jaw);
    assert!(
        track.at(blink as f32 / n as f32).blink > 0.65
            && track.at(speech as f32 / n as f32).jaw > 0.35
    );
    let key = if gaze { n / 2 } else { blink };
    let target =
        (fit.eyes[0] + fit.eyes[1]) * 0.5 - fit.head * Vec3::Y * if gaze { 0. } else { 0.034 };
    let body_key = clip.at(activity.phase(time(key)));
    let head = body_key.bones[4];
    let tf = h.transform();
    let target = tf.transform_point(head.transform_point3(target));
    let direction = (tf.rotation * body_key.head) * Vec3::NEG_Z;
    aim(
        &mut app,
        &[(target + direction * 0.60, target)],
        if gaze { 22. } else { 32. },
    );
    // Optional neutral fill for inspecting tissue pigment independently of the
    // sampled conference lighting. It stays fixed across every exposure/control.
    if std::env::var_os("ZEROVERSE_PORTRAIT_FILL").is_some() {
        let at = target + direction * 0.45 + direction.cross(Vec3::Y) * 0.18 + Vec3::Y * 0.12;
        app.world_mut().spawn((
            PointLight {
                intensity: 360.,
                radius: 0.065,
                range: 2.,
                shadow_maps_enabled: true,
                ..default()
            },
            Transform::from_translation(Quat::from_rotation_y(scene.world_yaw) * at),
        ));
    }
    let keys = if gaze {
        [n / 5, n / 2, n * 3 / 4, n / 5]
    } else {
        [neutral, blink, speech, neutral]
    };
    let times = keys.map(time);
    if std::env::var_os("ZEROVERSE_PORTRAIT_STRIP").is_some() {
        let centre = if std::env::var("ZEROVERSE_PORTRAIT_CENTER").as_deref() == Ok("speech") {
            speech
        } else {
            blink
        };
        let first = centre.saturating_sub(12).min(n.saturating_sub(32));
        let times: Vec<_> = (first..=first + 32).map(time).collect();
        app.world_mut()
            .resource_mut::<BevyZeroverseConfig>()
            .playback_steps = times.len() as u32;
        let sample = capture_from(
            &mut app,
            times[0],
            times[1..].to_vec(),
            vec![RenderMode::Color],
        );
        save_color_gallery(
            &sample,
            1,
            &(0..times.len()).collect::<Vec<_>>(),
            "ZEROVERSE_PORTRAIT_STRIP",
        );
        eprintln!(
            "FACE_PORTRAIT frames={} seconds={:.3}",
            times.len(),
            (times[32] - times[0]) * track.seconds()
        );
    }
    app.world_mut()
        .resource_mut::<BevyZeroverseConfig>()
        .playback_steps = times.len() as u32;
    let mut actual = capture_from(&mut app, times[0], times[1..].to_vec(), modes.clone());
    let world = app.world_mut();
    {
        let mut actor = world
            .query::<(&IndoorHumanInstance, &mut Participant)>()
            .iter_mut(world)
            .find(|(i, _)| i.id == h.id)
            .unwrap()
            .1;
        if gaze {
            actor.hold_eyes_at_rest();
        } else {
            actor.hold_face_at_rest();
        }
    }
    let held = capture_from(&mut app, times[0], times[1..].to_vec(), modes);
    assert_eq!(held.human_pose_steps, actual.human_pose_steps);
    let reference = &actual.views[0];
    let rewind = &actual.views[3];
    assert!(
        reference.color == rewind.color
            && reference.depth == rewind.depth
            && reference.semantic == rewind.semantic
    );
    let person = SemanticLabel::Person.color().to_linear().to_f32_array();
    fn pixels(bytes: &[u8]) -> &[[f32; 4]] {
        bytemuck::cast_slice(bytes)
    }
    let mut visible_shifts = 0;
    for i in 0..3 {
        let (a, b) = (&actual.views[i], &held.views[i]);
        assert_eq!(a.world_from_view, b.world_from_view);
        assert_eq!(a.calibration, b.calibration);
        let mask = pixels(&a.semantic);
        let interior = |u: &[u8], v: &[u8], threshold: f32| {
            pixels(u)
                .iter()
                .zip(pixels(v))
                .zip(mask)
                .filter(|((p, q), m)| {
                    **m == person && (0..3).any(|k| (p[k] - q[k]).abs() > threshold)
                })
                .count()
        };
        if gaze {
            assert!(a.depth == b.depth && a.semantic == b.semantic);
            let rgb = interior(&a.color, &b.color, 0.003);
            eprintln!(
                "EYE_OPTICAL seed={seed} actor={} key={} time={:.5} changed_person_rgb={rgb}",
                h.id, keys[i], times[i]
            );
            visible_shifts += usize::from(rgb > 10);
            continue;
        }
        let mut frame = clip.at(activity.phase(times[i]));
        track.apply(times[i], &mut frame);
        let cam_from_actor = Mat4::from_cols_array_2d(&a.world_from_view).inverse()
            * Mat4::from_rotation_y(scene.world_yaw)
            * h.transform().to_matrix();
        let crowns = super::oral_pixels::visible_enamel(&body, &frame, cam_from_actor, a);
        eprintln!(
            "ORAL_OPTICAL seed={seed} actor={} key={} enamel_pixels={} mean_linear_rgb={:?}",
            h.id, keys[i], crowns.0, crowns.1
        );
        if i == 2 {
            // The dark interior of an open mouth must still be the wearer.
            // Project the actual forward lip surfaces to exclude cheeks and
            // verify that opening the lips never exposes the room behind them.
            let skin = body.activity_skin.as_ref().unwrap();
            let lip = &body.parts[&HumanSurface::Lip];
            let centre = (fit.eyes[0] + fit.eyes[1]) * 0.5;
            let frontal = |p: Vec3| (fit.head.inverse() * (p - centre)).z;
            let exterior = lip
                .positions
                .iter()
                .zip(&lip.uvs)
                .zip(&skin.parts[&HumanSurface::Lip])
                .filter_map(|((p, uv), &idx)| {
                    Tissue::chart((*uv).into())
                        .is_none()
                        .then_some((Vec3::from(*p), idx))
                });
            let front = exterior
                .clone()
                .map(|(p, _)| frontal(p))
                .fold(f32::INFINITY, f32::min);
            let k = a.calibration.as_ref().unwrap();
            let (lo, hi) = exterior
                .filter_map(|(p, idx)| {
                    if frontal(p) > front + 0.009 {
                        return None;
                    }
                    let p = skin.palette[usize::from(idx)]
                        .matrix(&frame)
                        .transform_point3(p);
                    k.project(cam_from_actor.transform_point3(p).to_array())
                        .map(Vec2::from)
                })
                .fold(
                    (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY)),
                    |(lo, hi), v| (lo.min(v), hi.max(v)),
                );
            let lower = lo.lerp(hi, 0.14).ceil().as_uvec2();
            let upper = lo.lerp(hi, 0.86).floor().as_uvec2();
            let (mut count, mut retreat) = (0, 0.0_f32);
            for y in lower.y..=upper.y {
                for x in lower.x..=upper.x {
                    let idx = (y * k.image_size[0] + x) as usize;
                    assert_eq!(
                        mask[idx], person,
                        "open mouth showed another surface at ({x},{y})"
                    );
                    let d = pixels(&a.depth)[idx][0] - pixels(&b.depth)[idx][0];
                    assert!(
                        d.is_finite() && d < 0.085,
                        "mouth depth jumped by {d} m at ({x},{y})"
                    );
                    retreat = retreat.max(d);
                    count += 1;
                }
            }
            assert!(count > 80);
            assert!(
                crowns.0 > 12,
                "no visible enamel during the utterance: {}",
                crowns.0
            );
            eprintln!(
                "FACE_MOUTH actor={} checked_pixels={count} maximum_depth_retreat_m={retreat:.5}",
                h.id
            );
        }
        let rgb = interior(&a.color, &b.color, 0.003);
        let depth = interior(&a.depth, &b.depth, 0.0005);
        eprintln!("FACE_OPTICAL seed={seed} actor={} key={} time={:.5} changed_person_rgb={} changed_depth={}",h.id,keys[i],times[i],rgb,depth);
        if i == 0 {
            assert_eq!((rgb, depth), (0, 0));
        } else {
            assert!(rgb > 80 && depth > 50);
        }
    }
    if gaze {
        assert!(visible_shifts >= 2);
    }
    // Each acting frame has a control with identical optical/body state.
    actual.views = actual
        .views
        .into_iter()
        .zip(held.views)
        .take(3)
        .flat_map(|(active, neutral)| [active, neutral])
        .collect();
    save_color_gallery(&actual, 2, &[0, 1, 2], "ZEROVERSE_FACIAL_PNG");
}

#[test]
#[ignore = "native RGB, depth and semantic side views of the dressed seat contact"]
fn seated_legs_and_shoes_seen_from_both_sides() {
    use crate::scene::procedural_indoor::motion::capture_tests::{
        aim, capture_from, load, save_color_gallery, SAMPLER,
    };
    use crate::{
        app::BevyZeroverseConfig,
        render::{depth::DepthFormat, RenderMode},
        scene::ZeroverseSceneType,
    };
    let _guard = SAMPLER.lock().unwrap();
    let (seed, chair) = if std::env::var_os("ZEROVERSE_SEAT_COWORKING").is_some() {
        (156, 3)
    } else {
        (19, 7)
    };
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_seed: Some(seed),
        indoor_layout: IndoorLayout::Mixed,
        indoor_density: 0.7,
        indoor_human_density: 0.7,
        indoor_camera: Some(MEETING_CAMERA.into()),
        num_cameras: 4,
        depth_format: DepthFormat::Linear,
        z_depth: true,
        width: 368.,
        height: 368.,
        playback_steps: 1,
        render_modes: modes.clone(),
        initialize_scene: false,
        headless: true,
        editor: false,
        keybinds: false,
        gizmos: false,
        image_copiers: true,
        ..default()
    });
    let h = scene
        .humans
        .iter()
        .find(|h| h.chair == Some(chair))
        .unwrap();
    let tf = h.transform();
    let fitted = h.pose_program.as_ref().unwrap().pan_posture.unwrap();
    assert!(fitted.forward_m > 0.02 && fitted.heel_pitch_rad > 0.25);
    eprintln!(
        "CHAIR_SIDES seed={seed} actor={} chair={chair} wearer={} {fitted:?}",
        h.id, h.seed
    );
    let points = [-1., 1.].map(|s| {
        (
            tf.transform_point(Vec3::new(s * 1.0, 0.268, -0.408)),
            tf.transform_point(Vec3::new(0., 0.293, -0.245)),
        )
    });
    let detail = [-1., 1.].map(|s| {
        (
            tf.transform_point(Vec3::new(s * 0.540, 0.405, -0.355)),
            tf.transform_point(Vec3::new(s * 0.10, 0.445, -0.25)),
        )
    });
    let shots = [points[0], points[1], detail[0], detail[1]];
    aim(&mut app, &shots, 46.);
    let mut sample = capture_from(&mut app, 0., vec![], modes);
    assert_eq!(sample.views.len(), 4);
    let person = crate::render::semantic::SemanticLabel::Person
        .color()
        .to_linear()
        .to_f32_array();
    for v in &sample.views {
        let depth = rgba(&v.depth);
        let mask = rgba(&v.semantic);
        assert!(
            mask.iter()
                .zip(depth)
                .filter(|(m, d)| **m == person && d[0].is_finite() && d[0] > 0.)
                .count()
                > 2000
        );
    }
    // Arrange left and right views in columns for the diagnostic gallery.
    sample.views.swap(1, 2);
    save_color_gallery(&sample, 2, &[0, 1], "ZEROVERSE_PAN_PNG");
}

#[test]
#[ignore = "calibrated views of a long groom, upper sleeves and the back of the installed chair"]
fn seated_hair_and_elbows_at_the_backrest() {
    use crate::scene::procedural_indoor::motion::capture_tests::{
        aim, capture_from, load, save_color_gallery, SAMPLER,
    };
    use crate::{
        app::BevyZeroverseConfig,
        render::{depth::DepthFormat, RenderMode},
        scene::ZeroverseSceneType,
    };
    let _guard = SAMPLER.lock().unwrap();

    use crate::scene::procedural_indoor::humans::fixtures::BACKRESTS;
    let choice = std::env::var("ZEROVERSE_CHAIR_FIT").unwrap_or_default();
    let (_, seed, wearer, style) = BACKRESTS
        .into_iter()
        .find(|row| row.0 == choice)
        .unwrap_or(BACKRESTS[0]);
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_seed: Some(seed),
        indoor_layout: IndoorLayout::Conference,
        indoor_density: 0.65,
        indoor_human_density: 0.85,
        indoor_camera: Some(MEETING_CAMERA.into()),
        num_cameras: 4,
        depth_format: DepthFormat::Linear,
        z_depth: true,
        width: 368.,
        height: 368.,
        playback_steps: 1,
        render_modes: modes.clone(),
        initialize_scene: false,
        headless: true,
        editor: false,
        keybinds: false,
        gizmos: false,
        image_copiers: true,
        ..default()
    });

    let h = scene.wearer(wearer);
    assert_eq!(h.hairstyle, style);
    let id = h.id;
    let tf = h.transform();
    let pan = h
        .pose_program
        .as_ref()
        .unwrap()
        .chair_seat_height_m
        .unwrap();
    let p = |x, y, z| tf.transform_point(Vec3::new(x, y + pan, z));
    let shots = [
        (p(-0.85, 0.41, 0.32), p(0., 0.365, 0.045)),
        (p(0.85, 0.435, 0.32), p(0., 0.365, 0.045)),
        (p(-0.12, 0.52, 1.), p(0., 0.365, 0.125)),
        (p(0.18, 1.08, 0.70), p(0., 0.435, 0.125)),
    ];
    eprintln!(
        "SEAT_CHECK room={seed} actor={id} wearer={} chair={:?} style={} posture={:?}",
        h.seed,
        h.chair,
        h.hairstyle,
        h.pose_program.as_ref().unwrap().pan_posture
    );
    aim(&mut app, &shots, 54.);
    let sample = capture_from(&mut app, 0., vec![], modes);
    assert_eq!(sample.views.len(), 4);
    let person = crate::render::semantic::SemanticLabel::Person
        .color()
        .to_linear()
        .to_f32_array();
    let mut visible = 0;
    for v in &sample.views {
        let depth = rgba(&v.depth);
        let mask = rgba(&v.semantic);
        let visible_pixels = mask
            .iter()
            .zip(depth)
            .filter(|(m, d)| **m == person && d[0].is_finite() && d[0] > 0.)
            .count();
        visible += usize::from(visible_pixels > 1800);
        eprintln!("UPPER surface {visible_pixels}");
    }

    save_color_gallery(&sample, 2, &[0, 1], "ZEROVERSE_CHAIR_PNG");
    assert!(visible >= 3);
}

fn rgba(bytes: &[u8]) -> &[[f32; 4]] {
    bytemuck::cast_slice(bytes)
}
