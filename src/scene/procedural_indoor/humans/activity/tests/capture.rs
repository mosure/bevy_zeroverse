use super::*;

#[test]
#[ignore = "full seeded room capture on native Vulkan, including llvmpipe"]
fn supported_people_move_in_rgb_and_registered_pose_steps() {
    use crate::scene::procedural_indoor::motion::capture_tests::{
        aim, capture, load, save_color_gallery, SAMPLER,
    };
    use crate::{
        app::BevyZeroverseConfig,
        render::{semantic::SemanticLabel, RenderMode},
        scene::ZeroverseSceneType,
    };
    let _guard = SAMPLER.lock().unwrap();
    let family = std::env::var("ZEROVERSE_SUPPORT_FIXTURE").unwrap_or_else(|_| "cycle".into());
    let (layout, kind) = match family.as_str() {
        "belt" => (IndoorLayout::FitnessRoom, HumanPoseKind::TreadmillWalking),
        "mat" => (IndoorLayout::YogaStudio, HumanPoseKind::StandingStretching),
        "chair" => (
            if std::env::var("ZEROVERSE_SUPPORT_LAYOUT").as_deref() == Ok("conference") {
                IndoorLayout::Conference
            } else {
                IndoorLayout::Coworking
            },
            HumanPoseKind::SeatedListening,
        ),
        _ => (IndoorLayout::CyclingStudio, HumanPoseKind::Cycling),
    };
    let seed = std::env::var("ZEROVERSE_SUPPORT_SEED")
        .ok()
        .map(|s| s.parse().unwrap())
        .unwrap_or_else(|| participant(layout, kind).0.seed);
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_seed: Some(seed),
        indoor_layout: layout,
        indoor_density: 0.65,
        indoor_human_density: 1.,
        indoor_motion: Some(r#"{"supported_person_fraction":1,"chair_fraction":1}"#.into()),
        human_motion: std::env::var("ZEROVERSE_SUPPORT_MOTION").ok(),
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        num_cameras: 1,
        width: 320.,
        height: 320.,
        playback_steps: 4,
        render_modes: modes.clone(),
        initialize_scene: false,
        editor: false,
        headless: true,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        ..default()
    });
    let requested_flow = std::env::var("ZEROVERSE_MAT_FLOW").ok();
    let (a, h, mover) = scene
        .supported_activities
        .iter()
        .filter_map(|a| {
            if scene.fast_human_motion.as_ref().is_some_and(|motion| !motion.selected.contains(&a.actor_id)) {
                return None;
            }
            if requested_flow.as_ref().is_some_and(|name| a.mat_flow.is_none_or(|f| format!("{f:?}") != *name)) {
                return None;
            }
            let h = scene.humans.iter().find(|h| {
                h.id == a.actor_id && (h.pose == kind || family == "chair" && h.pose.seated())
            })?;
            let mover = scene
                .indoor_motion
                .as_ref()?
                .mechanisms
                .iter()
                .find(|m| m.rider_id == Some(h.id));
            if family == "chair" && (mover.is_none() || !matches!(a.action,SupportedAction::Seated{hands} if hands != [SeatedHandMotion::Still;2])) {
                return None;
            }
            Some((a, h, mover))
        })
        .max_by(|x, y| {
            let distance =
                |m: Option<&motion::MechanismReport>| m.map_or(0., |m| m.translation_m.length());
            distance(x.2)
                .total_cmp(&distance(y.2))
                .then(y.1.id.cmp(&x.1.id))
        })
        .unwrap_or_else(|| panic!("{seed} {family} admitted {:?}", scene.supported_activities));
    let transform = h.transform();
    let target = transform.transform_point(Vec3::Y * if h.pose.seated() { 0.92 } else { 1.05 });
    let obstacles = scene.camera_obstacles();
    let eye = (0..32)
        .find_map(|i| {
            let angle = 0.88 + i as f32 * TAU / 32.;
            let eye = target
                + transform.rotation * Vec3::new(angle.cos() * 2.8, 0.31, -angle.sin() * 2.8);
            (scene.camera_clear(eye)
                && !obstacles
                    .iter()
                    .filter(|(lo, hi)| !(lo.cmple(target).all() && hi.cmpge(target).all()))
                    .any(|&(lo, hi)| {
                        crate::scene::procedural_indoor::layout::segment_hits_box(
                            eye, target, lo, hi,
                        )
                    }))
            .then_some(eye)
        })
        .unwrap_or(target + transform.rotation * Vec3::new(2.4, 0.25, -1.4));
    aim(&mut app, &[(eye, target)], 53.);
    let mid = (0.34 / a.cycles).min(0.49);
    let times = if let Some(m) = mover {
        [0., (m.interval[0] + m.interval[1]) * 0.5, m.interval[1], 0.]
    } else {
        [0., mid, (0.59 / a.cycles).min(0.92), 0.]
    };
    let sample = capture(&mut app, times[1..].to_vec(), modes);
    save_color_gallery(&sample, 1, &[0, 1, 2], "ZEROVERSE_SUPPORT_PNG");
    let axis = sample
        .human_instance_ids
        .iter()
        .position(|&i| i == h.id as i64)
        .unwrap();
    let body = crate::scene::procedural_indoor::humans::body::build_for_scene(&scene, h);
    let clip = Clip::new(a, h, &body);
    if scene.fast_human_motion.is_some() {
        assert!(a.start_cycle > 0.);
        let active = |frame: &pose::Frame| {
            frame.head.angle_between(body.local_head_rotation) > 0.005
                || frame
                    .joints
                    .iter()
                    .zip(&body.local_joints)
                    .any(|(p, rest)| p.distance(*rest) > 0.001)
        };
        if a.seated_phrases.is_some() {
            // The first exposure can land in a genuine conversational pause.
            assert!(clip.0.iter().any(active));
        } else {
            assert!(active(&clip.at(a.phase(0.))));
        }
    }
    let root = Transform::from_rotation(Quat::from_rotation_y(scene.world_yaw));
    assert_eq!(sample.human_pose_steps.len(), 4);
    let mut fingertip_travel = 0.0_f32;
    let mut shoulder_travel = 0.0_f32;
    for (&t, step) in times.iter().zip(&sample.human_pose_steps) {
        let seat = mover
            .and_then(|m| m.rigid_transform_at(t))
            .unwrap_or(Transform::IDENTITY);
        let tf = root.mul_transform(seat.mul_transform(transform));
        let frame = clip.at(a.phase(t));
        for k in [5, 9] {
            shoulder_travel = shoulder_travel.max(frame.joints[k].distance(body.local_joints[k]));
        }
        for k in [8, 12] {
            fingertip_travel = fingertip_travel.max(frame.joints[k].distance(body.local_joints[k]));
        }
        assert!(
            Quat::from_array(step[axis].bone_rotations[4])
                .dot(tf.rotation * frame.head)
                .abs()
                > 0.999999
        );
        for (p, &local) in step[axis].bone_positions.iter().zip(&frame.joints) {
            assert!(
                Vec3::from(*p).distance(tf.transform_point(local)) < 0.001,
                "{seed} {family} t={t} landmark"
            );
        }
    }
    if scene.fast_human_motion.is_some() && matches!(family.as_str(), "cycle" | "belt") {
        assert!(
            a.cardio_form.is_some(),
            "this fitted participant must clear upper-body movement"
        );
        assert!(
            shoulder_travel > 0.001,
            "{family} shoulder travel {shoulder_travel}"
        );
        if family == "cycle" {
            assert_eq!(fingertip_travel, 0.);
        } else {
            assert!(fingertip_travel > 0.015);
        }
    }
    if family == "chair" {
        assert!(
            fingertip_travel > 0.008,
            "seated fingertip travelled {fingertip_travel} m relative to its moving chair"
        );
    }
    let views = &sample.views;
    assert_eq!(views.len(), 4);
    let person = SemanticLabel::Person.color().to_linear().to_f32_array();
    let mask = |v: &[u8]| {
        bytemuck::cast_slice::<u8, [f32; 4]>(v)
            .iter()
            .map(|p| p == &person)
            .collect::<Vec<_>>()
    };
    let m0 = mask(&views[0].semantic);
    let m1 = mask(&views[1].semantic);
    let person_pixels = m0.iter().filter(|&&v| v).count();
    let changed = bytemuck::cast_slice::<u8, [f32; 4]>(&views[0].color)
        .iter()
        .zip(bytemuck::cast_slice::<u8, [f32; 4]>(&views[1].color))
        .enumerate()
        .filter(|(i, (p, q))| {
            (m0[*i] || m1[*i]) && p.iter().zip(*q).take(3).any(|(a, b)| (a - b).abs() > 0.004)
        })
        .count();
    assert!(
        person_pixels > 200 && changed > 40,
        "{family} {seed} {person_pixels} visible person pixels, {changed} changed"
    );
    assert!(
        views[0].color == views[3].color
            && views[0].semantic == views[3].semantic
            && views[0].depth == views[3].depth
    );
    eprintln!("{family} {seed} actor {}: {person_pixels} visible person pixels, {changed} changed mid-stroke, RGB/depth/semantic exact on rewind, action {:?}, mat {:?}, start cycle {:.5}, gesture {:?}, finger travel {fingertip_travel:.3} m, shoulder travel {shoulder_travel:.4} m",h.id,a.action,a.mat_flow,a.start_cycle,a.seated_gesture);
}
