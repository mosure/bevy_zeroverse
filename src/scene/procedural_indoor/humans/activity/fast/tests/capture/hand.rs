use super::*;

#[test]
#[ignore = "native optical A/B of the actual finger skin on an admitted speaker"]
fn pointing_changes_the_visible_hand_at_an_identical_wrist_pose() {
    optical_hand(StrokeKind::Point);
}

#[test]
#[ignore = "native optical replay of individual fitted fingers counting"]
fn counting_fingers_advance_and_rewind_in_a_furnished_room() {
    optical_hand(StrokeKind::Count);
}

fn optical_hand(kind: StrokeKind) {
    use crate::app::BevyZeroverseConfig;
    use crate::render::{semantic::SemanticLabel, RenderMode};
    use crate::scene::procedural_indoor::{
        humans::{activity::runtime::Participant, body::build_for_scene},
        motion::capture_tests::{aim, capture_from, load, save_color_gallery, SAMPLER},
    };
    use crate::scene::ZeroverseSceneType;
    let _guard = SAMPLER.lock().unwrap();
    let seed = std::env::var("ZEROVERSE_FAST_SEED")
        .ok()
        .map(|s| s.parse().unwrap())
        .unwrap_or(if kind == StrokeKind::Count {
            93006
        } else {
            93003
        });
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::OpenOffice,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.85,
        human_motion: Some(hands::POINT_POLICY.into()),
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        num_cameras: 1,
        width: 320.,
        height: 320.,
        playback_steps: if kind == StrokeKind::Count { 4 } else { 2 },
        render_modes: modes.clone(),
        initialize_scene: false,
        headless: true,
        editor: false,
        keybinds: false,
        gizmos: false,
        image_copiers: true,
        ..default()
    });
    let fast = scene.fast_human_motion.as_ref().unwrap();
    let (actor, stroke) =
        hands::complete_stroke(fast, kind).expect("admitted speaker with requested hand shape");
    let h = scene
        .humans
        .iter()
        .find(|h| h.id == actor.actor_id)
        .unwrap();
    let body = build_for_scene(&scene, h);
    let side = usize::from(stroke.right_lead);
    let t = (stroke.start_s
        + (stroke.peak_fraction + stroke.hold_fraction * 0.5) * stroke.duration_s)
        * crate::human_motion::POSE_HZ
        / (fast.frames - 1) as f32;
    let clip = actor.clip(fast.frames, h, &body);
    if kind == StrokeKind::Count {
        let times = [0.34, 0.51, 0.70, 0.34].map(|phase| {
            (stroke.start_s + phase * stroke.duration_s) * crate::human_motion::POSE_HZ
                / (fast.frames - 1) as f32
        });
        let (eye, target, fov) = counting_closeup(&scene, h, &body, &clip, &times[..3], side);
        aim(&mut app, &[(eye, target)], fov);
        let sample = capture_from(&mut app, times[0], times[1..].to_vec(), modes);
        assert_eq!(sample.views.len(), times.len());
        assert_eq!(sample.human_pose_steps[0], sample.human_pose_steps[3]);
        let base = &sample.views[0];
        for view in &sample.views {
            assert_eq!(base.calibration, view.calibration);
            assert_eq!(base.world_from_view, view.world_from_view);
        }
        let last = &sample.views[3];
        assert!(
            base.depth == last.depth && base.color == last.color && base.semantic == last.semantic
        );
        let person = SemanticLabel::Person.color().to_linear().to_f32_array();
        let mut changes = Vec::new();
        for pair in sample.views[..3].windows(2) {
            fn rgba(bytes: &[u8]) -> &[[f32; 4]] {
                bytemuck::cast_slice(bytes)
            }
            let mut depth = 0;
            let mut silhouette = 0;
            for ((a, b), (x, y)) in rgba(&pair[0].semantic)
                .iter()
                .zip(rgba(&pair[1].semantic))
                .zip(rgba(&pair[0].depth).iter().zip(rgba(&pair[1].depth)))
            {
                let (pa, pb) = (*a == person, *b == person);
                silhouette += usize::from(pa != pb);
                depth += usize::from((pa || pb) && (x[0] - y[0]).abs() > 0.001);
            }
            assert!(
                depth > 80 && silhouette > 40,
                "stage depth {depth}, silhouette {silhouette}"
            );
            changes.push((depth, silhouette));
        }
        save_color_gallery(&sample, 1, &[0, 1, 2], "ZEROVERSE_COUNT_PNG");
        eprintln!("COUNT_OPTICAL room={seed} actor={} width={} depth_silhouette={changes:?} times={times:?}",actor.actor_id,stroke.width);
        return;
    }
    let knuckles = body.hand_rig.as_ref().unwrap()[side].anchors();
    let frame = clip.normalized(t);
    let wrist = frame.bones[7 + 4 * side];
    let tf = h.transform();
    let center = tf.transform_point(wrist.transform_point3(knuckles[2][0]));
    let forward = tf.rotation
        * (wrist.transform_point3(knuckles[2][0]) - frame.joints[7 + 4 * side]).normalize();
    let across = tf.rotation
        * wrist
            .transform_vector3(knuckles[4][0] - knuckles[1][0])
            .normalize();
    let mut normal = forward.cross(across).normalize();
    if (center - tf.transform_point(frame.joints[2])).dot(normal) < 0. {
        normal = -normal;
    }
    let eye = [normal, -normal, across, -across]
        .into_iter()
        .flat_map(|axis| {
            [0.48, 0.62, 0.75].map(|d| center + d * (axis + 0.42 * forward).normalize())
        })
        .find(|&p| scene.camera_clear(p))
        .expect("clear view of the fitted hand");
    aim(&mut app, &[(eye, center)], 31.);
    let mut articulated = capture_from(&mut app, t, vec![t], modes.clone());
    assert!(articulated.views[0].color == articulated.views[1].color);
    let world = app.world_mut();
    let mut actors = world.query::<(&IndoorHumanInstance, &mut Participant)>();
    let (_, mut participant) = actors
        .iter_mut(world)
        .find(|(h, _)| h.id == actor.actor_id)
        .unwrap();
    participant.hold_fingers_at_rest();
    let relaxed = capture_from(&mut app, t, vec![t], modes);
    assert_eq!(articulated.human_pose_steps, relaxed.human_pose_steps);
    let (a, b) = (&articulated.views[0], &relaxed.views[0]);
    assert_eq!(a.calibration, b.calibration);
    assert_eq!(a.world_from_view, b.world_from_view);
    let person = SemanticLabel::Person.color().to_linear().to_f32_array();
    let is_person = |x: &[u8]| {
        bytemuck::cast_slice::<_, [f32; 4]>(x)
            .iter()
            .map(|p| *p == person)
            .collect::<Vec<_>>()
    };
    let pa = is_person(&a.semantic);
    let pb = is_person(&b.semantic);
    let silhouette = pa.iter().zip(&pb).filter(|(a, b)| a != b).count();
    let interior = |x: &[u8], y: &[u8]| {
        bytemuck::cast_slice::<_, [f32; 4]>(x)
            .iter()
            .zip(bytemuck::cast_slice::<_, [f32; 4]>(y))
            .enumerate()
            .filter(|(i, (x, y))| (pa[*i] || pb[*i]) && (x[0] - y[0]).abs() > 0.001)
            .count()
    };
    let rgb = interior(&a.color, &b.color);
    let depth = interior(&a.depth, &b.depth);
    assert!(
        silhouette > 40 && rgb > 80 && depth > 80,
        "finger silhouette {silhouette}, RGB {rgb}, depth {depth}"
    );
    articulated.views[1] = relaxed.views.into_iter().next().unwrap();
    save_color_gallery(&articulated, 1, &[1, 0], "ZEROVERSE_FINGERS_PNG");
    eprintln!("HAND_OPTICAL room={seed} actor={} silhouette={silhouette} rgb={rgb} depth={depth} fixed_pose=true", actor.actor_id);
}

/// Find one clear fixed inspection camera for the whole count. Prefer a view
/// that separates the fitted fingertips, including for cupped or tilted palms.
fn counting_closeup(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    body: &HumanAssembly,
    clip: &Clip,
    times: &[f32],
    side: usize,
) -> (Vec3, Vec3, f32) {
    let skin = body.activity_skin.as_ref().unwrap();
    let wrist = 7 + 4 * side;
    let tips = hands::fitted_fingertips(body, side);
    let samples: Vec<[Vec3; 6]> = times
        .iter()
        .map(|&t| {
            let f = clip.normalized(t);
            std::array::from_fn(|i| {
                h.transform().transform_point(if i == 0 {
                    f.joints[wrist]
                } else {
                    let (p, b) = tips[i - 1];
                    skin.palette[b].matrix(&f).transform_point3(p)
                })
            })
        })
        .collect();
    let (lo, hi) = samples.iter().flatten().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), &p| (lo.min(p), hi.max(p)),
    );
    let target = lo.midpoint(hi);
    let out = (target
        - h.transform()
            .transform_point(clip.normalized(times[1]).joints[2]))
    .normalize();
    let obstacles = scene.camera_obstacles();
    let mut best = None;
    for yaw in 0..20 {
        for elevation in [-0.72_f32, -0.36, 0., 0.36, 0.72, 1.05] {
            let (s, c) = (TAU * yaw as f32 / 20.).sin_cos();
            let (y, flat) = elevation.sin_cos();
            let axis = Vec3::new(flat * c, y, flat * s);
            if axis.dot(out) < -0.15 {
                continue;
            }
            let right = Vec3::Y.cross(axis).normalize();
            let up = axis.cross(right);
            for d in [0.46, 0.60, 0.78] {
                let eye = target + d * axis;
                if !scene.camera_clear(eye)
                    || obstacles.iter().any(|&(a, b)| {
                        !(a.cmple(target).all() && b.cmpge(target).all())
                            && crate::scene::procedural_indoor::layout::segment_hits_box(
                                eye, target, a, b,
                            )
                    })
                {
                    continue;
                }
                let project = |p: Vec3| {
                    let v = p - target;
                    Vec2::new(v.dot(right), v.dot(up)) / (d - v.dot(axis))
                };
                let span = samples
                    .iter()
                    .flatten()
                    .map(|&p| project(p).abs().max_element())
                    .fold(0.0_f32, f32::max)
                    .max(0.055);
                let mut gap = f32::MAX;
                let mut length = f32::MAX;
                for (step, points) in samples.iter().enumerate() {
                    let p = points.map(project);
                    for i in 2..=2 + step {
                        length = length.min(p[i].distance(p[0]));
                        for j in 2..i {
                            gap = gap.min(p[i].distance(p[j]));
                        }
                    }
                }
                let score = (gap + 0.45 * length) / span + 0.07 * axis.dot(out);
                if best.is_none_or(|(previous, _, _)| score > previous) {
                    best = Some((score, eye, 2. * (1.28 * span).atan().to_degrees()));
                }
            }
        }
    }
    let (_, eye, fov) = best.expect("clear view of the counting hand");
    (eye, target, fov)
}
