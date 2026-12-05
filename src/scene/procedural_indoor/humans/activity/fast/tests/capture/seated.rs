use super::*;

#[test]
#[ignore = "native optical replay of two seated strokes, rest and rewind"]
fn seated_exchange_skin_and_pose_seek_together() {
    use crate::scene::procedural_indoor::{
        humans::body::build_for_scene,
        layout::segment_hits_box,
        motion::capture_tests::{aim, capture_from, load, save_color_gallery, SAMPLER},
    };
    use crate::{
        app::BevyZeroverseConfig,
        render::{semantic::SemanticLabel, RenderMode},
        scene::ZeroverseSceneType,
    };
    let _guard = SAMPLER.lock().unwrap();
    let seed = std::env::var("ZEROVERSE_FAST_SEED")
        .ok()
        .map(|s| s.parse().unwrap())
        .unwrap_or(93006);
    let gallery = std::env::var_os("ZEROVERSE_SEATED_STRIP").is_some();
    let n = if gallery { 96 } else { 8 };
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_seed: Some(seed),
        indoor_layout: IndoorLayout::Conference,
        indoor_density: 0.65,
        indoor_human_density: 0.85,
        human_motion: Some(transitions::SEATED_POLICY.into()),
        indoor_camera: Some(
            r#"{"duration_seconds":16,"primary_room":false,"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#.into()
        ),
        num_cameras: 1,
        width: 288.,
        height: 288.,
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
    let (a, h) = transitions::seated_speaker(&scene).expect("seed retains a full seated gesture");
    let body = build_for_scene(&scene, h);
    let clip = Clip::new(a, h, &body);
    let p = a.seated_phrases.as_ref().unwrap();
    let tf = h.transform();
    let target = tf.transform_point(body.local_joints[2].lerp(body.local_joints[4], 0.24));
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
    let eye = [0.20, 0.42, 0.68, 0.88]
        .into_iter()
        .find_map(|elevation: f32| {
            for distance in [1.82, 2.2, 1.45, 1.05, 0.85, 2.8, 3.6] {
                for i in 0_i32..33 {
                    let angle = (i + 1) / 2 * if i % 2 == 0 { -1 } else { 1 };
                    let (s, c) = (angle as f32 * PI / 16.).sin_cos();
                    let (up, flat) = elevation.sin_cos();
                    let eye =
                        target + tf.rotation * (distance * Vec3::new(flat * s, up, -flat * c));
                    if clearance.point_clear(&scene, eye)
                        && !obstacles.iter().any(|&(lo, hi)| {
                            !(lo.cmple(target).all() && hi.cmpge(target).all())
                                && segment_hits_box(eye, target, lo, hi)
                        })
                    {
                        return Some(eye);
                    }
                }
            }
            None
        })
        .expect("clear view of the seated participant");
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
    fn rgba(bytes: &[u8]) -> &[[f32; 4]] {
        bytemuck::cast_slice(bytes)
    }
    let base = rgba(&view.semantic);
    let initial = rgba(&view.depth);
    let mut changes = [0_usize; 2];
    for (i, &t) in times.iter().enumerate() {
        let frame = clip.at(a.phase(t));
        let captured = &sample.human_pose_steps[i][id];
        for (p, &j) in captured.bone_positions.iter().zip(&frame.joints) {
            assert!(Vec3::from(*p).distance(transform.transform_point(j)) < 0.001);
        }
        let v = &sample.views[i];
        assert_eq!(
            (&view.calibration, &view.world_from_view),
            (&v.calibration, &v.world_from_view)
        );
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
    assert!(
        changes[0] > 180 && changes[1] > 100,
        "visible depth and silhouette changes {changes:?}"
    );
    save_color_gallery(
        &sample,
        1,
        &(0..n).collect::<Vec<_>>(),
        "ZEROVERSE_SEATED_STRIP",
    );
    save_color_gallery(
        &sample,
        1,
        &[0, n / 4, n / 2, 3 * n / 4],
        "ZEROVERSE_SEATED_PNG",
    );
    eprintln!("SEATED_OPTICAL seed={seed} actor={} strokes={:?},{:?} max_depth_mask={changes:?} frames={n} duration_s={:.4}",h.id,p.strokes[0].kind,p.strokes[1].kind,(last-first)*16.);
}
