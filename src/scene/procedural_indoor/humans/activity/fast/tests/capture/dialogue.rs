//! Two fixed viewpoints on one exchange. The optical check must identify
//! moving enamel on each actor's own skin with the other person in the room.
use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, RenderMode},
    scene::{
        procedural_indoor::{
            humans::{activity::runtime::Participant, body::build_for_scene},
            motion::capture_tests::{aim, capture_from, load, save_color_gallery, SAMPLER},
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "two native RGB, depth and semantic views of a conversational turn"]
fn tablemates_take_turns_and_rewind_on_the_same_camera_clock() {
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let seed = 93001;
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_seed: Some(seed),
        indoor_layout: IndoorLayout::Conference,
        indoor_density: 0.65,
        indoor_human_density: 0.9,
        human_motion: Some(facial::exchange::POLICY.into()),
        indoor_camera: Some(seated::MEETING_CAMERA.into()),
        depth_format: DepthFormat::Linear,
        z_depth: true,
        num_cameras: 2,
        width: 320.,
        height: 320.,
        playback_steps: 3,
        render_modes: modes.clone(),
        initialize_scene: false,
        headless: true,
        editor: false,
        keybinds: false,
        gizmos: false,
        image_copiers: true,
        ..default()
    });
    let ids = facial::exchange::dialogue(&scene).expect("a shared table with two speakers");
    let people = ids.map(|id| {
        let h = scene.humans.iter().find(|h| h.id == id).unwrap();
        let a = scene
            .supported_activities
            .iter()
            .find(|a| a.actor_id == id)
            .unwrap();
        let world = app.world_mut();
        let track = world
            .query::<(&IndoorHumanInstance, &Participant)>()
            .iter(world)
            .find(|(i, _)| i.id == id)
            .unwrap()
            .1
            .face_timeline
            .as_deref()
            .unwrap()
            .clone();
        let body = build_for_scene(&scene, h);
        let clip = Clip::new(a, h, &body);
        (h, a, track, body, clip)
    });
    let phase = |i: usize| i as f32 / 319.;
    // Choose an uninterrupted 1.6 s window with a distinct speaker at
    // each peak. Do not use the rendered pixels to choose the times.
    let jaw = |i| people.each_ref().map(|p| p.2.at(phase(i)).jaw);
    let (mut best, mut keys) = (0., [0, 0]);
    for i in 0..320 {
        let [x, y] = jaw(i);
        for j in i + 1..(i + 33).min(320) {
            let [a, b] = jaw(j);
            for (d, k) in [((x - y).min(b - a), [i, j]), ((y - x).min(a - b), [j, i])] {
                if d > best {
                    best = d;
                    keys = k;
                }
            }
        }
    }
    assert!(best > 0.23, "distinct speech peaks {best}");
    let start = ((keys[0] + keys[1]) / 2).saturating_sub(16).min(287);
    let shots = people.each_ref().map(|(h, a, _, body, clip)| {
        let rig = body.facial_rig.as_ref().unwrap();
        let face = (rig.eyes[0] + rig.eyes[1]) * 0.5 - rig.head * Vec3::Y * 0.036;
        let frame = clip.at(a.phase(phase(start + 16)));
        let tf = h.transform();
        let target = tf.transform_point(frame.bones[4].transform_point3(face));
        (
            target + tf.rotation * frame.head * Vec3::NEG_Z * 0.58,
            target,
        )
    });
    aim(&mut app, &shots, 34.);
    eprintln!("DIALOGUE seed={seed} ids={ids:?} keys={keys:?} start={start}");
    if std::env::var_os("ZEROVERSE_DIALOGUE_STRIP").is_some() {
        let times: Vec<_> = (start..=start + 32).map(phase).collect();
        eprintln!(
            "JAW {:?}",
            (start..=start + 32).map(jaw).collect::<Vec<_>>()
        );
        app.world_mut()
            .resource_mut::<BevyZeroverseConfig>()
            .playback_steps = 33;
        let strip = capture_from(
            &mut app,
            times[0],
            times[1..].to_vec(),
            vec![RenderMode::Color],
        );
        save_color_gallery(
            &strip,
            2,
            &(0..33).collect::<Vec<_>>(),
            "ZEROVERSE_DIALOGUE_STRIP",
        );
        app.world_mut()
            .resource_mut::<BevyZeroverseConfig>()
            .playback_steps = 3;
    }
    let [t, u] = keys.map(phase);
    let sample = capture_from(&mut app, t, vec![u, t], modes);
    assert_eq!(sample.views.len(), 6);
    assert_eq!(sample.human_pose_steps[0], sample.human_pose_steps[2]);
    for (i, (h, a, track, body, clip)) in people.iter().enumerate() {
        let [first, next, rewind] = [0, 2, 4].map(|k| &sample.views[k + i]);
        assert!(
            first.color == rewind.color
                && first.semantic == rewind.semantic
                && first.depth == rewind.depth
        );
        assert!(first.color != next.color && first.depth != next.depth);
        let phase = phase(keys[i]);
        let view = &sample.views[3 * i];
        let view_from_actor = Mat4::from_cols_array_2d(&view.world_from_view).inverse()
            * Mat4::from_rotation_y(scene.world_yaw)
            * h.transform().to_matrix();
        let mut frame = clip.at(a.phase(phase));
        track.apply(phase, &mut frame);
        let (visible, _) = oral_pixels::visible_enamel(body, &frame, view_from_actor, view);
        eprintln!("DIALOGUE actor={} visible enamel={visible}", h.id);
        assert!(visible > 8);
    }
}
