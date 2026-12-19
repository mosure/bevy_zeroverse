//! A moving courtyard camera can see seated guests through a passing
//! walker. Seek independently to the middle of the same room and rig.
use super::*;
use crate::scene::procedural_indoor::motion::capture_tests::capture_from;

#[test]
#[ignore = "mixed-lens RGB, depth, posed diners and flow on native Vulkan"]
fn courtyard_moving_visitors_and_cameras_seek_to_the_same_exposure() {
    let _guard = SAMPLER.lock().unwrap();
    let mut cfg = camera_config(502, IndoorLayout::Courtyard);
    cfg.num_cameras = 4;
    cfg.indoor_human_density = 0.45;
    cfg.dynamic_scene = true;
    cfg.ssaa_factor = 1;
    cfg.z_depth = false;
    cfg.indoor_camera =
        Some(r#"{"motion_fraction":1,"duration_seconds":4.0,"lenses":{"probability":0.5}}"#.into());
    cfg.playback_steps = 3;
    cfg.width = 288.;
    cfg.height = 192.;
    cfg.render_modes.push(RenderMode::OpticalFlow);
    let modes = cfg.render_modes.clone();
    let (mut app, room) = load(cfg);
    let clip = capture_from(&mut app, 0.125, vec![0.375, 0.625], modes.clone());
    assert_eq!(clip.views.len(), 12);
    let fish = clip.views[..4]
        .iter()
        .filter(|v| v.calibration.as_ref().unwrap().fisheye.is_some())
        .count();
    assert!((1..4).contains(&fish));
    let moving = room
        .humans
        .iter()
        .filter(|h| h.pose.seated())
        .filter(|h| {
            let i = clip
                .human_instance_ids
                .iter()
                .position(|&id| id == h.id as i64)
                .unwrap();
            clip.human_pose_steps[0][i] != clip.human_pose_steps[2][i]
        })
        .count();
    assert!(moving >= 2);
    assert!(clip.views[..4]
        .iter()
        .zip(&clip.views[8..])
        .any(|(a, b)| a.world_from_view != b.world_from_view));
    app.world_mut()
        .resource_mut::<BevyZeroverseConfig>()
        .playback_steps = 1;
    let direct = capture_from(&mut app, 0.375, vec![], modes);
    assert_eq!(direct.views.len(), 4);
    assert_eq!(clip.human_instance_ids, direct.human_instance_ids);
    assert_eq!(clip.human_pose_steps[1], direct.human_pose_steps[0]);
    for (a, b) in clip.views[4..8].iter().zip(&direct.views) {
        assert_eq!(a.time_seconds, Some(1.5));
        assert_eq!(a.time_seconds, b.time_seconds);
        assert_eq!(a.trajectory_progress, b.trajectory_progress);
        assert_eq!(a.world_from_view, b.world_from_view);
        assert_eq!(a.calibration, b.calibration);
        assert!(!a.semantic.is_empty() && !a.depth.is_empty() && !a.color.is_empty());
        assert!(a.semantic == b.semantic && a.depth == b.depth);
        assert!(a.color == b.color);
    }
    let person = SemanticLabel::Person.color().to_linear().to_f32_array();
    let mut matched = 0;
    let mut visible = 0;
    let mut original = 0;
    for (a, b) in clip.views.iter().zip(&clip.views[4..]) {
        let labels = bytemuck::cast_slice::<u8, [f32; 4]>(&a.semantic);
        let next = bytemuck::cast_slice::<u8, [f32; 4]>(&b.semantic);
        let flow = bytemuck::cast_slice::<u8, [f32; 4]>(&a.optical_flow);
        assert_eq!(labels.len(), flow.len());
        let [w, h] = a.calibration.as_ref().unwrap().image_size;
        for (i, (label, p)) in labels.iter().zip(flow).enumerate() {
            if *label != person || p[2] != 1. || p[3] != 1. {
                continue;
            }
            let x = ((i % w as usize) as f32 + p[0]).round() as i32;
            let y = ((i / w as usize) as f32 + p[1]).round() as i32;
            if (0..w as i32).contains(&x) && (0..h as i32).contains(&y) {
                visible += 1;
                matched += usize::from(next[y as usize * w as usize + x as usize] == person);
                original += usize::from(next[i] == person);
            }
        }
    }
    eprintln!("{moving} moving diners, {matched}/{visible} visible correspondences, {original} without reprojection");
    assert!(visible > 128 && matched * 100 > visible * 95 && matched > original);
}
