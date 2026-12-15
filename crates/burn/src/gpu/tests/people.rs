use super::*;
use bevy_zeroverse::scene::procedural_indoor::{
    humans::activity::{MatFlow, SupportedAction},
    layout::IndoorLayout,
};

#[test]
#[ignore = "native WGPU, including software Vulkan: procedural people in tensors and archive"]
fn fast_people_reach_gpu_and_archive_at_the_same_instant() -> Result<()> {
    capture_and_compare(IndoorLayout::Hallway, 93002, false)
}

#[test]
#[ignore = "native WGPU: independently phased cyclist in full room RGB, flow and pose tensors"]
fn fast_cyclists_reach_gpu_and_archive_at_the_same_instant() -> Result<()> {
    capture_and_compare(IndoorLayout::CyclingStudio, 93000, false)
}

#[test]
#[ignore = "native WGPU: treadmill strides and arm swing in registered tensors and archive"]
fn fast_treadmill_walkers_reach_gpu_and_archive_at_the_same_instant() -> Result<()> {
    capture_and_compare(IndoorLayout::FitnessRoom, 93000, false)
}

#[test]
#[ignore = "native WGPU: planted feet and moving hips in tensors, annotations and archive"]
fn fast_mat_exercise_reaches_gpu_and_archive_at_the_same_instant() -> Result<()> {
    capture_and_compare(IndoorLayout::YogaStudio, 93000, false)
}

#[test]
#[ignore = "native WGPU, including software Vulkan: dynamic preset on GPU and archive"]
fn dynamic_scene_preset_reaches_people_furniture_lights_and_gpu_capture() -> Result<()> {
    capture_and_compare(IndoorLayout::OpenOffice, 93000, true)
}

fn capture_and_compare(layout: IndoorLayout, seed: u64, dynamic_scene: bool) -> Result<()> {
    setup_test_assets();
    channels::init_channels();
    let cycling = layout == IndoorLayout::CyclingStudio;
    let mat = layout == IndoorLayout::YogaStudio;
    let treadmill = layout == IndoorLayout::FitnessRoom;
    let station = cycling || mat || treadmill;
    let mut renderer = Renderer::with_transport(
        BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::ProceduralIndoor,
            indoor_layout: layout,
            indoor_seed: Some(seed),
            indoor_human_density: if station { 1. } else { 0.85 },
            dynamic_scene,
            human_motion: (!dynamic_scene).then(|| serde_json::json!({"engine":"procedural", "fraction":1, "max_actors": if station {16} else {6},
                "locomotion_fraction": if station {0.} else {0.65}}).to_string()),
            width: 160.,
            height: 160.,
            num_cameras: 3,
            playback_steps: 3,
            playback_step: 0.25,
            ssaa_factor: 1,
            render_modes: vec![RenderMode::Color, RenderMode::OpticalFlow],
            ..default()
        },
        Transport::Wgpu,
    )?;
    let gpu = renderer.sample_seed(seed)?;
    let archive = cpu_capture(&mut renderer, seed);
    assert_eq!(gpu.metadata.human_instance_ids, archive.human_instance_ids);
    assert_eq!(gpu.metadata.human_pose_steps, archive.human_pose_steps);
    assert_eq!(archive.human_pose_steps.len(), 3);
    let room = archive.indoor.as_ref().unwrap();
    let gpu_room = gpu.metadata.indoor.as_ref().unwrap();
    assert_eq!(gpu_room.fast_human_motion, room.fast_human_motion);
    assert_eq!(gpu_room.supported_activities, room.supported_activities);
    let motion = room.fast_human_motion.as_ref().unwrap();
    if dynamic_scene {
        let objects = room.indoor_motion.as_ref().unwrap();
        assert_eq!(gpu_room.indoor_motion.as_ref(), Some(objects));
        let moving_objects = objects
            .mechanisms
            .iter()
            .filter(|m| m.rejection.is_none())
            .count();
        assert!(moving_objects > 0);
        let appearance = room.appearance.as_ref().unwrap();
        assert_eq!(appearance.sensor.probability, 0.25);
        assert_eq!(gpu_room.appearance.as_ref(), Some(appearance));
        let gpu_meta = gpu.metadata.indoor_render_metadata.as_ref().unwrap();
        let archive_meta = archive.indoor_render_metadata.as_ref().unwrap();
        for metadata in [gpu_meta, archive_meta] {
            assert_eq!(metadata["human_motion"]["engine"], "procedural");
            assert_eq!(metadata["human_motion"]["model_loads"], 0);
            assert_eq!(metadata["human_motion"]["generated_batches"], 0);
        }
        assert_eq!(gpu_meta["camera_sensor"], archive_meta["camera_sensor"]);
        assert_eq!(gpu_meta["rgb_artifacts"], archive_meta["rgb_artifacts"]);
        for i in 0..3 {
            assert_eq!(
                !archive_meta["camera_sensor"]["cameras"][i].is_null(),
                appearance.sensor.profile(seed, i).is_some()
            );
        }
        eprintln!(
            "{moving_objects} moving mechanisms, {} changing screens, {} lighting changes",
            objects.appearance.screens.len(),
            objects.appearance.lights.len()
        );
    }
    if layout == IndoorLayout::Hallway {
        assert!(
            motion
                .actors
                .iter()
                .any(|a| a.walking_form.is_some_and(|f| f.toe_off_rad > 0.))
        );
    }
    let mut moving = 0;
    let mut moving_rider = false;
    let mut treadmill_arm_swing = false;
    let mut weight_bearing = false;
    let actors = motion.actors.iter().map(|a| a.actor_id).chain(
        room.supported_activities
            .iter()
            .filter(|a| motion.selected.contains(&a.actor_id))
            .map(|a| a.actor_id),
    );
    for id in actors {
        let index = archive
            .human_instance_ids
            .iter()
            .position(|&actual| actual == id as i64)
            .unwrap();
        let poses = &archive.human_pose_steps;
        if room.supported_activities.iter().any(|a| {
            a.actor_id == id
                && matches!(
                    a.mat_flow,
                    Some(MatFlow::ChairPose | MatFlow::HipHinge | MatFlow::LateralWeightShift)
                )
        }) {
            let first = &poses[0][index].bone_positions;
            for step in &poses[1..] {
                let now = &step[index].bone_positions;
                for foot in [15, 16, 19, 20] {
                    assert_eq!(now[foot], first[foot]);
                }
                weight_bearing |= Vec3::from(now[0]).distance(first[0].into()) > 0.025;
            }
        }
        if let Some(activity) = room
            .supported_activities
            .iter()
            .find(|a| a.actor_id == id && a.cardio_form.is_some())
        {
            let first = &poses[0][index].bone_positions;
            for step in &poses[1..] {
                let now = &step[index].bone_positions;
                let travel = |k: usize| Vec3::from(now[k]).distance(first[k].into());
                if matches!(activity.action, SupportedAction::Pedal { .. }) {
                    for k in [0, 7, 8, 11, 12] {
                        assert_eq!(now[k], first[k]);
                    }
                    moving_rider |= travel(5).max(travel(9)) > 0.002 && travel(15) > 0.015;
                } else if activity.action == SupportedAction::BeltWalk {
                    treadmill_arm_swing |= travel(7).max(travel(11)) > 0.015 && travel(15) > 0.02;
                }
            }
        }
        if poses[1..].iter().any(|step| {
            step[index]
                .bone_positions
                .iter()
                .zip(&poses[0][index].bone_positions)
                .any(|(&a, &b)| Vec3::from(a).distance_squared(b.into()) > 0.02_f32.powi(2))
        }) {
            moving += 1;
        }
    }
    assert!(
        !cycling || moving_rider,
        "fixture must contain a cycling actor with moving landmarks"
    );
    assert!(
        !treadmill || treadmill_arm_swing,
        "fixture requires fitted treadmill arm swing"
    );
    assert!(
        !mat || weight_bearing,
        "fixture must transfer weight over planted feet"
    );
    assert!(
        moving > 0,
        "fixture must move an admitted actor by at least 2 cm"
    );
    assert_eq!(gpu.views.len(), 9);
    assert_eq!(gpu.views.len(), archive.views.len());
    let mut exact_rgb = 0;
    let mut worst_rmse = 0.0_f64;
    for (index, (view, expected)) in gpu.views.iter().zip(&archive.views).enumerate() {
        let actual = &gpu.metadata.views[index];
        assert_eq!(actual.calibration, expected.calibration);
        assert_eq!(actual.world_from_view, expected.world_from_view);
        assert_eq!(actual.trajectory_progress, expected.trajectory_progress);
        assert_eq!(
            gpu.metadata
                .human_poses_for_view(index)
                .map_err(anyhow::Error::msg)?,
            archive
                .human_poses_for_view(index)
                .map_err(anyhow::Error::msg)?
        );
        equal_plane(
            values(view.optical_flow.clone().unwrap()),
            floats(&expected.optical_flow),
            "forward optical flow",
        );
        let actual = values(view.color.clone().unwrap());
        let reference = floats(&expected.color);
        assert_eq!(actual.len(), 160 * 160 * 4);
        assert_eq!(reference.len(), actual.len());
        let mut equal = true;
        let mut squared = 0.0;
        // Independent renders can differ slightly in the order of floating-point light sums.
        for (pixel, target) in actual
            .as_chunks::<4>()
            .0
            .iter()
            .zip(reference.as_chunks::<4>().0)
        {
            assert_eq!(pixel[3].to_bits(), target[3].to_bits());
            for (&a, &b) in pixel[..3].iter().zip(&target[..3]) {
                equal &= a.to_bits() == b.to_bits();
                assert!((a - b).abs() < 0.02, "RGB view {index} channel {a} vs {b}");
                squared += f64::from(a - b).powi(2);
            }
        }
        exact_rgb += usize::from(equal);
        let rmse = (squared / (160.0 * 160.0 * 3.0)).sqrt();
        assert!(rmse < 1e-4, "RGB view {index} RMSE {rmse}");
        worst_rmse = worst_rmse.max(rmse);
    }
    eprintln!(
        "{moving} moving actor tracks, {exact_rgb}/9 exact RGB planes, worst RGB RMSE {worst_rmse:.8}, all optical flow and projected poses exact"
    );
    Ok(())
}
