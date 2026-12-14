//! Lossless replay on one device. Only this oracle reads RGB tensors back.
use super::*;
use crate::{chunk, compression::Compression, generator::GenConfig};
use bevy_zeroverse::camera::PlaybackMode;
use bevy_zeroverse_capture::temporal::ClipKey;

#[test]
#[ignore = "renders the same moving room at two capture rates on software or hardware Vulkan"]
fn temporal_clip_10_and_30_hz_sample_the_same_dynamic_world() -> Result<()> {
    use bevy_zeroverse_capture::temporal::{IntervalMs, TemporalClip};
    setup_test_assets();
    channels::init_channels();
    let config = BevyZeroverseConfig {
        indoor_seed: Some(42),
        indoor_layout: procedural_indoor::layout::IndoorLayout::OpenOffice,
        indoor_human_density: 0.85,
        dynamic_scene: true,
        human_motion: Some(
            r#"{"fraction":1,"max_actors":4,"locomotion_fraction":1,"sequence_fraction":0}"#.into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        indoor_camera: Some(
            r#"{"duration_seconds":4,"motion_fraction":1,"path_length_min":0.5}"#.into(),
        ),
        indoor_quality: procedural_indoor::IndoorQuality::Portable,
        num_cameras: 1,
        width: 64.,
        height: 64.,
        ssaa_factor: 1,
        playback_mode: PlaybackMode::Once,
        render_modes: vec![RenderMode::Color],
        ..GenConfig::indoor("", 1).scene_config()
    };
    let mut renderer = Renderer::with_transport(config, Transport::Wgpu)?;
    let mut capture = |hz: u32| -> Result<GpuSample> {
        renderer.config.playback_steps = hz + 1;
        renderer.config.temporal_clip = Some(TemporalClip {
            interval_ms: IntervalMs {
                uniform: [1000. / f64::from(hz); 2],
            },
            start: Default::default(),
        });
        {
            let mut live = renderer
                .app
                .world_mut()
                .resource_mut::<BevyZeroverseConfig>();
            live.playback_steps = renderer.config.playback_steps;
            live.temporal_clip = renderer.config.temporal_clip;
        }
        renderer.spec = CaptureSpec::from_scene(renderer.config.clone()).resolve()?;
        let result = renderer.capture(7, 93000, None, None, None)?;
        assert_eq!(result.views.len(), hz as usize + 1);
        Ok(result)
    };
    let slow = capture(10)?;
    let fast = capture(30)?;
    let room = slow.metadata.indoor.as_ref().unwrap();
    assert_eq!(slow.metadata.indoor, fast.metadata.indoor);
    assert_eq!(room.fast_human_motion.as_ref().unwrap().frames, 80);
    assert!(
        room.indoor_motion
            .as_ref()
            .unwrap()
            .mechanisms
            .iter()
            .any(|m| m.rejection.is_none())
    );
    assert!(!slow.metadata.human_instance_ids.is_empty());
    assert_eq!(
        slow.metadata.human_instance_ids,
        fast.metadata.human_instance_ids
    );
    assert_eq!(slow.metadata.object_obbs, fast.metadata.object_obbs);
    assert_eq!(slow.metadata.human_pose_steps.len(), 11);
    assert_eq!(fast.metadata.human_pose_steps.len(), 31);
    assert!(slow.metadata.views[0].time > 0.);
    assert_ne!(
        slow.metadata.views[0].world_from_view,
        slow.metadata.views[10].world_from_view
    );
    for i in 0..=10 {
        let j = 3 * i;
        let a = &slow.metadata.views[i];
        let b = &fast.metadata.views[j];
        assert_eq!(
            (a.time, a.time_seconds, a.trajectory_progress),
            (b.time, b.time_seconds, b.trajectory_progress)
        );
        assert_eq!(a.world_from_view, b.world_from_view);
        assert_eq!(a.calibration, b.calibration);
        assert_eq!(
            slow.metadata.human_pose_steps[i],
            fast.metadata.human_pose_steps[j]
        );
        equal_plane(
            values(slow.views[i].color.clone().unwrap()),
            values(fast.views[j].color.clone().unwrap()),
            "same wall-clock exposure",
        );
    }
    // Mean over exposure intervals of the furthest moving joint in the room.
    // A held 20 Hz source pose would repeat at intermediate 30 Hz exposures.
    let displacement = |sample: &GpuSample, hz: u32| {
        let mut total = 0.;
        for (i, pair) in sample.metadata.human_pose_steps.windows(2).enumerate() {
            let dt = sample.metadata.views[i + 1].time_seconds.unwrap()
                - sample.metadata.views[i].time_seconds.unwrap();
            assert!((dt - 1. / hz as f32).abs() < 5e-6);
            let step = pair[0]
                .iter()
                .zip(&pair[1])
                .flat_map(|(a, b)| a.bone_positions.iter().zip(&b.bone_positions))
                .map(|(&a, &b)| Vec3::from(a).distance(Vec3::from(b)))
                .fold(0., f32::max);
            assert!(step > 1e-5, "repeated pose at {hz} Hz exposure {i}");
            total += step;
        }
        total / hz as f32
    };
    let low = displacement(&slow, 10);
    let high = displacement(&fast, 30);
    assert!(
        (1.5..3.1).contains(&(low / high)),
        "per-frame joint travel {low}, {high}"
    );
    let camera_step = |sample: &GpuSample| {
        let views = &sample.metadata.views;
        let travel: f32 = views
            .windows(2)
            .map(|pair| {
                let center = |v: &bevy_zeroverse::sample::View| {
                    Vec4::from_array(v.world_from_view[3]).truncate()
                };
                center(&pair[0]).distance(center(&pair[1]))
            })
            .sum();
        travel / (views.len() - 1) as f32
    };
    let (low_camera, high_camera) = (camera_step(&slow), camera_step(&fast));
    assert!(high_camera > 0. && (2.8..3.01).contains(&(low_camera / high_camera)));
    eprintln!(
        "room 93000, 11 common RGB/pose exposures, mean largest joint step {low:.5} m at 10 Hz and {high:.5} m at 30 Hz, camera steps {low_camera:.5} m and {high_camera:.5} m"
    );
    Ok(())
}

#[test]
#[ignore = "renders a moving room on Vulkan, including software Vulkan"]
fn temporal_clip_matches_archives_and_direct_exposures() -> Result<()> {
    setup_test_assets();
    channels::init_channels();
    const ROOM: u64 = 84001;
    const KEY: ClipKey = ClipKey {
        dataset_seed: 42,
        sequence: 7,
    };
    const N: usize = 3;
    let rows = vec![vec![0], vec![1], vec![0, 1]];
    let clip = bevy_zeroverse::app::parse_temporal_clip(r#"{"interval_ms":{"uniform":[900,900]}}"#)
        .unwrap();
    let config = BevyZeroverseConfig {
        indoor_seed: Some(KEY.dataset_seed),
        indoor_layout: procedural_indoor::layout::IndoorLayout::Conference,
        indoor_density: 0.65, indoor_human_density: 0.,
        indoor_quality: procedural_indoor::IndoorQuality::Portable,
        // Both archives preserve raw linear floats in this mode, including highlights.
        tonemapping: bevy_zeroverse::render::color::RgbTonemapping::Linear,
        indoor_motion: Some("{}".into()),
        indoor_appearance: Some(r#"{"sensor":{"probability":1,"blur":0,"smudge":0,"flare":0,"noise":0.4}}"#.into()),
        indoor_camera: Some(r#"{"duration_seconds":4,"motion_fraction":1,"lenses":{"probability":0.5,"circular_probability":1,"elliptical_probability":0},"formats":{"mode":"per_camera","extents":[{"width":96,"height":64},{"width":80,"height":80}]}}"#.into()),
        num_cameras: 2, width: 96., height: 64., ssaa_factor: 1,
        playback_steps: N as u32, temporal_clip: Some(clip), playback_mode: PlaybackMode::Smoothstep,
        render_modes: vec![RenderMode::Color],
        ..GenConfig::indoor("", 1).scene_config()
    };
    let spec = CaptureSpec::from_scene(config.clone()).resolve()?;
    let mut renderer = Renderer::configured(
        spec.clone(),
        CaptureRuntimeOptions::default(),
        Transport::Wgpu,
    )?;
    let gpu = renderer.capture(KEY.sequence, ROOM, Some(rows.clone()), None, None)?;
    let timing = renderer.last_capture_timings.as_ref().unwrap();
    assert_eq!(timing.views, 2 * N);
    assert_eq!(timing.geometry_uploads, 0);
    let draws = renderer
        .app
        .world()
        .resource::<bevy::diagnostic::DiagnosticsStore>()
        .get(&bevy::diagnostic::DiagnosticPath::const_new(
            "capture/work/camera_driver_frames",
        ))
        .and_then(|counter| counter.value());
    assert_eq!(
        draws,
        Some(N as f64),
        "one qualified optical draw per exposure"
    );
    assert_eq!(
        timing.captured_storage_bytes,
        N as u64 * (96 * 64 + 80 * 80) * 16
    );
    assert_eq!(
        renderer
            .app
            .world()
            .resource::<bevy_zeroverse::sample::CaptureProgress>()
            .completed_requests,
        N as u64
    );
    assert!(gpu.metadata.views.iter().all(|v| v.color.is_empty()));
    let sampler = SamplerState::for_sample(&config, Some(rows.clone()), KEY).unwrap();
    let cpu = cpu_capture_with(&mut renderer, ROOM, sampler);
    let directory = tempfile::tempdir()?;
    let archive_path = chunk::save_chunk_with_codec(
        std::slice::from_ref(&cpu),
        directory.path(),
        0,
        Compression::None,
        96,
        64,
        false,
        chunk::ColorCodec::Raw,
    )?;
    let archive = chunk::load_chunk(archive_path)?.pop().unwrap();
    let fs_path = crate::fs::save_sample_to_fs_with_codec(
        &cpu,
        directory.path(),
        0,
        96,
        64,
        false,
        chunk::ColorCodec::Raw,
    )?;
    let fs = crate::fs::load_sample_dir(fs_path)?;
    let room = archive.indoor.as_ref().unwrap();
    assert_eq!(room.cameras, gpu.metadata.indoor.as_ref().unwrap().cameras);
    assert!(
        archive.views[0]
            .calibration
            .as_ref()
            .unwrap()
            .fisheye
            .is_none()
    );
    let fisheye = archive.views[1].calibration.as_ref().unwrap();
    assert!(fisheye.fisheye.is_some() && !fisheye.in_image([0., 0.]));
    let receipt = |sample: &bevy_zeroverse::sample::Sample, name: &str| {
        sample.indoor_render_metadata.as_ref().unwrap()[name].clone()
    };
    for sample in [&archive, &fs] {
        assert_eq!(sample.color_encoding, cpu.color_encoding);
        assert_eq!(
            receipt(sample, "temporal_clip"),
            receipt(&gpu.metadata, "temporal_clip")
        );
        assert_eq!(
            receipt(sample, "rgb_artifacts"),
            receipt(&gpu.metadata, "rgb_artifacts")
        );
    }
    assert_eq!(
        receipt(&archive, "rgb_artifacts")["eligible_cameras_by_timestep"],
        serde_json::json!(rows)
    );
    assert_eq!(receipt(&archive, "temporal_clip")["sequence"], KEY.sequence);
    assert_eq!(
        receipt(&archive, "temporal_clip")["logical_camera_ids"],
        serde_json::json!([0, 1])
    );
    let times = clip
        .sample(KEY, N as u32, 4.)
        .unwrap()
        .positions()
        .collect::<Vec<_>>();
    assert!(times[0] > 0. && times[N - 1] < 1.);
    assert_ne!(
        archive.views[0].world_from_view,
        archive.views[2 * (N - 1)].world_from_view
    );
    let mut direct_obbs = Vec::new();
    renderer
        .app
        .world_mut()
        .resource_mut::<BevyZeroverseConfig>()
        .playback_steps = 1;
    for (step, (&t, eligible)) in times.iter().zip(&rows).enumerate() {
        let position = PlaybackMode::Smoothstep.map_progress(t);
        // Seek independently to the reported instant, without evaluating a clip or visiting its prefix.
        let direct = cpu_capture_with(
            &mut renderer,
            ROOM,
            SamplerState {
                start_progress: gpu.metadata.views[step * 2].time,
                timesteps: vec![],
                render_modes: vec![RenderMode::Color],
                rgb_artifact_eligible_cameras_by_timestep: Some(vec![eligible.clone()]),
                ..SamplerState::default()
            },
        );
        direct_obbs.push(direct.object_obbs.clone());
        for (id, oracle) in direct.views.iter().enumerate() {
            let index = step * 2 + id;
            let v = &gpu.metadata.views[index];
            for other in [&archive.views[index], &fs.views[index], oracle, v] {
                assert_eq!(other.time, t);
                assert_eq!(other.time_seconds, Some(4. * t));
                assert_eq!(other.trajectory_progress, Some(position));
                assert_eq!(other.calibration, v.calibration);
                assert_eq!(other.world_from_view, v.world_from_view);
            }
            let expected_pose = room.cameras[id].transform_at(position).to_matrix();
            assert!(expected_pose.abs_diff_eq(Mat4::from_cols_array_2d(&v.world_from_view), 2e-5));
            let extent = room.cameras[id].output_extent.unwrap();
            let tensor = gpu.views[index].color.clone().unwrap();
            assert_eq!(
                tensor.dims(),
                [extent.height as usize, extent.width as usize, 4]
            );
            assert!(
                oracle.color == cpu.views[index].color,
                "direct RGB differs at step {step}, camera {id}"
            );
            for stored in [&archive.views[index], &fs.views[index]] {
                assert_eq!(stored.color.len(), oracle.color.len());
                assert!(
                    stored
                        .color
                        .as_chunks::<16>()
                        .0
                        .iter()
                        .zip(oracle.color.as_chunks::<16>().0)
                        .all(|(a, b)| a[..12] == b[..12]),
                    "stored RGB differs at step {step}, camera {id}"
                );
            }
            equal_plane(
                values(tensor),
                floats(&oracle.color),
                "RGB tensor vs independent direct exposure",
            );
        }
    }
    let moving = &room.indoor_motion.as_ref().unwrap().mechanisms;
    let object_travel = direct_obbs[0]
        .iter()
        .zip(&direct_obbs[N - 1])
        .filter(|(a, b)| {
            a.instance_id == b.instance_id
                && a.instance_id.is_some_and(|id| {
                    moving
                        .iter()
                        .any(|m| m.object_id == Some(id as usize) && m.rejection.is_none())
                })
        })
        .map(|(a, b)| Vec3::from(a.center).distance(Vec3::from(b.center)))
        .fold(0., f32::max);
    assert!(
        object_travel > 0.01,
        "no measured object motion in the test clip"
    );
    assert!(
        gpu.metadata.object_obbs == direct_obbs[N - 1],
        "clip and independent final exposure disagree on object bounds"
    );
    let exact =
        bevy_zeroverse::app::parse_temporal_clip(r#"{"interval_ms":{"uniform":[2000,2000]}}"#)
            .unwrap();
    renderer.config.temporal_clip = Some(exact);
    {
        let mut args = renderer
            .app
            .world_mut()
            .resource_mut::<BevyZeroverseConfig>();
        args.temporal_clip = Some(exact);
        args.playback_steps = N as u32;
    }
    renderer.spec = CaptureSpec::from_scene(renderer.config.clone()).resolve()?;
    let gpu_exact = renderer.capture(KEY.sequence, ROOM, None, None, None)?;
    let sampler = SamplerState::for_sample(&renderer.config, None, KEY).unwrap();
    let cpu_exact = cpu_capture_with(&mut renderer, ROOM, sampler);
    for (step, t) in [0., 0.5, 1.].into_iter().enumerate() {
        for id in 0..2 {
            let i = 2 * step + id;
            let v = &gpu_exact.metadata.views[i];
            assert_eq!(v.time, t);
            assert_eq!(v.time_seconds, Some(4. * t));
            assert_eq!(v.world_from_view, cpu_exact.views[i].world_from_view);
            equal_plane(
                values(gpu_exact.views[i].color.clone().unwrap()),
                floats(&cpu_exact.views[i].color),
                "exact-fit RGB",
            );
        }
    }
    eprintln!(
        "room {ROOM}, clip {KEY:?}, normalized exposures {times:?}, maximum object translation {object_travel:.3} m, mixed native extents, 6 RGB planes"
    );
    Ok(())
}
