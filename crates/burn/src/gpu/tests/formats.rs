//! Software-Vulkan compatible integration fixture. Only the test reads device pixels.
use super::*;
use crate::{
    chunk::{self, ColorCodec},
    compression::Compression,
};
use bevy_zeroverse_capture::formats::WeightedFormat;
use procedural_indoor::cameras::CameraSettings;

fn depth_targets(renderer: &mut Renderer) -> Vec<AssetId<Image>> {
    let world = renderer.app.world_mut();
    let mut query = world.query::<(
        &bevy_zeroverse::camera::CaptureCameraIndex,
        &bevy_zeroverse::render::ground_truth::GroundTruthCamera,
    )>();
    let mut ids: Vec<_> = query
        .iter(world)
        .map(|(slot, gt)| (slot.0, gt.world_depth.id()))
        .collect();
    ids.sort_by_key(|(slot, _)| *slot);
    ids.into_iter().map(|(_, id)| id).collect()
}

#[test]
#[ignore = "full native mixed-sensor capture; requires a Vulkan adapter"]
fn native_camera_formats_archive_and_device_replay() -> Result<()> {
    setup_test_assets();
    channels::init_channels();
    let bank = [
        CameraExtent {
            width: 512,
            height: 384,
        },
        CameraExtent {
            width: 384,
            height: 512,
        },
        CameraExtent {
            width: 256,
            height: 256,
        },
    ];
    let formats = CameraFormatPolicy::Weighted {
        choices: bank
            .iter()
            .chain([&CameraExtent {
                width: 512,
                height: 512,
            }])
            .map(|e| WeightedFormat {
                width: e.width,
                height: e.height,
                weight: 1,
            })
            .collect(),
    };
    let mut settings = CameraSettings::independent();
    settings.ceiling_mount = None;
    settings.motion_fraction = 0.;
    settings.lenses = serde_json::from_str(
        r#"{"probability":0.5,"circular_probability":1,"elliptical_probability":0}"#,
    )?;
    settings.formats = Some(formats.clone());
    let lenses = settings.lenses.as_ref().unwrap();
    let seed = (0..30000)
        .find(|&seed| {
            formats.resolve(seed, 3).unwrap() == bank
                && lenses.sample(seed, 0).is_none()
                && lenses.sample(seed, 1).is_some()
        })
        .unwrap();
    let config = BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_seed: Some(seed),
        indoor_camera: Some(serde_json::to_string(&settings)?),
        indoor_density: 0.4,
        indoor_human_density: 0.,
        indoor_quality: procedural_indoor::IndoorQuality::Portable,
        num_cameras: 3,
        width: 512.,
        height: 512.,
        ssaa_factor: 1,
        tonemapping: bevy_zeroverse::render::color::RgbTonemapping::Linear,
        playback_steps: 2,
        playback_step: 0.3,
        render_modes: vec![
            RenderMode::Color,
            RenderMode::Depth,
            RenderMode::CoVisibility,
        ],
        z_depth: true,
        depth_format: DepthFormat::Linear,
        ..default()
    };
    let spec = CaptureSpec::from_scene(config)
        .color_output(ColorOutput::TonemappedLinearRgbaF32)
        .resolve()?;
    let mut renderer = Renderer::configured(
        spec.clone(),
        CaptureRuntimeOptions::default(),
        Transport::Wgpu,
    )?;
    let start = Instant::now();
    let gpu = renderer.sample_seed(seed)?;
    let elapsed = start.elapsed();
    let receipt = &gpu.metadata.indoor_render_metadata.as_ref().unwrap()["camera_formats"];
    assert_eq!(receipt["extents_by_camera"], serde_json::to_value(bank)?);
    assert_eq!(receipt["native_pixels_per_timestep"], 458752);
    assert_eq!(
        receipt["rgba32f_bytes_per_row_by_camera"],
        serde_json::json!([8192, 6144, 4096])
    );
    use crate::generator::admission::{CaptureControl, CaptureEvent, CaptureRequest};
    let (send, receive) = std::sync::mpsc::channel();
    let control = Arc::new(CaptureControl::with_observer(move |event| {
        send.send(event).unwrap()
    }));
    control.start()?;
    control.grant_through(1);
    let mut permit = control.acquire(CaptureRequest::new(0, seed))?.unwrap();
    permit.captured(elapsed, None, &gpu.metadata);
    permit.delivered();
    assert_eq!(
        receive
            .try_iter()
            .find_map(|event| match event {
                CaptureEvent::Completed {
                    resolved_camera_extents,
                    ..
                } => resolved_camera_extents,
                _ => None,
            })
            .as_deref(),
        Some(bank.as_slice())
    );
    assert_eq!(
        renderer
            .last_capture_timings
            .as_ref()
            .unwrap()
            .captured_storage_bytes,
        2 * 3 * bank.iter().map(|e| e.plane_bytes()).sum::<u64>()
    );
    assert!(gpu.stack(Plane::Color).is_err());
    let cpu = cpu_capture(&mut renderer, seed);
    let temp = tempfile::tempdir()?;
    let file = chunk::save_chunk_with_codec(
        std::slice::from_ref(&cpu),
        temp.path(),
        0,
        Compression::None,
        512,
        512,
        false,
        ColorCodec::Raw,
    )?;
    let mut samples = chunk::load_chunk(file)?;
    let archive = samples.pop().unwrap();
    let directory = crate::fs::save_sample_to_fs_with_codec(
        &cpu,
        temp.path(),
        0,
        512,
        512,
        false,
        ColorCodec::Raw,
    )?;
    let fs = crate::fs::load_sample_dir(directory)?;
    let mut maximum = 0f32;
    for (i, (device, view)) in gpu.views.iter().zip(&archive.views).enumerate() {
        let e = bank[i % 3];
        let cal = view.calibration.as_ref().unwrap();
        assert_eq!(cal.image_size, e.size());
        assert_eq!(Some(cal), gpu.metadata.views[i].calibration.as_ref());
        assert_eq!(Some(cal), fs.views[i].calibration.as_ref());
        assert_eq!(gpu.metadata.views[i].world_from_view, view.world_from_view);
        assert_eq!(view.color, fs.views[i].color);
        assert_eq!(view.co_visibility, fs.views[i].co_visibility);
        assert_eq!(
            device.color.as_ref().unwrap().dims(),
            [e.height as usize, e.width as usize, 4]
        );
        let p = [cal.k[0][2] + 3., cal.k[1][2] + 5.];
        let projected = cal.project(cal.unproject(p, 2.).unwrap()).unwrap();
        assert!((projected[0] - p[0]).abs() < 1e-3 && (projected[1] - p[1]).abs() < 1e-3);
        if i % 3 == 1 {
            assert!(cal.fisheye.is_some() && !cal.in_image([0., 0.]) && cal.in_image(p));
            assert!((cal.k[0][0] - cal.k[1][1]).abs() < 1e-4);
        }
        if i % 3 == 0 {
            assert!(cal.fisheye.is_none());
        }
        let rgba = floats(&view.color);
        for (p, q) in values(device.color.clone().unwrap())
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rgba.as_chunks::<4>().0)
        {
            for c in 0..3 {
                maximum = maximum.max((p[c] - q[c]).abs());
            }
        }
        equal_plane(
            values(device.co_visibility.clone().unwrap()),
            floats(&view.co_visibility),
            "native co-visibility",
        );
        let world = values(device.world_depth.clone().unwrap());
        let view_from_world = Mat4::from_cols_array_2d(&view.world_from_view).inverse();
        let mut landmarks = 0;
        for y in (8..e.height - 8).step_by(31) {
            for x in (8..e.width - 8).step_by(31) {
                let index = ((y * e.width + x) * 4) as usize;
                if world[index + 3] <= 0. {
                    continue;
                }
                let point = Vec3::from_slice(&world[index..index + 3]);
                let pixel = cal
                    .project(view_from_world.transform_point3(point).to_array())
                    .context("visible landmark outside calibrated projection")?;
                let center = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                assert!(
                    center.distance(Vec2::from_array(pixel)) < 0.6,
                    "camera {i}, {center:?} vs {pixel:?}"
                );
                landmarks += 1;
            }
        }
        assert!(
            landmarks >= 8,
            "few valid projected landmarks in camera {i}"
        );
        let depth: Vec<_> = floats(&view.depth)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| p[0])
            .collect();
        equal_plane(values(device.depth().unwrap()), depth, "native depth");
    }
    assert_eq!(maximum, 0., "lossless linear RGB differs");
    let previous_targets = depth_targets(&mut renderer);
    let next = vec![bank[1], bank[2], bank[0]];
    let changed = renderer.capture(0, seed + 1, None, Some(next.clone()), None)?;
    assert!(
        changed
            .metadata
            .views
            .iter()
            .enumerate()
            .all(|(i, v)| v.image_size([0, 0]) == next[i % 3].size())
    );
    let next_targets = depth_targets(&mut renderer);
    assert_eq!(
        next_targets,
        [
            previous_targets[1],
            previous_targets[2],
            previous_targets[0]
        ],
        "retired attachments should follow compatible formats"
    );
    let full = vec![
        CameraExtent {
            width: 512,
            height: 512
        };
        3
    ];
    // Fence the submitted Bevy queue for timing. This is a test-only wait,
    // with no pixel download or extra render in the measured section.
    let device = renderer.app.world().resource::<RenderDevice>().clone();
    let fence = || {
        device.poll(burn::cubecl::wgpu::wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(Duration::from_secs(60)),
        })
    };
    fence()?;
    let mut native_seconds = Vec::new();
    let mut uniform_seconds = Vec::new();
    for uniform in [true, false, false, true] {
        let start = Instant::now();
        let sampled = renderer.capture(0, seed, None, uniform.then(|| full.clone()), None)?;
        fence()?;
        let seconds = start.elapsed().as_secs_f64();
        assert_eq!(sampled.views.len(), 6);
        let live_targets: std::collections::HashSet<_> =
            depth_targets(&mut renderer).into_iter().collect();
        assert_eq!(live_targets.len(), 3, "live cameras shared an attachment");
        let pixels = if uniform { 3 * 512 * 512 } else { 458752 };
        assert_eq!(
            renderer
                .last_capture_timings
                .as_ref()
                .unwrap()
                .captured_storage_bytes,
            2 * 3 * pixels * 16
        );
        if uniform {
            uniform_seconds.push(seconds);
        } else {
            native_seconds.push(seconds);
        }
    }
    drop(renderer);
    let mut restarted =
        Renderer::configured(spec, CaptureRuntimeOptions::default(), Transport::Wgpu)?;
    let replay = restarted.sample_seed(seed)?;
    for (a, b) in gpu.metadata.views.iter().zip(&replay.metadata.views) {
        assert_eq!(a.calibration, b.calibration);
        assert_eq!(a.world_from_view, b.world_from_view);
    }
    eprintln!(
        "native camera capture seed={seed} steps=2 pixels_per_step=458752 rgb_max_error={maximum} cold_seconds={:.3} uniform_pixels_per_step=786432 fenced_uniform_seconds={uniform_seconds:.3?} fenced_native_seconds={native_seconds:.3?}",
        elapsed.as_secs_f64()
    );
    Ok(())
}
