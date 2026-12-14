use super::*;
use crate::generator::admission::CaptureRequest;

#[test]
fn selection_is_canonical_rgb_only_and_part_of_identity() -> Result<()> {
    let mut config = crate::generator::GenConfig::indoor("", 1).scene_config();
    config.num_cameras = 3;
    config.playback_steps = 2;
    let geometry = CaptureSpec::from_scene(config.clone()).resolve()?;
    config.render_modes = vec![RenderMode::Color];
    let spec = CaptureSpec::from_scene(config).resolve()?;
    let mut request = CaptureRequest::new(2, 42);
    request.output_cameras_by_timestep = Some(vec![vec![2, 1, 0]; 2]);
    assert!(spec.prepare_request(&mut request)?.is_none());
    assert_eq!(request, CaptureRequest::new(2, 42));
    request.output_cameras_by_timestep = Some(vec![vec![2, 0], vec![1]]);
    assert!(geometry.prepare_request(&mut request).is_err());
    let raw = request.clone();
    let planned = spec.plan_requests(std::slice::from_ref(&raw))?;
    let outputs = spec.prepare_or_reuse(&mut request, &planned)?.unwrap();
    assert_eq!(
        request.output_cameras_by_timestep,
        Some(vec![vec![0, 2], vec![1]])
    );
    let mut stale = request.clone();
    stale.output_cameras_by_timestep = Some(vec![vec![0, 1], vec![2]]);
    assert_ne!(stale, request);
    let reused = spec.prepare_or_reuse(&mut request, &planned)?.unwrap();
    assert!(Arc::ptr_eq(&outputs, &reused));
    let old = spec.prepare_or_reuse(&mut stale, &planned)?.unwrap();
    assert!(!Arc::ptr_eq(&old, &outputs));
    let mut invalid = raw;
    invalid.output_cameras_by_timestep = Some(vec![vec![0, 0]; 2]);
    assert!(spec.prepare_or_reuse(&mut invalid, &planned).is_err());
    let mut sample = bevy_zeroverse::sample::Sample::default();
    assert!(verify_output_receipt(&sample, Some(&outputs)).is_err());
    let rows = outputs.rows();
    sample.indoor_render_metadata = Some(serde_json::json!({
        "output_cameras_by_timestep":rows,
        "output_cameras_sha256":bevy_zeroverse_capture::provenance::sha(&serde_json::to_vec(&rows)?),
    }));
    verify_output_receipt(&sample, Some(&outputs))?;
    assert!(verify_output_receipt(&sample, Some(&old)).is_err());
    assert!(verify_output_receipt(&sample, None).is_err());
    Ok(())
}

#[test]
#[ignore = "renders a cold mixed rig and warm subsets on the same Vulkan device"]
fn selective_rgb_replays_dense_metadata_and_pixels() -> Result<()> {
    setup_test_assets();
    let config = BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_seed: Some(70),
        indoor_density: 0.25,
        indoor_human_density: 0.,
        indoor_quality: procedural_indoor::IndoorQuality::Portable,
        indoor_camera: Some(
            r#"{"lenses":{"probability":0.6,"circular_probability":1,"elliptical_probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":1,"noise":1}}"#.into()),
        indoor_motion: Some("{}".into()),
        num_cameras: 8,
        width: 64.,
        height: 64.,
        playback_steps: 3,
        playback_step: 0.25,
        ssaa_factor: 2,
        render_modes: vec![RenderMode::Color],
        ..default()
    };
    let spec = CaptureSpec::from_scene(config).resolve()?;
    let mut session = GpuCaptureBuilder::new(spec).build_session()?;
    let mut request = CaptureRequest::new(0, 70);
    request.rgb_artifact_eligible_cameras_by_timestep =
        Some(vec![vec![0, 2, 5, 7], vec![1, 3, 4, 6], vec![0, 1, 6, 7]]);
    request.output_cameras_by_timestep = Some(vec![vec![]; 3]);
    assert!(session.try_submit(request.clone()).is_err());
    assert_eq!(session.outstanding_rooms(), 0);
    request.output_cameras_by_timestep = None;
    assert!(session.try_submit(request.clone())?);
    let full = session
        .receive_timeout(Duration::from_secs(150))?
        .context("full capture")?;
    let full_work = full.timings.unwrap().render_work;
    let reference = full.result?;
    assert_eq!(reference.views.len(), 24);
    assert!(full_work.lens_resolves > 0 && full_work.lens_resolves < 24);
    let requests: Vec<_> = [
        vec![vec![5, 0], vec![1, 3], vec![5, 0]],
        vec![vec![6]; 3],
        vec![vec![2], vec![7, 0], vec![1]],
    ]
    .into_iter()
    .enumerate()
    .map(|(i, rows)| CaptureRequest {
        sequence: i + 1,
        output_cameras_by_timestep: Some(rows),
        ..request.clone()
    })
    .collect();
    session.plan_requests(&requests)?;
    for mut req in requests {
        assert!(session.try_submit(req.clone())?);
        let done = session
            .receive_timeout(Duration::from_secs(150))?
            .context("selected capture")?;
        let rows = req.output_cameras_by_timestep.as_mut().unwrap();
        for r in rows.iter_mut() {
            r.sort_unstable();
        }
        let times = done.timings.unwrap();
        let sample = done.result?;
        assert_eq!(sample.metadata.views, reference.metadata.views);
        let selected: Vec<_> = rows
            .iter()
            .enumerate()
            .flat_map(|(t, row)| row.iter().map(move |&c| (t, c)))
            .collect();
        assert_eq!(done.request, req);
        assert_eq!(sample.views.len(), selected.len());
        assert_eq!(times.render_work.camera_frames, 3);
        assert!(times.render_work.physical_views < full_work.physical_views);
        assert_eq!(times.render_work.rgb_resolves, selected.len() as u64);
        for ((t, c), view) in selected.into_iter().zip(&sample.views) {
            assert_eq!((view.timestep, view.camera), (t, c));
            let oracle = &reference.views[t * 8 + c];
            equal_plane(
                values(view.color.clone().unwrap()),
                values(oracle.color.clone().unwrap()),
                "sparse projection",
            );
        }
    }
    assert!(session.shutdown(Duration::from_secs(10)));
    Ok(())
}
