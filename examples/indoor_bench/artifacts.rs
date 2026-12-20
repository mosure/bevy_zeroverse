//! Benchmark qualification and optional lossless diagnostic dumps.
use super::Args;
use anyhow::{ensure, Context, Result};
use bevy_zeroverse::{
    sample::Sample,
    scene::procedural_indoor::validation::{
        validate_annotations_with_precision, AnnotationAlignment,
    },
};
use std::{fs, path::Path};

/// A complete stream can still fail during teardown. Keep diagnostic data
/// available without publishing a successful benchmark before that point.
pub(super) fn finish(directory: &Path, summary: &str, release: impl FnOnce()) -> Result<()> {
    use std::io::Write;
    let pending = directory.join("summary.json.pending");
    fs::File::create_new(&pending)?.write_all(summary.as_bytes())?;
    release();
    fs::rename(pending, directory.join("summary.json"))?;
    Ok(())
}

impl Args {
    pub(super) fn annotation_stride(&self) -> Option<usize> {
        (!self.rgb_only).then_some(if self.save_samples || self.validate_all {
            1
        } else {
            16
        })
    }
}

pub(super) fn qualify(
    args: &Args,
    seed: u64,
    index: usize,
    sample: &Sample,
) -> Result<Vec<AnnotationAlignment>> {
    let reports = check(args, seed, index, sample)
        .inspect_err(|_| {
            if args.save_on_error || args.save_samples {
                let directory = args
                    .output
                    .join(format!("failed_{index:06}_seed_{seed:06}"));
                if let Err(error) = save(&directory, sample) {
                    eprintln!(
                        "Failed to save diagnostics to {}: {error:#}",
                        directory.display()
                    );
                }
            }
        })
        .with_context(|| format!("capture {index}, seed {seed}"))?;
    if args.save_samples {
        let directory = if args.fixed_scene && index > 0 {
            format!("seed_{seed:06}_capture_{index:06}")
        } else {
            format!("seed_{seed:06}")
        };
        save(&args.output.join(directory), sample)?;
    }
    Ok(reports)
}

fn check(
    args: &Args,
    seed: u64,
    index: usize,
    sample: &Sample,
) -> Result<Vec<AnnotationAlignment>> {
    let manifest = sample
        .indoor
        .as_ref()
        .filter(|m| m.seed == seed)
        .context("stale scene")?;
    ensure!(
        manifest.cameras.len() == args.cameras
            && sample.views.len() == args.cameras * args.steps as usize,
        "incomplete views"
    );
    let mut reports = Vec::new();
    let check_alignment = args
        .annotation_stride()
        .is_some_and(|stride| index.is_multiple_of(stride));
    for (view_index, view) in sample.views.iter().enumerate() {
        // Samples are timestep-major. Packed planes use the calibrated width,
        // even when GPU rows were padded for an odd-width native camera.
        let [width, height] = manifest.cameras[view_index % args.cameras]
            .output_extent
            .map_or([args.width, args.height], |extent| extent.size());
        ensure!(
            view.calibration
                .as_ref()
                .is_some_and(|c| c.image_size == [width, height]),
            "calibration and manifest differ in view {view_index}"
        );
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(16))
            .context("camera byte count overflow")?;
        ensure!(
            view.color.len() == expected && view.color.iter().any(|&b| b != 0),
            "invalid RGB plane in view {view_index}"
        );
        ensure!(
            !args.co_visibility || view.co_visibility.len() == expected,
            "incomplete co-visibility in view {view_index}"
        );
        ensure!(
            !args.flow
                || (view.optical_flow.len() == expected && view.motion_vectors.len() == expected),
            "incomplete forward flow in view {view_index}"
        );
        if !args.rgb_only {
            ensure!(
                [&view.depth, &view.position, &view.normal, &view.semantic]
                    .iter()
                    .all(|p| p.len() == expected),
                "incomplete annotations in view {view_index}"
            );
            if check_alignment {
                reports.push(
                    validate_annotations_with_precision(
                        view,
                        sample.aabb,
                        width,
                        height,
                        sample.annotation_precision,
                    )
                    .map_err(anyhow::Error::msg)
                    .with_context(|| format!("view {view_index} at t={}", view.time))?,
                );
            }
        }
    }

    Ok(reports)
}

fn save(directory: &Path, sample: &Sample) -> Result<()> {
    fs::create_dir_all(directory)?;
    fs::write(
        directory.join("manifest.json"),
        serde_json::to_vec_pretty(&sample.indoor)?,
    )?;
    fs::write(
        directory.join("sample.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "camera_sensor":sample.indoor_render_metadata.as_ref().and_then(|m| m.get("camera_sensor")),
            "aabb":sample.aabb,"obbs":sample.object_obbs,"human_poses":sample.human_pose_steps,
            "human_ids":sample.human_instance_ids,"camera_qualification":sample.indoor_render_metadata.as_ref().and_then(|m| m.get("camera_qualification")),
            "views":sample.views.iter().map(|v| serde_json::json!({"world_from_view":v.world_from_view,"calibration":v.calibration,"time":v.time})).collect::<Vec<_>>()
        }))?,
    )?;
    for (index, view) in sample.views.iter().enumerate() {
        for (name, mode) in bevy_zeroverse::sample::View::RASTER_MODES {
            let plane = view.raster(&mode);
            if !plane.is_empty() {
                fs::write(
                    directory.join(format!("view_{index:02}_{name}.rgba32f")),
                    plane,
                )?;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn geometry_coverage_tracks_the_requested_workload() {
        let stride = |args: &[&str]| Args::try_parse_from(args).unwrap().annotation_stride();
        assert_eq!(stride(&["bench"]), Some(16));
        assert_eq!(stride(&["bench", "--save-on-error"]), Some(16));
        assert_eq!(stride(&["bench", "--save-samples"]), Some(1));
        assert_eq!(stride(&["bench", "--validate-all"]), Some(1));
        assert_eq!(stride(&["bench", "--rgb-only", "--save-samples"]), None);
        assert!(Args::try_parse_from(["bench", "--rgb-only", "--validate-all"]).is_err());
    }

    #[test]
    fn native_formats_follow_logical_camera_order_across_steps() {
        use bevy_zeroverse::{
            calibration::CameraCalibration,
            sample::View,
            scene::procedural_indoor::layout::{IndoorLayout, IndoorManifest},
        };
        use bevy_zeroverse_capture::formats::CameraExtent;

        let args = Args::try_parse_from([
            "bench",
            "--rgb-only",
            "--flow",
            "--cameras",
            "2",
            "--steps",
            "2",
        ])
        .unwrap();
        let mut manifest = IndoorManifest::generate(228, IndoorLayout::Mixed, 0.65, 2).unwrap();
        let mut views = Vec::new();
        for (camera, [width, height]) in manifest.cameras.iter_mut().zip([[97, 64], [64, 97]]) {
            camera.output_extent = Some(CameraExtent { width, height });
            let plane = vec![1; (width * height * 16) as usize];
            views.push(View {
                calibration: Some(
                    CameraCalibration::centered_pinhole(
                        width,
                        height,
                        1.,
                        width as f32 / height as f32,
                    )
                    .unwrap(),
                ),
                color: plane.clone(),
                optical_flow: plane.clone(),
                motion_vectors: plane,
                ..Default::default()
            });
        }
        views.extend_from_within(..);
        let mut sample = Sample {
            indoor: Some(manifest),
            views,
            ..Default::default()
        };
        check(&args, 228, 0, &sample).unwrap();
        // Swapping equally sized buffers must still fail the calibration check.
        sample.views.swap(2, 3);
        assert!(check(&args, 228, 0, &sample).is_err());
        sample.views.swap(2, 3);
        sample.views[3].motion_vectors.pop();
        assert!(check(&args, 228, 0, &sample).is_err());
    }

    #[test]
    fn summary_is_only_published_after_successful_renderer_teardown() {
        let out = tempfile::tempdir().unwrap();
        let pending = out.path().join("summary.json.pending");
        let finished = out.path().join("summary.json");
        let inspect = || {
            assert_eq!(fs::read_to_string(&pending).unwrap(), "{}");
            assert!(!finished.exists());
        };
        let failure = std::panic::catch_unwind(|| {
            finish(out.path(), "{}", || panic!("renderer failed")).unwrap()
        });
        assert!(failure.is_err());
        inspect();
        assert!(finish(out.path(), "replacement", || {}).is_err());
        fs::remove_file(&pending).unwrap();
        finish(out.path(), "{}", inspect).unwrap();
        assert!(!pending.exists());
        assert_eq!(fs::read_to_string(&finished).unwrap(), "{}");
    }

    #[test]
    fn diagnostic_dump_keeps_bad_captures_separate_and_still_fails() {
        let out = tempfile::tempdir().unwrap();
        let mut args = Args::try_parse_from(["bench", "--save-on-error"]).unwrap();
        args.output = out.path().to_path_buf();
        let sample = Sample {
            views: vec![bevy_zeroverse::sample::View {
                color: vec![1, 2, 3],
                ..Default::default()
            }],
            ..Default::default()
        };
        let error = qualify(&args, 2560, 2160, &sample).unwrap_err();
        assert!(format!("{error:#}").contains("capture 2160, seed 2560: stale scene"));
        assert!(!args.output.join("seed_002560").exists());
        let failed = args.output.join("failed_002160_seed_002560");
        assert_eq!(
            fs::read(failed.join("view_00_color.rgba32f")).unwrap(),
            [1, 2, 3]
        );
        assert!(failed.join("sample.json").is_file());
        args.save_on_error = false;
        assert!(qualify(&args, 2561, 2161, &sample).is_err());
        assert_eq!(fs::read_dir(&args.output).unwrap().count(), 1);
    }
}
