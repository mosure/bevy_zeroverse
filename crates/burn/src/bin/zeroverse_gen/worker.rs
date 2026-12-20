//! Forward the resolved capture policy to one headless renderer.
use super::{Cli, ZeroverseSceneType, process_pool::WorkerJob};
use anyhow::Result;
use clap::ValueEnum;
use std::{net::SocketAddr, path::Path, process::Command};

fn value(option: &impl ValueEnum) -> String {
    option
        .to_possible_value()
        .expect("CLI enum variant")
        .get_name()
        .to_owned()
}

pub(super) fn command(
    exe: &Path,
    cli: &Cli,
    worker_idx: usize,
    job: WorkerJob,
    base_seed: u64,
    progress_addr: Option<SocketAddr>,
) -> Result<Command> {
    let mut cmd = Command::new(exe);
    // A slow or disabled TUI must never delay the supervisor's observations.
    let report_ms = if cli.worker_stall_secs > 0 {
        cli.ui_refresh_ms.min(250)
    } else {
        cli.ui_refresh_ms
    };
    // glibc's REP MOVSB path can stall on write-combined Vulkan
    // upload memory. Use streaming copies in owned indoor workers
    // on the qualified platform; preserve any user-supplied policy.
    // An explicitly empty GLIBC_TUNABLES opts into system defaults.
    if cfg!(all(
        target_os = "linux",
        target_env = "gnu",
        target_arch = "x86_64"
    )) && cli.scene_type == ZeroverseSceneType::ProceduralIndoor
        && std::env::var_os("GLIBC_TUNABLES").is_none()
    {
        cmd.env("GLIBC_TUNABLES", "glibc.cpu.x86_non_temporal_threshold=32768:glibc.cpu.x86_rep_movsb_threshold=1073741824");
    }
    if cli.schematic {
        cmd.arg("--schematic")
            .arg("--schematic-camera-gizmo-scale")
            .arg(cli.schematic_camera_gizmo_scale.to_string());
    }
    cmd.arg("--output")
        .arg(&cli.output)
        .arg("--workers")
        .arg("1")
        .arg("--ov-mode")
        .arg(value(&cli.ov_mode))
        .arg("--ov-resolution")
        .arg(cli.ov_resolution.to_string())
        .arg("--ov-max-output")
        .arg(cli.ov_max_output_voxels.to_string())
        .arg("--chunk-size")
        .arg(cli.chunk_size.to_string())
        .arg("--samples")
        .arg(job.samples.to_string())
        .arg("--sample-offset")
        .arg(job.sample_offset.to_string())
        .arg("--chunk-offset")
        .arg(job.chunk_offset.to_string())
        .arg("--playback-step")
        .arg(cli.playback_step.to_string())
        .arg("--playback-steps")
        .arg(cli.playback_steps.to_string())
        .arg("--scene-type")
        .arg(value(&cli.scene_type))
        .arg("--indoor-layout")
        .arg(value(&cli.indoor_layout))
        .arg("--indoor-density")
        .arg(cli.indoor_density.to_string())
        .arg("--indoor-human-density")
        .arg(cli.indoor_human_density.to_string())
        .arg("--indoor-prefetch")
        .arg(cli.indoor_prefetch.to_string())
        .arg("--indoor-prefetch-depth")
        .arg(cli.indoor_prefetch_depth.to_string())
        .arg("--indoor-gi-rays")
        .arg(cli.indoor_gi_rays.to_string())
        .arg("--annotation-glass")
        .arg(value(&cli.annotation_glass))
        .arg("--indoor-quality")
        .arg(value(&cli.indoor_quality))
        .arg("--compression")
        .arg(value(&cli.compression))
        .arg("--color-codec")
        .arg(value(&cli.effective_color_codec()))
        .arg("--output-mode")
        .arg(value(&cli.output_mode))
        .arg("--render-modes");
    for mode in &cli.render_modes {
        cmd.arg(value(mode));
    }
    cmd.arg("--width")
        .arg(cli.width.to_string())
        .arg("--height")
        .arg(cli.height.to_string())
        .arg("--ssaa-factor")
        .arg(cli.ssaa_factor.to_string())
        .arg("--cameras")
        .arg(cli.cameras.to_string())
        .arg("--timeout-secs")
        .arg(cli.timeout_secs.to_string())
        .arg("--ui-refresh-ms")
        .arg(report_ms.to_string())
        .arg("--no-ui")
        .arg("--child-worker")
        .arg("--per-process=true")
        .arg("--worker-id")
        .arg(worker_idx.to_string())
        .arg("--worker-job-id")
        .arg(job.job_id.to_string());

    if let Some(clip) = cli.temporal_clip {
        cmd.arg("--temporal-clip")
            .arg(serde_json::to_string(&clip)?)
            .arg("--playback-mode")
            .arg(value(&cli.playback_mode));
    }
    if let Some(path) = &cli.capture_requests {
        cmd.arg("--capture-requests").arg(path);
    }
    append_rgb_gizmo_args(&mut cmd, &cli.rgb_gizmos);
    cmd.arg("--tonemapping").arg(value(&cli.tonemapping));
    if cli.hdr {
        cmd.arg("--hdr");
    }
    if let Some(camera) = &cli.indoor_camera {
        cmd.arg("--indoor-camera").arg(camera);
    }
    if let Some(clutter) = &cli.indoor_clutter {
        cmd.arg("--indoor-clutter").arg(clutter);
    }
    if let Some(appearance) = &cli.indoor_appearance {
        cmd.arg("--indoor-appearance").arg(appearance);
    }
    if let Some(sensor) = &cli.rgb_sensor {
        cmd.arg("--rgb-sensor").arg(sensor);
    }
    if cli.dynamic_scene {
        cmd.arg("--dynamic-scene");
    }
    if let Some(motion) = &cli.indoor_motion {
        cmd.arg("--indoor-motion").arg(motion);
    }
    if let Some(motion) = &cli.human_motion {
        cmd.arg("--human-motion").arg(motion);
    }
    if cli.rotation_augmentation {
        cmd.arg("--rotation-augmentation");
    }

    if let Some(asset_root) = &cli.asset_root {
        cmd.arg("--asset-root").arg(asset_root);
    }

    if let Some(progress_addr) = progress_addr {
        cmd.arg("--progress-addr").arg(progress_addr.to_string());
    }

    if cli.main_thread_app {
        cmd.arg("--main-thread-app");
    }

    cmd.arg("--seed").arg(base_seed.to_string());

    Ok(cmd)
}

pub(super) fn append_rgb_gizmo_args(
    command: &mut Command,
    overlays: &bevy_zeroverse::camera::gizmo::RgbGizmos,
) {
    for (enabled, flag) in [
        (overlays.object_obbs, "--rgb-object-obbs"),
        (overlays.human_poses, "--rgb-human-poses"),
        (overlays.camera_frustums, "--rgb-camera-frustums"),
        (overlays.camera_trajectories, "--rgb-camera-trajectories"),
    ] {
        if enabled {
            command.arg(flag);
        }
    }
    if overlays.camera_scale != bevy_zeroverse::camera::gizmo::scale::default() {
        command
            .arg("--rgb-camera-gizmo-scale")
            .arg(overlays.camera_scale.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn supervised_settings_keep_capture_and_progress_independent() {
        let mut cli = Cli::parse_from([
            "zeroverse_gen",
            "--output",
            "temporary path",
            "--samples",
            "20",
            "--dynamic-scene",
            "--cameras",
            "3",
            "--width",
            "401",
            "--height",
            "257",
            "--render-modes",
            "color",
            "normal",
            "co-visibility",
            "optical-flow",
            "--indoor-human-density",
            "0.87",
            "--indoor-camera",
            r#"{"path_length_min":2}"#,
            "--playback-steps",
            "3",
            "--temporal-clip",
            r#"{"interval_ms":{"uniform":[33,125]},"start":"uniform_valid"}"#,
            "--rotation-augmentation",
            "--indoor-prefetch",
            "false",
            "--schematic",
            "--schematic-camera-gizmo-scale",
            "1.3",
            "--rgb-camera-frustums",
            "--worker-stall-secs",
            "30",
            "--ui-refresh-ms",
            "60000",
        ]);
        let slot = 2;
        let addr = "127.0.0.1:9342".parse().unwrap();
        let job = WorkerJob {
            job_id: 9,
            sample_offset: 35,
            samples: 3,
            chunk_offset: 11,
            chunks: 1,
        };
        for limit in [30, 0] {
            cli.worker_stall_secs = limit;
            let cmd = command(Path::new("zeroverse_gen"), &cli, slot, job, 19, Some(addr)).unwrap();
            let child =
                Cli::try_parse_from(std::iter::once(cmd.get_program()).chain(cmd.get_args()))
                    .unwrap();
            assert!(child.child_worker && child.no_ui && child.per_process);
            assert_eq!(
                (child.workers, child.worker_id, child.worker_job_id),
                (1, slot, job.job_id)
            );
            assert_eq!(child.worker_stall_secs, 0);
            assert_eq!(child.ui_refresh_ms, if limit == 0 { 60_000 } else { 250 });
            assert_eq!(child.progress_addr, Some(addr));
            assert_eq!(
                (child.samples, child.sample_offset, child.chunk_offset),
                (3, 35, 11)
            );
            assert_eq!(child.output, cli.output);
            assert_eq!(child.seed, Some(19));
            assert_eq!((child.cameras, child.width, child.height), (3, 401, 257));
            assert_eq!(child.render_modes, cli.render_modes);
            assert!(child.dynamic_scene && child.rotation_augmentation && !child.indoor_prefetch);
            assert_eq!(child.indoor_camera, cli.indoor_camera);
            assert_eq!(child.indoor_human_density, cli.indoor_human_density);
            assert_eq!(child.temporal_clip, cli.temporal_clip);
            assert_eq!(child.playback_steps, 3);
            assert_eq!(child.ov_mode, cli.ov_mode);
            assert!(child.schematic);
            assert_eq!(child.schematic_camera_gizmo_scale, 1.3);
            assert_eq!(child.rgb_gizmos, cli.rgb_gizmos);
        }
    }
}
