//! Admit one whole global range before publishing its seed contract or
//! launching workers. Use the same resolved settings for actual capture.
use super::{
    Cli, ColorCodec, GenConfig, OutputModeArg, RenderMode, RgbTonemapping, WriteMode,
    ZeroverseSceneType, effective_process_cap, process_pool::WorkerJobs,
};
use anyhow::{Context as _, Result};
use clap::ValueEnum;
use std::io::Write;

#[derive(Debug)]
pub(super) struct Plan {
    pub config: GenConfig,
    pub jobs: Option<WorkerJobs>,
    pub process_cap: usize,
}

fn capture_config(cli: &Cli, supervised: bool) -> Result<GenConfig> {
    // Finite jobs must join the renderer before process exit. A detached app
    // can still be using Vulkan when the driver's process teardown starts.
    let main_thread_app = cli.main_thread_app
        || cli.samples > 0
        || (cfg!(target_os = "macos") && cli.workers.max(1) == 1);

    let write_mode = match cli.output_mode {
        OutputModeArg::Chunk => WriteMode::Chunk,
        OutputModeArg::Fs => WriteMode::Fs,
    };
    let compression = cli.compression.into_compression();

    Ok(GenConfig {
        output: cli.output.clone(),
        workers: if supervised { 1 } else { cli.workers },
        chunk_size: cli.chunk_size,
        samples: cli.samples,
        sample_offset: cli.sample_offset,
        capture_requests: cli.requests.clone(),
        chunk_offset: cli.chunk_offset,
        playback_step: cli.playback_step,
        playback_steps: cli.playback_steps,
        temporal_clip: cli.temporal_clip,
        playback_mode: cli.playback_mode,
        scene_type: cli.scene_type.clone(),
        asset_root: cli.asset_root.clone(),
        compression,
        color_codec: cli.effective_color_codec(),
        render_modes: cli.render_modes.clone(),
        timeout_secs: cli.timeout_secs,
        width: cli.width,
        height: cli.height,
        ssaa_factor: cli.ssaa_factor,
        seed: cli.seed,
        indoor_layout: cli.indoor_layout,
        indoor_density: cli.indoor_density,
        indoor_human_density: cli.indoor_human_density,
        indoor_prefetch: cli.indoor_prefetch,
        indoor_prefetch_depth: cli.indoor_prefetch_depth as usize,
        dynamic_scene: cli.dynamic_scene,
        indoor_motion: cli.indoor_motion.clone(),
        human_motion: cli.human_motion.clone(),
        indoor_camera: cli.indoor_camera.clone(),
        indoor_appearance: cli.indoor_appearance.clone(),
        indoor_clutter: cli.indoor_clutter.clone(),
        rgb_sensor: cli
            .rgb_sensor
            .as_deref()
            .map(bevy_zeroverse_burn::sensor::SensorSettings::parse)
            .transpose()?,
        indoor_gi_rays: cli.indoor_gi_rays,
        indoor_quality: cli.indoor_quality,
        annotation_glass: cli.annotation_glass,
        hdr: cli.hdr,
        tonemapping: cli.tonemapping,
        rotation_augmentation: cli.rotation_augmentation,
        cameras: cli.cameras,
        enable_ui: false,
        write_mode,
        export_schematic: cli.schematic,
        schematic_camera_gizmo_scale: cli.schematic_camera_gizmo_scale,
        rgb_gizmos: cli.rgb_gizmos,
        export_ovoxel: !matches!(cli.ov_mode, bevy_zeroverse::app::OvoxelMode::Disabled),
        ov_mode: cli.ov_mode,
        ov_resolution: cli.ov_resolution,
        ov_max_output_voxels: cli.ov_max_output_voxels,
        main_thread_app,
        progress: None,
    })
}

pub(super) fn prepare_generation_metadata(cli: &mut Cli) -> Result<Plan> {
    anyhow::ensure!(
        cli.workers > 0 && cli.chunk_size > 0,
        "workers and chunk-size must be positive"
    );
    let process_cap = effective_process_cap(cli)?;
    let supervised = cli.per_process && !cli.child_worker;
    anyhow::ensure!(
        cli.worker_stall_secs == 0 || supervised,
        "--worker-stall-secs requires a per-process supervisor (--per-process=true)"
    );
    anyhow::ensure!(
        !supervised || cli.samples != 0,
        "--per-process requires a finite --samples value. Use --per-process=false for an unbounded stream"
    );
    anyhow::ensure!(
        cli.temporal_clip.is_none() || cli.scene_type == ZeroverseSceneType::ProceduralIndoor,
        "--temporal-clip requires --scene-type procedural-indoor"
    );
    anyhow::ensure!(
        !cli.dynamic_scene || cli.scene_type == ZeroverseSceneType::ProceduralIndoor,
        "--dynamic-scene requires --scene-type procedural-indoor"
    );
    let request_digest = read_requests(cli)?;
    anyhow::ensure!(
        !cli.schematic || cli.scene_type == ZeroverseSceneType::ProceduralIndoor,
        "--schematic requires --scene-type procedural-indoor"
    );
    let indoor = cli.scene_type == ZeroverseSceneType::ProceduralIndoor && !cli.child_worker;
    let previous = if indoor {
        previous_contract(cli)?
    } else {
        None
    };
    let mut config = capture_config(cli, supervised)?;
    // A ledger is indexed globally. Resuming at N with M new rooms needs
    // requests through N + M - 1, even if each child handles only one room.
    if cli.resume {
        (config.sample_offset, config.chunk_offset) =
            bevy_zeroverse_burn::generator::resume_offsets(
                &cli.output,
                config.write_mode,
                config.chunk_size,
            )?;
    }
    bevy_zeroverse_burn::generator::validate_gen_config(&config)?;
    let jobs = if supervised {
        Some(WorkerJobs::new(
            cli.samples,
            cli.workers,
            process_cap,
            config.sample_offset,
            config.chunk_offset,
            cli.chunk_size,
            matches!(config.write_mode, WriteMode::Fs),
        )?)
    } else {
        None
    };
    if indoor {
        publish_contract(cli, &config, previous, request_digest)?;
    }
    Ok(Plan {
        config,
        jobs,
        process_cap,
    })
}

fn read_requests(cli: &mut Cli) -> Result<Option<String>> {
    let mut request_digest = None;
    if let Some(path) = &cli.capture_requests {
        anyhow::ensure!(
            cli.scene_type == ZeroverseSceneType::ProceduralIndoor,
            "capture requests require procedural indoor"
        );
        let mut requests: Vec<bevy_zeroverse_capture::request::CaptureRequest> =
            serde_json::from_reader(
                std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?,
            )?;
        for request in &mut requests {
            anyhow::ensure!(
                request
                    .output_plan(cli.cameras, cli.playback_steps as usize)
                    .map_err(anyhow::Error::msg)?
                    .is_none(),
                "output camera selection requires GPU RGB capture"
            );
            if let Some(rows) = &mut request.rgb_artifact_eligible_cameras_by_timestep {
                for row in rows {
                    row.sort_unstable();
                }
            }
        }
        let digest = bevy_zeroverse_capture::provenance::sha(&serde_json::to_vec(&requests)?);
        if cli.child_worker {
            let contract: serde_json::Value = serde_json::from_reader(std::fs::File::open(
                cli.output.join("generation_config.json"),
            )?)?;
            anyhow::ensure!(
                contract["capture_requests_sha256"].as_str() == Some(&digest),
                "capture requests changed after job admission"
            );
        }
        request_digest = Some(digest);
        cli.requests = Some(requests.into());
    }
    Ok(request_digest)
}

fn previous_contract(cli: &mut Cli) -> Result<Option<serde_json::Value>> {
    let path = cli.output.join("generation_config.json");
    let previous: Option<serde_json::Value> = match std::fs::read(&path) {
        Ok(bytes) => Some(
            serde_json::from_slice(&bytes)
                .with_context(|| format!("reading generation contract {}", path.display()))?,
        ),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(error).with_context(|| format!("opening {}", path.display())),
    };
    if cli.resume {
        let previous = previous.as_ref().context(
            "indoor resume requires generation_config.json to verify the seed and capture contract",
        )?;
        if cli.seed.is_none() {
            cli.seed = previous["base_seed"].as_u64();
        }
    } else {
        anyhow::ensure!(
            previous.is_none(),
            "output already has a generation contract; use --resume or a new output directory"
        );
        if cli.output.exists() {
            for entry in std::fs::read_dir(&cli.output)? {
                let entry = entry?;
                let name = entry.file_name();
                let name = name.to_string_lossy();
                anyhow::ensure!(
                    !name.chars().next().is_some_and(|c| c.is_ascii_digit()),
                    "output contains existing indexed data; use a new directory or a verified resume"
                );
            }
        }
    }
    cli.seed.get_or_insert_with(|| {
        cli.requests
            .as_ref()
            .and_then(|rs| rs.first())
            .map_or_else(rand::random, |r| r.seed)
    });
    Ok(previous)
}

fn publish_contract(
    cli: &Cli,
    config: &GenConfig,
    previous: Option<serde_json::Value>,
    request_digest: Option<String>,
) -> Result<()> {
    let base_seed = config.seed.context("missing indoor seed")?;
    let mut gi_settings = bevy_zeroverse::scene::procedural_indoor::gi::IndoorGiSettings::default();
    gi_settings.bake.rays_per_probe = cli.indoor_gi_rays;
    let mut spec = serde_json::json!({
        "schema_version": 1,
        "generator_version": bevy_zeroverse::scene::procedural_indoor::layout::GENERATOR_VERSION,
        "capture_engine": bevy_zeroverse::CAPTURE_ENGINE_IDENTITY,
        "build_provenance": bevy_zeroverse::provenance::capture_provenance(),
        "generator": "bevy_zeroverse procedural_indoor",
        "base_seed": base_seed,
        "seed_rule": "scene_seed = base_seed.wrapping_add(global_sample_index)",
        "scene_type": "procedural_indoor",
        "layout": cli.indoor_layout.to_possible_value().unwrap().get_name(),
        "density": cli.indoor_density,
        "human_density": cli.indoor_human_density,
        "dynamic_scene": cli.dynamic_scene,
        "indoor_motion": cli.indoor_motion,
        "human_motion": cli.human_motion,
        "indoor_camera": cli.indoor_camera,
        "indoor_appearance": cli.indoor_appearance,
        "indoor_clutter": cli.indoor_clutter,
        "rgb_sensor": config.rgb_sensor,
        "annotation_glass": cli.annotation_glass,
        "quality": cli.indoor_quality.to_possible_value().unwrap().get_name(),
        "gi_settings": gi_settings,
        "gi_effective_enabled": cli.indoor_quality == bevy_zeroverse::scene::procedural_indoor::IndoorQuality::Auto && bevy_zeroverse::scene::procedural_indoor::gi::IndoorGiSettings::default().enabled,
        "rotation_augmentation": cli.rotation_augmentation,
        "width": cli.width,
        "height": cli.height,
        "ssaa_factor": cli.ssaa_factor,
        "cameras": cli.cameras,
        "playback_steps": cli.playback_steps,
        "playback_step": cli.playback_step,
        "time_units": "normalized trajectory progress in [0, 1], not seconds",
        "render_modes": cli.render_modes.iter().map(|m| format!("{m:?}")).collect::<Vec<_>>(),
        "depth": "linear camera-space z in metres",
        "normal": "view-space unit normal encoded as (n+1)/2",
        "position": "world position normalized by exported scene AABB",
        "semantic": "linear RGB palette, lossless float32 storage; decode against palette",
        "annotation_precision": "per-sample enum: native indoor float32_geometry; fallback float16_hdr",
        "color": "fixed linear-to-sRGB transfer after renderer tonemapping",
        "color_codec": cli.effective_color_codec().to_possible_value().unwrap().get_name(),
        "jpeg_quality": 75,
        "camera_matrix": "world_from_view, column-major, right-handed -Z forward",
        "fovy_units": "radians",
        "camera_calibration": serde_json::from_str::<serde_json::Value>(bevy_zeroverse::calibration::TENSOR_METADATA)?,
        "output_mode": format!("{:?}", cli.output_mode),
        "compression": format!("{:?}", cli.compression),
        "schematic": cli.schematic,
        "ovoxel_mode": format!("{:?}", cli.ov_mode),
        "ovoxel_resolution": cli.ov_resolution,
        "ovoxel_max_output_voxels": cli.ov_max_output_voxels,
    });
    if let Some(clip) = cli.temporal_clip {
        spec.as_object_mut().unwrap().remove("playback_step");
        spec["temporal_clip"] = serde_json::to_value(clip)?;
        spec["playback_mode"] = serde_json::to_value(cli.playback_mode)?;
        spec["time_units"] =
            "normalized exposure time; time_seconds = time * duration_seconds".into();
    }
    if let Some(digest) = request_digest {
        spec["capture_requests_sha256"] = digest.into();
        spec["seed_rule"] = "capture_requests[global_sample_index].seed".into();
    }
    if cli.render_modes.contains(&RenderMode::Color) && cli.rgb_gizmos.enabled() {
        spec["rgb_gizmos"] = serde_json::to_value(cli.rgb_gizmos)?;
    }
    if cli.render_modes.contains(&RenderMode::Color)
        && (cli.hdr || cli.tonemapping != RgbTonemapping::Auto)
    {
        spec["hdr"] = cli.hdr.into();
        spec["tonemapping"] = serde_json::to_value(cli.tonemapping)?;
        if cli.tonemapping.preserves_hdr(cli.hdr) && cli.effective_color_codec() == ColorCodec::Raw
        {
            spec["color"] = "unbounded display-linear RGB in float32 storage".into();
        }
    }
    // Preserve resumability of existing default-size exports. This option has
    // no effect when sidecars are disabled; non-default exported sizes are locked.
    if cli.schematic && cli.schematic_camera_gizmo_scale != 1. {
        spec["schematic_camera_gizmo_scale"] = cli.schematic_camera_gizmo_scale.into();
    }
    if let Some(previous) = previous {
        return verify_generation_contract(&previous, &spec);
    }
    // Two independent jobs can both see an empty directory. Only one may
    // commit a complete contract and start writing indexed samples.
    std::fs::create_dir_all(&cli.output)?;
    let path = cli.output.join("generation_config.json");
    let mut staging = tempfile::Builder::new();
    #[cfg(unix)]
    {
        // Honor the caller's umask like the sample and chunk writers.
        use std::os::unix::fs::PermissionsExt;
        staging.permissions(std::fs::Permissions::from_mode(0o666));
    }
    let mut file = staging.prefix(".generation-").tempfile_in(&cli.output)?;
    file.write_all(&serde_json::to_vec_pretty(&spec)?)?;
    file.as_file().sync_all()?;
    file.persist_noclobber(&path)
        .map_err(|e| e.error)
        .with_context(|| format!("publishing generation contract {}", path.display()))?;
    Ok(())
}

pub(super) fn verify_generation_contract(
    previous: &serde_json::Value,
    current: &serde_json::Value,
) -> Result<()> {
    anyhow::ensure!(
        previous["capture_engine"].as_str() == Some(bevy_zeroverse::CAPTURE_ENGINE_IDENTITY),
        "resume capture engine differs or is missing; use a new output directory after a renderer upgrade (existing datasets remain readable)"
    );
    anyhow::ensure!(
        previous == current,
        "resume configuration differs from generation_config.json; retain its seed, scene and capture settings"
    );
    Ok(())
}

#[cfg(test)]
#[path = "plan/tests.rs"]
mod tests;
