#![recursion_limit = "256"]
use std::{
    io::{BufWriter, IsTerminal, Write},
    net::{SocketAddr, UdpSocket},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context as ContextExt, Result};
use clap::{CommandFactory, FromArgMatches, Parser, ValueEnum};

use bevy_zeroverse::render::color::RgbTonemapping;
use bevy_zeroverse::scene::procedural_indoor::layout::IndoorLayout;
use bevy_zeroverse::{render::RenderMode, scene::ZeroverseSceneType};
use bevy_zeroverse_burn::{
    chunk::ColorCodec,
    compression::Compression,
    generator::{GenConfig, WriteMode, run_chunk_generation},
    progress::{ProgressAggregator, ProgressMessage, ProgressTracker},
    tui::{ProgressSource, UiConfig, spawn_tui},
};

#[path = "zeroverse_gen/process_pool.rs"]
mod process_pool;
use process_pool::{WorkerJobs, run_pool};

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CompressionArg {
    None,
    Lz4,
    Zstd,
}

impl CompressionArg {
    fn into_compression(self) -> Compression {
        match self {
            CompressionArg::None => Compression::None,
            CompressionArg::Lz4 => Compression::Lz4 { level: 0 },
            CompressionArg::Zstd => Compression::Zstd { level: 0 },
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum OutputModeArg {
    Chunk,
    Fs,
}

#[derive(Parser, Debug)]
#[command(
    name = "zeroverse_gen",
    about = "Generate Zeroverse samples and write either safetensor chunks or folder-per-sample outputs."
)]
struct Cli {
    /// JSON array of per-room capture requests, indexed by global sample number.
    #[arg(long)]
    capture_requests: Option<PathBuf>,
    #[arg(skip)]
    requests: Option<std::sync::Arc<[bevy_zeroverse_capture::request::CaptureRequest]>>,
    /// Export top-down JSON/SVG/PNG sidecars for each captured timestep.
    #[arg(long)]
    schematic: bool,

    /// Schematic camera glyph size multiplier (0.1..=4); no change to capture optics.
    #[arg(long, default_value = "1", value_parser = bevy_zeroverse::camera::gizmo::scale::parse)]
    schematic_camera_gizmo_scale: f32,

    /// Output directory for generated data
    #[arg(short, long)]
    output: PathBuf,

    /// Worker count (one by default for indoor rooms or per-process ARDY inference)
    #[arg(
        short = 'w',
        long,
        default_value_t = 16,
        default_value_if("scene_type", "procedural-indoor", "1"),
        default_value_if("dynamic_scene", "true", "1")
    )]
    workers: usize,

    /// Run the headless app on the main thread (automatic for finite jobs and on macOS)
    #[arg(long, default_value_t = false)]
    main_thread_app: bool,

    /// Number of samples per saved chunk (ignored for fs mode)
    #[arg(
        long,
        default_value_t = 512,
        default_value_if("scene_type", "procedural-indoor", "4"),
        default_value_if("dynamic_scene", "true", "4")
    )]
    chunk_size: usize,

    /// Total samples to generate (0 = run until stopped)
    #[arg(long, default_value_t = 0)]
    samples: usize,

    /// Internal offset for assigning sample indices (used by per-process worker orchestration)
    #[arg(long, default_value_t = 0, hide = true)]
    sample_offset: usize,

    /// Internal offset for assigning chunk indices (used by per-process worker orchestration)
    #[arg(long, default_value_t = 0, hide = true)]
    chunk_offset: usize,

    /// Normalized camera-trajectory progress increment (not seconds)
    #[arg(long, default_value_t = 0.05)]
    playback_step: f32,

    /// Number of synchronized exposures per room.
    #[arg(long, default_value_t = 1)]
    playback_steps: u32,

    /// Seeded metric clip schedule as JSON, e.g. '{"interval_ms":{"uniform":[33,125]},"start":"uniform_valid"}'.
    #[arg(long, value_parser = bevy_zeroverse::app::parse_temporal_clip)]
    temporal_clip: Option<bevy_zeroverse_burn::generator::TemporalClip>,

    /// Trajectory easing for seeded metric clips. Still uses linear progress.
    #[arg(long, value_enum, default_value_t = bevy_zeroverse::camera::PlaybackMode::Still)]
    playback_mode: bevy_zeroverse::camera::PlaybackMode,

    /// Resume from existing outputs in the target directory (continue indices)
    #[arg(long, default_value_t = false)]
    resume: bool,

    /// Scene type to render
    #[arg(long, value_enum, default_value_t = ZeroverseSceneType::SemanticRoom, default_value_if("dynamic_scene", "true", "procedural-indoor"))]
    scene_type: ZeroverseSceneType,

    /// Choose an indoor room program. Mixed (alias all) samples every program
    /// with a preference for open offices, conference rooms and coworking spaces.
    #[arg(long, value_enum, default_value_t = IndoorLayout::Mixed)]
    indoor_layout: IndoorLayout,

    /// Indoor furnishing density in [0, 1]
    #[arg(long, default_value_t = 0.65)]
    indoor_density: f32,

    /// Indoor attendance in [0, 1]. In gathering rooms this sets mean demand across seeds. Zero disables people.
    #[arg(long, default_value_t = 0.25)]
    indoor_human_density: f32,

    /// Diagnostic override for automatic consecutive-room scheduling.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set, hide = true)]
    indoor_prefetch: bool,

    /// Diagnostic override for the bounded CPU lookahead queue.
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u8).range(1..=4), hide = true)]
    indoor_prefetch_depth: u8,

    /// Animate indoor people, furnishings, screens and lights, with per-camera RGB sensor variation.
    #[arg(long, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true", default_value_t = false)]
    dynamic_scene: bool,

    /// Override furnishing, screen and lighting motion with JSON, or false to disable.
    #[arg(long)]
    indoor_motion: Option<String>,

    /// Human motion policy JSON. The procedural engine is CPU-only; ARDY requires the human_motion feature.
    #[arg(long)]
    human_motion: Option<String>,

    /// Camera policy JSON for room placement, trajectories, roll {max_degrees, spread, wide_probability} and multi-view overlap.
    #[arg(long)]
    indoor_camera: Option<String>,
    /// Independent seeded material, illumination and exposure factors as JSON.
    #[arg(long)]
    indoor_appearance: Option<String>,
    /// Per-table loose-clutter distribution JSON.
    #[arg(long)]
    indoor_clutter: Option<String>,
    #[command(flatten)]
    rgb_gizmos: bevy_zeroverse::camera::gizmo::RgbGizmos,
    /// Request HDR RGB. Automatic tone mapping preserves exposed, linear highlights.
    #[arg(long)]
    hdr: bool,
    /// Bevy RGB tone curve. Automatic uses Tony McMapface for SDR and Linear for HDR.
    #[arg(long, value_enum, default_value = "auto")]
    tonemapping: RgbTonemapping,
    /// Optional post-tonemapping RGB corruption ranges as JSON; annotations stay unchanged.
    #[arg(long)]
    rgb_sensor: Option<String>,

    /// Rays per indirect-lighting probe; 256 efficient, 1024 reduces Monte Carlo noise
    #[arg(long, default_value_t = 256, value_parser = clap::value_parser!(u32).range(64..=16384))]
    indoor_gi_rays: u32,

    /// Auto retains all effects; Portable disables shadows, GI, SSAO, bloom and refraction
    #[arg(long, value_enum, default_value_t = bevy_zeroverse::scene::procedural_indoor::IndoorQuality::Auto)]
    indoor_quality: bevy_zeroverse::scene::procedural_indoor::IndoorQuality,

    /// Geometric hits on glass surfaces or the geometry behind them.
    #[arg(long, value_enum, default_value = "surface")]
    annotation_glass: bevy_zeroverse::render::glass::AnnotationGlass,

    /// Export chair/object histograms, placement heatmaps and camera distributions after indoor generation
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    indoor_metrics: bool,

    /// Rotate the complete room and camera trajectories using the scene seed
    #[arg(long, default_value_t = false)]
    rotation_augmentation: bool,

    /// Whether to write chunked safetensors or folder-per-sample
    #[arg(long, value_enum, default_value_t = OutputModeArg::Chunk)]
    output_mode: OutputModeArg,

    /// Optional asset root for the headless app
    #[arg(long)]
    asset_root: Option<PathBuf>,

    /// Compression to apply to chunks
    #[arg(long, default_value_t = CompressionArg::Lz4, value_enum)]
    compression: CompressionArg,

    /// RGB storage. Indoor and unbounded RGB default to float32, other scenes to JPEG.
    #[arg(long, value_enum)]
    color_codec: Option<ColorCodec>,

    /// Render modes to cycle through when capturing
    #[arg(long, value_enum, num_args = 1.., default_values_t = [RenderMode::Color])]
    render_modes: Vec<RenderMode>,

    /// Timeout (seconds) to wait for each sample
    #[arg(long, default_value_t = 120)]
    timeout_secs: u64,

    /// Override render width (defaults to Bevy config default)
    #[arg(long, default_value_t = 256)]
    width: u32,

    /// Override render height (defaults to Bevy config default)
    #[arg(long, default_value_t = 256)]
    height: u32,

    /// SSAA: 0=Auto (2× below 720p, up to 4× for fine indoor blinds), 1=off, 2/3/4=fixed linear scale.
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u32).range(0..=4))]
    ssaa_factor: u32,

    /// Number of cameras/views to capture per frame
    #[arg(
        long,
        default_value_t = 1,
        default_value_if("scene_type", "procedural-indoor", "4"),
        default_value_if("dynamic_scene", "true", "4")
    )]
    cameras: usize,

    /// Base indoor seed: sample i uses seed + i, independent of process count
    #[arg(long)]
    seed: Option<u64>,

    /// Disable the interactive TUI for non-interactive environments
    #[arg(long, default_value_t = false)]
    no_ui: bool,

    /// TUI refresh interval in milliseconds
    #[arg(long, default_value_t = 250)]
    ui_refresh_ms: u64,

    /// Spawn one headless app per worker (multi-process). Otherwise workers share one app.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    per_process: bool,

    /// Maximum scenes captured by a child before replacing its process (0 disables).
    /// Defaults to 256 for finite indoor per-process jobs, otherwise 0.
    #[arg(long, alias = "scenes-per-child")]
    max_scenes_per_process: Option<usize>,

    /// Internal child generation within its reusable worker slot.
    #[arg(long, default_value_t = 0, hide = true)]
    worker_job_id: usize,

    /// Internal flag set for spawned worker processes to avoid recursive spawning.
    #[arg(long, default_value_t = false, hide = true)]
    child_worker: bool,

    /// Internal socket address for progress aggregation.
    #[arg(long, hide = true)]
    progress_addr: Option<SocketAddr>,

    /// Internal worker id used by progress reporting.
    #[arg(long, default_value_t = 0, hide = true)]
    worker_id: usize,

    /// Export O-Voxel tensors (requires playback-steps=1 and human motion disabled).
    #[arg(long, value_enum, default_value_t = bevy_zeroverse::app::OvoxelMode::CpuAsync,
        default_value_if("dynamic_scene", "true", "disabled"),
        default_value_if("temporal_clip", clap::builder::ArgPredicate::IsPresent, "disabled"))]
    ov_mode: bevy_zeroverse::app::OvoxelMode,

    /// Override O-Voxel resolution (0 = default)
    #[arg(long, default_value_t = 256)]
    ov_resolution: u32,

    /// Maximum occupied voxels for CPU/GPU export; overflow fails without partial data
    #[arg(
        long = "ov-max-output-voxels",
        alias = "ov-max-output",
        default_value_t = bevy_zeroverse::ovoxel::GPU_DEFAULT_MAX_OUTPUT_VOXELS
    )]
    ov_max_output_voxels: u32,
}

impl Cli {
    fn effective_color_codec(&self) -> ColorCodec {
        self.color_codec.unwrap_or_else(|| {
            if self.scene_type == ZeroverseSceneType::ProceduralIndoor
                || self.tonemapping.preserves_hdr(self.hdr)
            {
                ColorCodec::Raw
            } else {
                ColorCodec::Jpeg
            }
        })
    }
}

fn effective_process_cap(cli: &Cli) -> Result<usize> {
    if let Some(limit) = cli.max_scenes_per_process {
        anyhow::ensure!(
            limit == 0 || cli.per_process,
            "positive --max-scenes-per-process requires --per-process=true"
        );
        return Ok(limit);
    }
    Ok(
        if cli.per_process
            && cli.samples > 0
            && cli.scene_type == ZeroverseSceneType::ProceduralIndoor
        {
            256
        } else {
            0
        },
    )
}

fn main() -> Result<()> {
    let matches = Cli::command().get_matches();
    let mut cli = Cli::from_arg_matches(&matches)?;
    motion_worker_default(&mut cli, &matches);
    anyhow::ensure!(
        cli.workers > 0 && cli.chunk_size > 0,
        "workers and chunk-size must be positive"
    );
    let process_cap = effective_process_cap(&cli)?;
    prepare_generation_metadata(&mut cli)?;
    let enable_ui = !cli.no_ui && std::io::stdout().is_terminal();
    let ui_refresh = Duration::from_millis(cli.ui_refresh_ms.max(50));
    // Finite jobs must join the renderer before process exit. A detached app
    // can still be using Vulkan when the driver's process teardown starts.
    let main_thread_app = cli.main_thread_app
        || cli.samples > 0
        || (cfg!(target_os = "macos") && cli.workers.max(1) == 1);

    fn render_mode_cli_name(mode: &RenderMode) -> &'static str {
        match mode {
            RenderMode::Color => "color",
            RenderMode::Depth => "depth",
            RenderMode::MotionVectors => "motion-vectors",
            RenderMode::Normal => "normal",
            RenderMode::OpticalFlow => "optical-flow",
            RenderMode::Position => "position",
            RenderMode::Semantic => "semantic",
            RenderMode::CoVisibility => "co-visibility",
        }
    }

    let write_mode = match cli.output_mode {
        OutputModeArg::Chunk => WriteMode::Chunk,
        OutputModeArg::Fs => WriteMode::Fs,
    };
    let compression = cli.compression.into_compression();

    fn scene_type_cli_name(scene_type: &ZeroverseSceneType) -> &'static str {
        match scene_type {
            ZeroverseSceneType::CornellCube => "cornell-cube",
            ZeroverseSceneType::Custom => "custom",
            ZeroverseSceneType::Human => "human",
            ZeroverseSceneType::Object => "object",
            ZeroverseSceneType::SemanticRoom => "semantic-room",
            ZeroverseSceneType::Room => "room",
            ZeroverseSceneType::ProceduralIndoor => "procedural-indoor",
        }
    }
    fn ovoxel_mode_cli_name(mode: &bevy_zeroverse::app::OvoxelMode) -> &'static str {
        match mode {
            bevy_zeroverse::app::OvoxelMode::Disabled => "disabled",
            bevy_zeroverse::app::OvoxelMode::CpuAsync => "cpu-async",
            bevy_zeroverse::app::OvoxelMode::GpuCompute => "gpu-compute",
        }
    }

    let (base_sample_offset, base_chunk_offset) = if cli.resume {
        bevy_zeroverse_burn::generator::resume_offsets(&cli.output, write_mode, cli.chunk_size)?
    } else {
        (cli.sample_offset, cli.chunk_offset)
    };
    let mut ui_config = build_ui_config(
        &cli,
        write_mode,
        base_sample_offset,
        base_chunk_offset,
        compression,
    );

    // Spawn one process per worker if requested (outer orchestrator only).
    if cli.per_process && !cli.child_worker {
        if cli.samples == 0 {
            anyhow::bail!("--per-process requires a finite --samples value to assign indices");
        }
        let exe = std::env::current_exe()?;
        let base_seed = cli.seed.unwrap_or_else(rand::random);
        let jobs = WorkerJobs::new(
            cli.samples,
            cli.workers,
            process_cap,
            base_sample_offset,
            base_chunk_offset,
            cli.chunk_size,
            matches!(write_mode, WriteMode::Fs),
        )?;
        ui_config.planned_chunks = Some(jobs.total_chunks());

        std::fs::create_dir_all(&cli.output)?;
        let mut lifecycle = BufWriter::new(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(cli.output.join("worker_lifecycle.jsonl"))?,
        );
        let run_id = format!(
            "{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
        );

        let mut progress_listener = None;
        let mut progress_addr = None;
        let aggregator = if enable_ui {
            Some(Arc::new(ProgressAggregator::new()))
        } else {
            None
        };
        if let Some(aggregator) = aggregator.clone() {
            let socket = UdpSocket::bind("127.0.0.1:0").context("bind progress socket")?;
            let addr = socket.local_addr().context("progress socket addr")?;
            let stop = Arc::new(AtomicBool::new(false));
            let handle = spawn_progress_listener(socket, aggregator, stop.clone());
            progress_listener = Some((stop, handle));
            progress_addr = Some(addr);
        }

        let mut tui_handle = None;
        if let Some(aggregator) = aggregator.clone() {
            let stop = Arc::new(AtomicBool::new(false));
            let handle = spawn_tui(
                ui_config.clone(),
                ProgressSource::Aggregator(aggregator),
                stop.clone(),
                ui_refresh,
            );
            tui_handle = Some((stop, handle));
        }

        let result = run_pool(
            jobs,
            cli.workers.min(cli.samples),
            |worker_idx, job| {
                let mut cmd = std::process::Command::new(&exe);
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
                    .arg(ovoxel_mode_cli_name(&cli.ov_mode))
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
                    .arg(scene_type_cli_name(&cli.scene_type))
                    .arg("--indoor-layout")
                    .arg(cli.indoor_layout.to_possible_value().unwrap().get_name())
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
                    .arg(cli.annotation_glass.to_possible_value().unwrap().get_name())
                    .arg("--indoor-quality")
                    .arg(cli.indoor_quality.to_possible_value().unwrap().get_name())
                    .arg("--compression")
                    .arg(format!("{:?}", cli.compression).to_lowercase())
                    .arg("--color-codec")
                    .arg(
                        cli.effective_color_codec()
                            .to_possible_value()
                            .unwrap()
                            .get_name(),
                    )
                    .arg("--output-mode")
                    .arg(format!("{:?}", cli.output_mode).to_lowercase())
                    .arg("--render-modes");
                for mode in &cli.render_modes {
                    cmd.arg(render_mode_cli_name(mode));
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
                    .arg(cli.ui_refresh_ms.to_string())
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
                        .arg(cli.playback_mode.to_possible_value().unwrap().get_name());
                }
                if let Some(path) = &cli.capture_requests {
                    cmd.arg("--capture-requests").arg(path);
                }
                append_rgb_gizmo_args(&mut cmd, &cli.rgb_gizmos);
                cmd.arg("--tonemapping")
                    .arg(cli.tonemapping.to_possible_value().unwrap().get_name());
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

                cmd.spawn().context("starting generator child")
            },
            |event| {
                if let Some(aggregator) = &aggregator {
                    match event.event {
                        "started" => aggregator.start_job(
                            event.worker_id,
                            event.job.job_id,
                            event.job.samples,
                            event.job.chunks,
                        ),
                        "completed" => aggregator.finish_job(event.worker_id, event.job.job_id),
                        _ => {}
                    }
                }
                let mut record = serde_json::to_value(&event)?;
                record["schema_version"] = serde_json::json!(1);
                record["run_id"] = serde_json::json!(run_id);
                record["parent_pid"] = serde_json::json!(std::process::id());
                record["max_scenes_per_process"] = serde_json::json!(process_cap);
                record["unix_millis"] =
                    serde_json::json!(SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis());
                serde_json::to_writer(&mut lifecycle, &record)?;
                writeln!(lifecycle)?;
                lifecycle.flush()?;
                Ok(())
            },
            || thread::sleep(Duration::from_millis(10)),
        );

        if let Some((stop, handle)) = progress_listener {
            stop.store(true, Ordering::Release);
            let _ = handle.join();
        }
        if let Some((stop, handle)) = tui_handle {
            stop.store(true, Ordering::Release);
            let _ = handle.join();
        }

        result?;
        export_dataset_metrics(&cli, base_sample_offset)?;
        return Ok(());
    }

    let progress_tracker = if enable_ui || cli.progress_addr.is_some() {
        Some(Arc::new(ProgressTracker::new()))
    } else {
        None
    };
    let mut reporter_handle = None;
    let reporter_stop = Arc::new(AtomicBool::new(false));
    if let (Some(addr), Some(tracker)) = (cli.progress_addr, progress_tracker.clone()) {
        reporter_handle = Some(spawn_progress_reporter(
            addr,
            tracker,
            cli.worker_id,
            cli.worker_job_id,
            reporter_stop.clone(),
            ui_refresh,
        ));
    }

    let mut tui_handle = None;
    let tui_stop = Arc::new(AtomicBool::new(false));
    if enable_ui && let Some(tracker) = progress_tracker.clone() {
        tui_handle = Some(spawn_tui(
            ui_config.clone(),
            ProgressSource::Tracker(tracker),
            tui_stop.clone(),
            ui_refresh,
        ));
    }

    let result = run_chunk_generation(GenConfig {
        output: cli.output.clone(),
        workers: cli.workers,
        chunk_size: cli.chunk_size,
        samples: cli.samples,
        sample_offset: base_sample_offset,
        capture_requests: cli.requests.clone(),
        chunk_offset: base_chunk_offset,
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
        enable_ui,
        write_mode,
        export_schematic: cli.schematic,
        schematic_camera_gizmo_scale: cli.schematic_camera_gizmo_scale,
        rgb_gizmos: cli.rgb_gizmos,
        export_ovoxel: !matches!(cli.ov_mode, bevy_zeroverse::app::OvoxelMode::Disabled),
        ov_mode: cli.ov_mode,
        ov_resolution: cli.ov_resolution,
        ov_max_output_voxels: cli.ov_max_output_voxels,
        main_thread_app,
        progress: progress_tracker,
    });

    reporter_stop.store(true, Ordering::Release);
    if let Some(handle) = reporter_handle {
        let _ = handle.join();
    }
    tui_stop.store(true, Ordering::Release);
    if let Some(handle) = tui_handle {
        let _ = handle.join();
    }

    result?;
    if !cli.child_worker {
        export_dataset_metrics(&cli, base_sample_offset)?;
    }
    Ok(())
}

// A process owns its GPU models. Preserve an explicit concurrency choice, but
// avoid loading sixteen copies of ARDY/Llama through the general CLI default.
fn motion_worker_default(cli: &mut Cli, matches: &clap::ArgMatches) {
    let policy = bevy_zeroverse::app::BevyZeroverseConfig {
        dynamic_scene: cli.dynamic_scene,
        human_motion: cli.human_motion.clone(),
        ..Default::default()
    };
    let wants_motion = policy
        .effective_human_motion()
        .ok()
        .flatten()
        .is_some_and(|p| {
            p.engine == bevy_zeroverse::human_motion::HumanMotionEngine::Ardy
                && (p.fraction > 0.0 || !p.trajectories.is_empty())
        });
    if cli.per_process
        && wants_motion
        && matches.value_source("workers") == Some(clap::parser::ValueSource::DefaultValue)
    {
        cli.workers = 1;
    }
}

#[cfg(test)]
mod motion_worker_tests {
    use super::*;

    #[test]
    fn motion_defaults_share_one_model_and_respect_explicit_concurrency() {
        for (extra, expected) in [
            (vec![], 16),
            (vec!["--human-motion", r#"{"fraction":0}"#], 16),
            (vec!["--human-motion", "{}"], 1),
            (vec!["--human-motion", r#"{"engine":"procedural"}"#], 16),
            (vec!["--human-motion", "{}", "--workers", "4"], 4),
            (vec!["--human-motion", "{}", "--per-process", "false"], 16),
            (vec!["--dynamic-scene"], 1),
            (
                vec!["--dynamic-scene", "--human-motion", r#"{"fraction":0.5}"#],
                1,
            ),
            (vec!["--dynamic-scene", "--workers", "4"], 4),
            (
                vec!["--dynamic-scene", "--human-motion", r#"{"engine":"ardy"}"#],
                1,
            ),
        ] {
            let matches = Cli::command()
                .try_get_matches_from(
                    ["zeroverse_gen", "--output", "unused"]
                        .into_iter()
                        .chain(extra),
                )
                .unwrap();
            let mut cli = Cli::from_arg_matches(&matches).unwrap();
            motion_worker_default(&mut cli, &matches);
            assert_eq!(cli.workers, expected);
        }
    }
}

fn export_dataset_metrics(cli: &Cli, sample_offset: usize) -> Result<()> {
    if cli.scene_type == ZeroverseSceneType::ProceduralIndoor
        && cli.indoor_metrics
        && cli.samples > 0
    {
        let count = sample_offset
            .checked_add(cli.samples)
            .context("dataset sample count overflow")?;
        let base = cli.seed.context("indoor dataset seed missing")?;
        anyhow::ensure!(
            cli.requests.as_ref().is_none_or(|r| r.len() >= count),
            "incomplete capture request list for metrics"
        );
        bevy_zeroverse::scene::procedural_indoor::metrics::export_metrics_for_seeds(
            (0..count).map(|i| {
                cli.requests
                    .as_ref()
                    .map_or_else(|| base.wrapping_add(i as u64), |r| r[i].seed)
            }),
            cli.cameras,
            cli.indoor_density,
            cli.indoor_layout,
            cli.width,
            cli.height,
            &cli.output.join("metrics"),
            cli.indoor_human_density,
            &cli.indoor_camera
                .as_deref()
                .map(bevy_zeroverse::scene::procedural_indoor::cameras::CameraSettings::parse)
                .transpose()
                .map_err(anyhow::Error::msg)?
                .unwrap_or_default(),
            cli.indoor_appearance
                .as_deref()
                .map(
                    bevy_zeroverse::scene::procedural_indoor::appearance::AppearanceSettings::parse,
                )
                .transpose()
                .map_err(anyhow::Error::msg)?
                .as_ref(),
            &bevy_zeroverse::scene::procedural_indoor::items::distribution::ClutterSettings::parse(
                cli.indoor_clutter.as_deref().unwrap_or("{}"),
            )
            .map_err(anyhow::Error::msg)?,
        )
        .map_err(anyhow::Error::msg)?;
    }
    Ok(())
}

fn build_ui_config(
    cli: &Cli,
    write_mode: WriteMode,
    sample_offset: usize,
    chunk_offset: usize,
    compression: Compression,
) -> UiConfig {
    UiConfig {
        output: cli.output.clone(),
        output_mode: write_mode,
        chunk_size: cli.chunk_size,
        planned_chunks: None,
        samples: cli.samples,
        sample_offset,
        chunk_offset,
        playback_step: cli.playback_step,
        playback_steps: cli.playback_steps,
        scene_type: cli.scene_type.clone(),
        render_modes: cli.render_modes.clone(),
        timeout_secs: cli.timeout_secs,
        width: cli.width,
        height: cli.height,
        cameras: cli.cameras,
        workers: cli.workers,
        per_process: cli.per_process && !cli.child_worker,
        compression,
        asset_root: cli.asset_root.clone(),
        ov_mode: cli.ov_mode,
        ov_resolution: cli.ov_resolution,
        ov_max_output_voxels: cli.ov_max_output_voxels,
        seed: cli.seed,
    }
}

fn append_rgb_gizmo_args(
    command: &mut std::process::Command,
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

fn prepare_generation_metadata(cli: &mut Cli) -> Result<()> {
    anyhow::ensure!(
        cli.temporal_clip.is_none() || cli.scene_type == ZeroverseSceneType::ProceduralIndoor,
        "--temporal-clip requires --scene-type procedural-indoor"
    );
    anyhow::ensure!(
        !cli.dynamic_scene || cli.scene_type == ZeroverseSceneType::ProceduralIndoor,
        "--dynamic-scene requires --scene-type procedural-indoor"
    );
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
    anyhow::ensure!(
        !cli.schematic || cli.scene_type == ZeroverseSceneType::ProceduralIndoor,
        "--schematic requires --scene-type procedural-indoor"
    );
    bevy_zeroverse::app::BevyZeroverseConfig {
        dynamic_scene: cli.dynamic_scene,
        human_motion: cli.human_motion.clone(),
        indoor_motion: cli.indoor_motion.clone(),
        ovoxel_mode: cli.ov_mode,
        ovoxel_resolution: cli.ov_resolution,
        ovoxel_max_output_voxels: cli.ov_max_output_voxels,
        playback_steps: cli.playback_steps,
        ..Default::default()
    }
    .validate_ovoxel()
    .map_err(anyhow::Error::msg)?;
    if cli.scene_type != ZeroverseSceneType::ProceduralIndoor || cli.child_worker {
        return Ok(());
    }
    bevy_zeroverse_burn::generator::validate_gen_config(&GenConfig {
        export_schematic: cli.schematic,
        samples: cli.samples,
        sample_offset: cli.sample_offset,
        capture_requests: cli.requests.clone(),
        schematic_camera_gizmo_scale: cli.schematic_camera_gizmo_scale,
        rgb_gizmos: cli.rgb_gizmos,
        workers: if cli.per_process { 1 } else { cli.workers },
        hdr: cli.hdr,
        tonemapping: cli.tonemapping,
        chunk_size: cli.chunk_size,
        width: cli.width,
        height: cli.height,
        cameras: cli.cameras,
        playback_step: cli.playback_step,
        ssaa_factor: cli.ssaa_factor,
        playback_steps: cli.playback_steps,
        temporal_clip: cli.temporal_clip,
        playback_mode: cli.playback_mode,
        timeout_secs: cli.timeout_secs,
        render_modes: cli.render_modes.clone(),
        scene_type: cli.scene_type.clone(),
        indoor_density: cli.indoor_density,
        indoor_human_density: cli.indoor_human_density,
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
        color_codec: cli.effective_color_codec(),
        indoor_gi_rays: cli.indoor_gi_rays,
        ..Default::default()
    })?;
    let path = cli.output.join("generation_config.json");
    let previous: Option<serde_json::Value> = if path.exists() {
        Some(serde_json::from_slice(&std::fs::read(&path)?)?)
    } else {
        None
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
    let base_seed = *cli.seed.get_or_insert_with(|| {
        cli.requests
            .as_ref()
            .and_then(|rs| rs.first())
            .map_or_else(rand::random, |r| r.seed)
    });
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
        "rgb_sensor": cli.rgb_sensor.as_deref().map(bevy_zeroverse_burn::sensor::SensorSettings::parse).transpose()?,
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
        verify_generation_contract(&previous, &spec)?;
    } else {
        std::fs::create_dir_all(&cli.output)?;
        std::fs::write(path, serde_json::to_vec_pretty(&spec)?)?;
    }
    Ok(())
}

fn verify_generation_contract(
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

fn spawn_progress_listener(
    socket: UdpSocket,
    aggregator: Arc<ProgressAggregator>,
    stop: Arc<AtomicBool>,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let mut buf = vec![0u8; 2048];
        let _ = socket.set_nonblocking(true);
        while !stop.load(Ordering::Acquire) {
            match socket.recv_from(&mut buf) {
                Ok((len, _addr)) => {
                    if let Ok(message) = serde_json::from_slice::<ProgressMessage>(&buf[..len]) {
                        aggregator.apply_message(message);
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(50));
                }
                Err(_) => {
                    thread::sleep(Duration::from_millis(50));
                }
            }
        }
    })
}

fn spawn_progress_reporter(
    addr: SocketAddr,
    tracker: Arc<ProgressTracker>,
    worker_id: usize,
    job_id: usize,
    stop: Arc<AtomicBool>,
    interval: Duration,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let socket = match UdpSocket::bind("0.0.0.0:0") {
            Ok(socket) => socket,
            Err(err) => {
                eprintln!("progress reporter bind failed: {err}");
                return;
            }
        };

        let interval = interval.max(Duration::from_millis(50));
        loop {
            let done = stop.load(Ordering::Acquire);
            send_progress(&socket, addr, worker_id, job_id, &tracker, done);
            if done {
                break;
            }
            thread::sleep(interval);
        }
    })
}

fn send_progress(
    socket: &UdpSocket,
    addr: SocketAddr,
    worker_id: usize,
    job_id: usize,
    tracker: &ProgressTracker,
    done: bool,
) {
    let snapshot = tracker.snapshot();
    let mut message = ProgressMessage::from_snapshot(worker_id, &snapshot, done);
    message.job_id = job_id;
    if let Ok(payload) = serde_json::to_vec(&message) {
        let _ = socket.send_to(&payload, addr);
    }
}

#[cfg(test)]
mod process_limit_tests {
    use super::*;

    #[test]
    fn rgb_gizmos_reach_supervised_render_workers() {
        use bevy_zeroverse::camera::gizmo::RgbGizmos;
        for mask in 0..16 {
            let requested = RgbGizmos {
                object_obbs: mask & 1 != 0,
                human_poses: mask & 2 != 0,
                camera_frustums: mask & 4 != 0,
                camera_trajectories: mask & 8 != 0,
                camera_scale: 1.75,
            };
            let mut cmd = std::process::Command::new("zeroverse_gen");
            cmd.args(["--output", "unused"]);
            append_rgb_gizmo_args(&mut cmd, &requested);
            let child =
                Cli::try_parse_from(std::iter::once(cmd.get_program()).chain(cmd.get_args()))
                    .unwrap();
            assert_eq!(child.rgb_gizmos, requested);
        }
    }

    #[test]
    fn capture_request_provenance_survives_reordering_and_rejects_changes() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("requests.json");
        let mut cli = indoor(&[
            "--color-codec",
            "raw",
            "--cameras",
            "3",
            "--playback-steps",
            "2",
            "--ov-mode",
            "disabled",
        ]);
        cli.samples = 1;
        cli.output = dir.path().join("output");
        cli.capture_requests = Some(file.clone());
        let write = |sequence: usize, rows: serde_json::Value| {
            let requests = serde_json::json!([{
                "sequence": sequence, "seed": 70, "rgb_artifact_eligible_cameras_by_timestep": rows
            }]);
            std::fs::write(&file, serde_json::to_vec(&requests).unwrap()).unwrap();
        };
        write(0, serde_json::json!([[2, 0], [1]]));
        prepare_generation_metadata(&mut cli).unwrap();
        cli.resume = true;
        write(0, serde_json::json!([[0, 2], [1]]));
        prepare_generation_metadata(&mut cli).unwrap();
        write(0, serde_json::json!([[0], [1]]));
        assert!(prepare_generation_metadata(&mut cli).is_err());
        cli.child_worker = true;
        assert!(prepare_generation_metadata(&mut cli).is_err());
        write(0, serde_json::json!([[2, 0], [1]]));
        prepare_generation_metadata(&mut cli).unwrap();
        cli.child_worker = false;
        for (sequence, rows) in [
            (1, serde_json::json!([[2, 0], [1]])),
            (0, serde_json::json!([[0], [3]])),
            (0, serde_json::json!([[0, 0], [1]])),
            (0, serde_json::json!([null, [1]])),
        ] {
            write(sequence, rows);
            assert!(prepare_generation_metadata(&mut cli).is_err());
        }
    }

    #[test]
    fn temporal_clip_policy_is_checked_and_locked_before_capture() {
        let out = tempfile::tempdir().unwrap();
        let flags = [
            "--temporal-clip",
            r#"{"interval_ms":{"uniform":[33,125]}}"#,
            "--indoor-camera",
            r#"{"duration_seconds":4}"#,
            "--playback-steps",
            "8",
            "--seed",
            "42",
        ];
        let mut cli = indoor(&flags);
        assert_eq!(cli.ov_mode, bevy_zeroverse::app::OvoxelMode::Disabled);
        cli.output = out.path().to_owned();
        prepare_generation_metadata(&mut cli).unwrap();
        let saved: serde_json::Value = serde_json::from_slice(
            &std::fs::read(out.path().join("generation_config.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            saved["temporal_clip"]["interval_ms"]["uniform"],
            serde_json::json!([33., 125.])
        );
        let mut resumed = indoor(&flags);
        resumed.output = out.path().to_owned();
        resumed.resume = true;
        prepare_generation_metadata(&mut resumed).unwrap();
        resumed.temporal_clip.as_mut().unwrap().interval_ms.uniform[1] = 200.;
        assert!(prepare_generation_metadata(&mut resumed).is_err());
        resumed.temporal_clip.as_mut().unwrap().interval_ms.uniform[1] = 600.;
        assert!(
            prepare_generation_metadata(&mut resumed)
                .unwrap_err()
                .to_string()
                .contains("longest temporal_clip")
        );
    }

    #[test]
    fn dynamic_scene_and_furnishing_overrides_are_part_of_the_archive_resume_contract() {
        use bevy_zeroverse::app::OvoxelMode;
        let bare = Cli::parse_from(["zeroverse_gen", "--output", "unused", "--dynamic-scene"]);
        assert_eq!(bare.scene_type, ZeroverseSceneType::ProceduralIndoor);
        assert_eq!((bare.workers, bare.cameras, bare.chunk_size), (1, 4, 4));
        assert_eq!(bare.effective_color_codec(), ColorCodec::Raw);
        assert_eq!(bare.ov_mode, OvoxelMode::Disabled);
        assert_eq!(indoor(&[]).ov_mode, OvoxelMode::CpuAsync);
        let mut incompatible = indoor(&["--dynamic-scene", "--ov-mode", "cpu-async"]);
        assert!(
            prepare_generation_metadata(&mut incompatible)
                .unwrap_err()
                .to_string()
                .contains("static geometry")
        );
        let dir = tempfile::tempdir().unwrap();
        let mut cli = indoor(&[
            "--dynamic-scene",
            "--human-motion",
            "false",
            "--indoor-motion",
            r#"{"light_change_fraction":0}"#,
        ]);
        cli.output = dir.path().to_owned();
        prepare_generation_metadata(&mut cli).unwrap();
        let receipt: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.path().join("generation_config.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(receipt["dynamic_scene"], true);
        assert_eq!(receipt["human_motion"], "false");
        assert_eq!(receipt["indoor_motion"], r#"{"light_change_fraction":0}"#);
        cli.resume = true;
        prepare_generation_metadata(&mut cli).unwrap();
        cli.dynamic_scene = false;
        assert!(prepare_generation_metadata(&mut cli).is_err());
        cli.dynamic_scene = true;
        cli.indoor_motion = None;
        assert!(prepare_generation_metadata(&mut cli).is_err());
    }

    #[test]
    fn rgb_gizmos_are_part_of_the_archive_resume_contract() {
        let dir = tempfile::tempdir().unwrap();
        let mut cli = indoor(&["--rgb-object-obbs", "--color-codec", "raw"]);
        cli.output = dir.path().to_path_buf();
        prepare_generation_metadata(&mut cli).unwrap();
        let receipt: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.path().join("generation_config.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(receipt["rgb_gizmos"]["object_obbs"], true);
        cli.resume = true;
        prepare_generation_metadata(&mut cli).unwrap();
        cli.rgb_gizmos.object_obbs = false;
        assert!(prepare_generation_metadata(&mut cli).is_err());
    }

    #[test]
    fn hdr_capture_and_resume_share_the_configured_rgb_curve() {
        let dir = tempfile::tempdir().unwrap();
        let mut cli = indoor(&["--hdr", "--tonemapping", "linear", "--color-codec", "raw"]);
        let scene = GenConfig {
            hdr: cli.hdr,
            tonemapping: cli.tonemapping,
            ..Default::default()
        }
        .scene_config();
        assert_eq!(scene.tonemapping, RgbTonemapping::Linear);
        assert!(scene.hdr);
        cli.output = dir.path().to_owned();
        prepare_generation_metadata(&mut cli).unwrap();
        let receipt: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.path().join("generation_config.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(receipt["tonemapping"], "linear");
        assert_eq!(receipt["hdr"], true);
        assert!(receipt["color"].as_str().unwrap().contains("unbounded"));
        cli.resume = true;
        prepare_generation_metadata(&mut cli).unwrap();
        cli.tonemapping = RgbTonemapping::AgX;
        assert!(prepare_generation_metadata(&mut cli).is_err());
    }

    #[test]
    fn schematic_gizmo_scale_cli_rejects_invalid_sizes() {
        assert_eq!(indoor(&[]).schematic_camera_gizmo_scale, 1.);
        assert_eq!(
            indoor(&["--schematic", "--schematic-camera-gizmo-scale", "0.5"])
                .schematic_camera_gizmo_scale,
            0.5
        );
        for value in ["0", "0.09", "4.1", "NaN", "inf"] {
            assert!(
                Cli::try_parse_from([
                    "zeroverse_gen",
                    "--output",
                    "unused",
                    "--schematic-camera-gizmo-scale",
                    value
                ])
                .is_err()
            );
        }
    }

    #[test]
    fn indoor_cli_defaults_to_four_connected_views_and_preserves_explicit_counts() {
        let config = indoor(&[]);
        assert_eq!(config.cameras, 4);
        assert_eq!(config.workers, 1);
        assert_eq!(config.chunk_size, 4);
        assert_eq!(config.indoor_layout, IndoorLayout::Mixed);
        assert_eq!((config.width, config.height), (256, 256));
        assert_eq!(config.ssaa_factor, 0);
        assert_eq!(indoor(&["--ssaa-factor", "2"]).ssaa_factor, 2);
        assert_eq!(config.playback_steps, 1);
        assert_eq!(config.indoor_density, 0.65);
        assert_eq!(config.indoor_human_density, 0.25);
        assert!(config.human_motion.is_none());
        assert_eq!(
            indoor(&["--indoor-layout", "all"]).indoor_layout,
            IndoorLayout::Mixed
        );
        assert_eq!(indoor(&["--playback-steps", "3"]).playback_steps, 3);
        assert_eq!(indoor(&["--cameras", "2"]).cameras, 2);
        let legacy = Cli::parse_from(["zeroverse_gen", "--output", "unused"]);
        assert_eq!(legacy.cameras, 1);
        assert_eq!(legacy.workers, 16);
        assert_eq!(legacy.chunk_size, 512);
    }

    fn indoor(arguments: &[&str]) -> Cli {
        Cli::parse_from(
            [
                "zeroverse_gen",
                "--output",
                "unused",
                "--scene-type",
                "procedural-indoor",
                "--samples",
                "1000",
            ]
            .into_iter()
            .chain(arguments.iter().copied()),
        )
    }

    #[test]
    fn renderer_upgrade_rejects_resume_without_changing_readers() {
        let current = serde_json::json!({"capture_engine": bevy_zeroverse::CAPTURE_ENGINE_IDENTITY, "base_seed": 7});
        assert!(verify_generation_contract(&current, &current).is_ok());
        let mut legacy = current.clone();
        legacy.as_object_mut().unwrap().remove("capture_engine");
        assert!(
            verify_generation_contract(&legacy, &current)
                .unwrap_err()
                .to_string()
                .contains("capture engine")
        );
        let incompatible = serde_json::json!({"capture_engine": "old renderer", "base_seed": 7});
        assert!(verify_generation_contract(&incompatible, &current).is_err());
        let changed_seed = serde_json::json!({"capture_engine": bevy_zeroverse::CAPTURE_ENGINE_IDENTITY, "base_seed": 8});
        assert!(verify_generation_contract(&changed_seed, &current).is_err());
    }

    #[test]
    fn default_cap_only_applies_to_finite_indoor_process_jobs() {
        assert_eq!(effective_process_cap(&indoor(&[])).unwrap(), 256);
        assert_eq!(
            effective_process_cap(&indoor(&["--per-process=false"])).unwrap(),
            0
        );
        assert_eq!(
            effective_process_cap(&indoor(&["--max-scenes-per-process", "0"])).unwrap(),
            0
        );
        assert_eq!(
            effective_process_cap(&indoor(&["--scenes-per-child", "3"])).unwrap(),
            3
        );
        assert!(
            effective_process_cap(&indoor(&[
                "--max-scenes-per-process",
                "3",
                "--per-process=false"
            ]))
            .is_err()
        );
        let legacy = Cli::parse_from(["zeroverse_gen", "--output", "unused", "--samples", "1000"]);
        assert_eq!(effective_process_cap(&legacy).unwrap(), 0);
        let unbounded = Cli::parse_from([
            "zeroverse_gen",
            "--output",
            "unused",
            "--scene-type",
            "procedural-indoor",
            "--per-process=false",
        ]);
        assert_eq!(effective_process_cap(&unbounded).unwrap(), 0);
    }
}
