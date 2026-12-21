#![recursion_limit = "256"]
use std::{
    io::IsTerminal,
    net::{SocketAddr, UdpSocket},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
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
    progress::{ProgressMessage, ProgressTracker},
    tui::{ProgressSource, UiConfig, spawn_tui},
};

#[path = "zeroverse_gen/plan.rs"]
mod plan;
#[path = "zeroverse_gen/process_pool.rs"]
mod process_pool;
#[path = "zeroverse_gen/supervisor.rs"]
mod supervisor;
#[path = "zeroverse_gen/worker.rs"]
mod worker;
#[cfg(test)]
use plan::verify_generation_contract;
use plan::{Plan, prepare_generation_metadata};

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

    /// Abort a per-process run after this many seconds without new samples or
    /// written chunks in any one worker, including startup and teardown (0 disables).
    #[arg(long, default_value_t = 0)]
    worker_stall_secs: u64,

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
    let Plan {
        mut config,
        jobs,
        process_cap,
    } = prepare_generation_metadata(&mut cli)?;
    let write_mode = config.write_mode;
    let compression = config.compression;
    let (base_sample_offset, base_chunk_offset) = (config.sample_offset, config.chunk_offset);
    let enable_ui = !cli.no_ui && std::io::stdout().is_terminal();
    let ui_refresh = Duration::from_millis(cli.ui_refresh_ms.max(50));
    let ui_config = build_ui_config(
        &cli,
        write_mode,
        base_sample_offset,
        base_chunk_offset,
        compression,
    );

    // Spawn one process per worker if requested (outer orchestrator only).
    if let Some(jobs) = jobs {
        supervisor::run(&cli, jobs, process_cap, ui_config, enable_ui, ui_refresh)?;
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
        )?);
    }

    let mut tui_handle = None;
    let tui_stop = Arc::new(AtomicBool::new(false));
    if enable_ui && let Some(tracker) = progress_tracker.clone() {
        tui_handle = Some(spawn_tui(
            ui_config,
            ProgressSource::Tracker(tracker),
            tui_stop.clone(),
            ui_refresh,
        ));
    }

    config.progress = progress_tracker;
    config.enable_ui = enable_ui;
    let result = run_chunk_generation(config);

    reporter_stop.store(true, Ordering::Release);
    if let Some(handle) = reporter_handle {
        handle.thread().unpark();
        let _ = handle.join();
    }
    tui_stop.store(true, Ordering::Release);
    if let Some(handle) = tui_handle {
        handle.thread().unpark();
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

fn spawn_progress_reporter(
    addr: SocketAddr,
    tracker: Arc<ProgressTracker>,
    worker_id: usize,
    job_id: usize,
    stop: Arc<AtomicBool>,
    interval: Duration,
) -> Result<thread::JoinHandle<()>> {
    let socket = UdpSocket::bind("127.0.0.1:0").context("bind worker progress socket")?;
    socket
        .set_nonblocking(true)
        .context("configure worker progress socket")?;
    Ok(thread::spawn(move || {
        let interval = interval.max(Duration::from_millis(50));
        loop {
            let done = stop.load(Ordering::Acquire);
            send_progress(&socket, addr, worker_id, job_id, &tracker, done);
            if done {
                break;
            }
            thread::park_timeout(interval);
        }
    }))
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
            worker::append_rgb_gizmo_args(&mut cmd, &requested);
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
