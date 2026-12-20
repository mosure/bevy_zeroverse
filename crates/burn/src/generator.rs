use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{Context, Result};
use bevy_zeroverse::scene::procedural_indoor::layout::IndoorLayout;
use bevy_zeroverse::{app::BevyZeroverseConfig, render::RenderMode, scene::ZeroverseSceneType};

use crate::{
    chunk::{ColorCodec, discover_chunks, load_chunk},
    compression::Compression,
    progress::ProgressTracker,
};

pub mod admission;
mod capture;
mod runtime;
mod validation;
mod writer;
use admission::{CaptureControl, CaptureRequest};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteMode {
    Chunk,
    Fs,
}

pub use bevy_zeroverse_capture::temporal::{ClipKey, ClipStart, IntervalMs, TemporalClip};

#[derive(Clone, Debug)]
pub struct GenConfig {
    pub output: PathBuf,
    pub workers: usize,
    pub chunk_size: usize,
    pub samples: usize,
    pub sample_offset: usize,
    /// Explicit per-room requests in global sample-index order. Multiple entries can capture the same seed.
    pub capture_requests: Option<Arc<[CaptureRequest]>>,
    pub chunk_offset: usize,
    pub playback_step: f32,
    pub playback_steps: u32,
    /// Optional metric cadence and start distribution, keyed by seed and global sample index.
    pub temporal_clip: Option<TemporalClip>,
    /// Trajectory easing on the metric clip clock. Still maps normalized time linearly.
    pub playback_mode: bevy_zeroverse::camera::PlaybackMode,
    pub scene_type: ZeroverseSceneType,
    pub asset_root: Option<PathBuf>,
    pub compression: Compression,
    pub color_codec: ColorCodec,
    pub render_modes: Vec<RenderMode>,
    pub timeout_secs: u64,
    pub width: u32,
    pub height: u32,
    /// 0: Auto (2× below 1280×720 pixels); 1: off; 2/3/4: fixed linear scale.
    /// Numeric labels keep exact final pixel-center rays for every setting.
    pub ssaa_factor: u32,
    pub seed: Option<u64>,
    pub indoor_layout: IndoorLayout,
    pub indoor_density: f32,
    pub indoor_human_density: f32,
    /// Bounded CPU lookahead for consecutive indoor captures.
    pub indoor_prefetch: bool,
    /// Maximum future CPU rooms (1..=4); each adds staging memory.
    pub indoor_prefetch_depth: usize,
    /// Enable the shared indoor preset (fast people, furnishings, lights, screens and RGB sensor effects).
    pub dynamic_scene: bool,
    pub indoor_motion: Option<String>,
    pub human_motion: Option<String>,
    pub indoor_camera: Option<String>,
    pub indoor_appearance: Option<String>,
    /// Per-table loose-clutter distribution JSON.
    pub indoor_clutter: Option<String>,
    /// Presentation-only drawings embedded in the RGB attachment.
    pub rgb_gizmos: bevy_zeroverse::camera::gizmo::RgbGizmos,
    /// Request HDR RGB capture independently of any attached display.
    pub hdr: bool,
    pub tonemapping: bevy_zeroverse::render::color::RgbTonemapping,
    pub rgb_sensor: Option<crate::sensor::SensorSettings>,
    pub indoor_gi_rays: u32,
    pub annotation_glass: bevy_zeroverse::render::glass::AnnotationGlass,
    pub indoor_quality: bevy_zeroverse::scene::procedural_indoor::IndoorQuality,
    pub rotation_augmentation: bool,
    pub cameras: usize,
    pub enable_ui: bool,
    pub write_mode: WriteMode,
    /// Export metric schematic JSON, SVG and PNG sidecars for each capture step.
    pub export_schematic: bool,
    /// Camera glyph size in schematic sidecars (0.1..=4, default 1).
    pub schematic_camera_gizmo_scale: f32,
    pub export_ovoxel: bool,
    pub ov_mode: bevy_zeroverse::app::OvoxelMode,
    pub ov_resolution: u32,
    pub ov_max_output_voxels: u32,
    pub main_thread_app: bool,
    pub progress: Option<Arc<ProgressTracker>>,
}

impl Default for GenConfig {
    fn default() -> Self {
        Self {
            output: PathBuf::from("./output"),
            workers: 1,
            chunk_size: 256,
            samples: 0,
            sample_offset: 0,
            capture_requests: None,
            chunk_offset: 0,
            playback_step: 0.05,
            playback_steps: 5,
            temporal_clip: None,
            playback_mode: bevy_zeroverse::camera::PlaybackMode::Still,
            scene_type: ZeroverseSceneType::SemanticRoom,
            asset_root: None,
            compression: Compression::default(),
            color_codec: ColorCodec::Jpeg,
            render_modes: vec![RenderMode::Color],
            timeout_secs: 120,
            width: 256,
            height: 256,
            ssaa_factor: 0,
            seed: None,
            indoor_layout: IndoorLayout::Mixed,
            indoor_density: 0.65,
            indoor_human_density: 0.25,
            indoor_prefetch: true,
            indoor_prefetch_depth: 3,
            dynamic_scene: false,
            indoor_motion: None,
            human_motion: None,
            indoor_camera: None,
            indoor_appearance: None,
            indoor_clutter: None,
            rgb_gizmos: Default::default(),
            hdr: false,
            tonemapping: Default::default(),
            rgb_sensor: None,
            indoor_gi_rays: 256,
            annotation_glass: Default::default(),
            indoor_quality: Default::default(),
            rotation_augmentation: false,
            cameras: 1,
            enable_ui: false,
            write_mode: WriteMode::Chunk,
            export_schematic: false,
            schematic_camera_gizmo_scale: 1.,
            export_ovoxel: false,
            ov_mode: bevy_zeroverse::app::OvoxelMode::CpuAsync,
            ov_resolution: 128,
            ov_max_output_voxels: bevy_zeroverse::ovoxel::GPU_DEFAULT_MAX_OUTPUT_VOXELS,
            main_thread_app: false,
            progress: None,
        }
    }
}

impl GenConfig {
    /// Canonical scene policy shared by archive and GPU transports. Runtime and
    /// export-only settings remain outside Bevy's scene identity.
    pub fn scene_config(&self) -> BevyZeroverseConfig {
        let mut scene = zeroverse_config_from_gen(
            self.render_modes.clone(),
            self.cameras,
            self.width,
            self.height,
            self.playback_step,
            self.playback_steps,
            self.scene_type.clone(),
            if self.export_ovoxel {
                self.ov_mode
            } else {
                bevy_zeroverse::app::OvoxelMode::Disabled
            },
            self.ov_resolution,
            self.ov_max_output_voxels,
        );
        scene.indoor_seed = self
            .capture_requests
            .as_ref()
            .and_then(|r| r.get(self.sample_offset))
            .map(|r| r.seed)
            .or_else(|| self.seed.map(|s| s.wrapping_add(self.sample_offset as u64)));
        scene.temporal_clip = self.temporal_clip;
        if self.temporal_clip.is_some() {
            scene.playback_mode = self.playback_mode;
            scene.playback_step = 0.;
        }
        scene.ssaa_factor = self.ssaa_factor;
        scene.rgb_gizmos = self.rgb_gizmos;
        scene.hdr = self.hdr;
        scene.tonemapping = self.tonemapping;
        scene.schematic_camera_gizmo_scale = self.schematic_camera_gizmo_scale;
        scene.indoor_layout = self.indoor_layout;
        scene.indoor_density = self.indoor_density;
        scene.indoor_human_density = self.indoor_human_density;
        scene.dynamic_scene = self.dynamic_scene;
        scene.indoor_motion = self.indoor_motion.clone();
        scene.human_motion = self.human_motion.clone();
        scene.indoor_camera = self.indoor_camera.clone();
        scene.indoor_appearance = self.indoor_appearance.clone();
        scene.indoor_clutter = self.indoor_clutter.clone();
        scene.indoor_gi_rays = self.indoor_gi_rays;
        scene.indoor_quality = self.indoor_quality;
        scene.annotation_glass = self.annotation_glass;
        scene.rotation_augmentation = self.rotation_augmentation;
        scene
    }
    /// Full-quality multi-view indoor capture with automatic bounded scheduling.
    /// Three 512×512 views, one timestep, lossless RGB and geometric annotations.
    /// Change scene/content/output requirements as needed; no performance tuning
    /// or reduced-quality profile is required to use the capture pipeline.
    pub fn indoor(output: impl Into<PathBuf>, samples: usize) -> Self {
        Self {
            output: output.into(),
            samples,
            scene_type: ZeroverseSceneType::ProceduralIndoor,
            width: 512,
            height: 512,
            cameras: 3,
            playback_steps: 1,
            playback_step: 0.0,
            // Bound the two capture/export batches instead of accumulating
            // hundreds of multi-view float32 samples in each batch.
            chunk_size: 4,
            color_codec: ColorCodec::Raw,
            render_modes: vec![
                RenderMode::Color,
                RenderMode::Depth,
                RenderMode::Normal,
                RenderMode::Position,
                RenderMode::Semantic,
                RenderMode::CoVisibility,
            ],
            ov_mode: bevy_zeroverse::app::OvoxelMode::Disabled,
            ..Self::default()
        }
    }
}

/// Validate the capture contract before starting a GPU process or writing data.
pub fn validate_gen_config(config: &GenConfig) -> Result<()> {
    anyhow::ensure!(
        config.sample_offset < usize::MAX
            && config.sample_offset.checked_add(config.samples).is_some(),
        "sample range exceeds the addressable index space"
    );
    if let Some(requests) = &config.capture_requests {
        anyhow::ensure!(
            config.scene_type == ZeroverseSceneType::ProceduralIndoor
                && config.samples > 0
                && config
                    .sample_offset
                    .checked_add(config.samples)
                    .is_some_and(|end| end <= requests.len()),
            "capture request list must cover every requested global sample index in a finite indoor dataset"
        );
        for (sequence, request) in requests.iter().enumerate() {
            anyhow::ensure!(
                request.sequence == sequence,
                "expected capture request sequence {sequence}, got {}",
                request.sequence
            );
            request
                .validate(config.cameras, config.playback_steps as usize)
                .map_err(anyhow::Error::msg)?;
        }
    }
    anyhow::ensure!(
        !config.export_schematic || config.scene_type == ZeroverseSceneType::ProceduralIndoor,
        "schematic export requires procedural-indoor"
    );
    anyhow::ensure!(
        (1..=4).contains(&config.indoor_prefetch_depth),
        "indoor_prefetch_depth must be in 1..=4"
    );
    anyhow::ensure!(
        !config.export_ovoxel || config.ov_mode != bevy_zeroverse::app::OvoxelMode::Disabled,
        "export_ovoxel requires an enabled ov_mode"
    );
    let scene = config.scene_config();
    scene
        .validate_readback_config()
        .map_err(anyhow::Error::msg)?;
    anyhow::ensure!(
        !(config.dynamic_scene || config.indoor_motion.is_some())
            || config.scene_type == ZeroverseSceneType::ProceduralIndoor,
        "dynamic scenes and furnishing motion require procedural_indoor"
    );
    if config.scene_type != ZeroverseSceneType::ProceduralIndoor {
        if let Some(json) = &config.indoor_camera {
            let settings =
                bevy_zeroverse::scene::procedural_indoor::cameras::CameraSettings::parse(json)
                    .map_err(anyhow::Error::msg)?;
            anyhow::ensure!(
                settings.formats.is_none(),
                "native camera formats require procedural_indoor"
            );
        }
        anyhow::ensure!(
            config.indoor_clutter.is_none(),
            "indoor_clutter requires procedural_indoor"
        );
        anyhow::ensure!(
            config.indoor_appearance.is_none(),
            "indoor_appearance requires procedural_indoor"
        );
    }
    if let Some(sensor) = &config.rgb_sensor {
        sensor.validate()?;
        anyhow::ensure!(
            config.scene_type == ZeroverseSceneType::ProceduralIndoor
                && config.render_modes.contains(&RenderMode::Color),
            "rgb_sensor requires procedural_indoor RGB captures"
        );
        anyhow::ensure!(
            sensor.jpeg_quality.is_none() || config.color_codec == ColorCodec::Raw,
            "rgb_sensor JPEG requires raw color storage to avoid double compression"
        );
    }
    if let Some(policy) = scene.effective_human_motion().map_err(anyhow::Error::msg)? {
        anyhow::ensure!(
            config.scene_type == ZeroverseSceneType::ProceduralIndoor,
            "human motion requires procedural_indoor"
        );
        policy.check_runtime().map_err(anyhow::Error::msg)?;
    }
    anyhow::ensure!(
        !config.render_modes.is_empty()
            && config
                .render_modes
                .iter()
                .enumerate()
                .all(|(index, mode)| !config.render_modes[..index].contains(mode)),
        "render_modes must be nonempty and contain no duplicates"
    );
    anyhow::ensure!(
        config.workers > 0 && config.chunk_size > 0,
        "workers and chunk_size must be positive"
    );
    // Legacy zeroverse_config_from_gen normalizes zero cameras to one.
    anyhow::ensure!(config.cameras > 0, "cameras must be positive");
    anyhow::ensure!(config.timeout_secs > 0, "timeout must be positive");
    if config.scene_type == ZeroverseSceneType::ProceduralIndoor {
        anyhow::ensure!(
            config.workers == 1,
            "procedural_indoor requires one capture worker per app to preserve seed/index ordering; use CLI --per-process=true for parallel generation"
        );
    }
    Ok(())
}

pub fn resume_offsets(
    output: impl AsRef<Path>,
    write_mode: WriteMode,
    _chunk_size: usize,
) -> Result<(usize, usize)> {
    let output = output.as_ref();
    if !output.exists() {
        return Ok((0, 0));
    }

    match write_mode {
        WriteMode::Fs => {
            let mut indices = Vec::new();
            for entry in fs::read_dir(output)? {
                let entry = entry?;
                if !entry.file_type()?.is_dir() {
                    continue;
                }
                if let Some(stem) = entry.file_name().to_str()
                    && let Ok(idx) = stem.parse::<usize>()
                {
                    anyhow::ensure!(
                        entry.path().join("meta.safetensors").is_file(),
                        "incomplete sample directory {}; recover or remove it before resuming",
                        entry.path().display()
                    );
                    indices.push(idx);
                }
            }
            indices.sort_unstable();
            anyhow::ensure!(
                indices.iter().copied().eq(0..indices.len()),
                "sample directory indices are not contiguous from zero"
            );
            let sample_offset = indices.len();
            Ok((sample_offset, sample_offset))
        }
        WriteMode::Chunk => {
            let chunks = discover_chunks(output)?;
            let mut sample_offset = 0usize;
            for (index, path) in chunks.iter().enumerate() {
                let stored_index = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .and_then(|s| s.split('.').next())
                    .and_then(|s| s.parse::<usize>().ok());
                anyhow::ensure!(
                    stored_index == Some(index),
                    "chunk indices must be contiguous from zero: {}",
                    path.display()
                );
                let count = load_chunk(path)?.len();
                anyhow::ensure!(
                    count > 0,
                    "cannot resume from empty chunk {}",
                    path.display()
                );
                sample_offset = sample_offset
                    .checked_add(count)
                    .context("sample count overflow")?;
            }
            Ok((sample_offset, chunks.len()))
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn zeroverse_config_from_gen(
    render_modes: Vec<RenderMode>,
    cameras: usize,
    width: u32,
    height: u32,
    playback_step: f32,
    playback_steps: u32,
    scene_type: ZeroverseSceneType,
    ov_mode: bevy_zeroverse::app::OvoxelMode,
    ov_resolution: u32,
    ov_max_output_voxels: u32,
) -> BevyZeroverseConfig {
    BevyZeroverseConfig {
        headless: true,
        image_copiers: true,
        editor: false,
        keybinds: false,
        press_esc_close: false,
        playback_mode: bevy_zeroverse::camera::PlaybackMode::Still,
        num_cameras: cameras.max(1),
        render_mode: render_modes.first().cloned().unwrap_or(RenderMode::Color),
        render_modes,
        width: width as f32,
        height: height as f32,
        playback_step,
        playback_steps,
        depth_format: if scene_type == ZeroverseSceneType::ProceduralIndoor {
            bevy_zeroverse::render::depth::DepthFormat::Linear
        } else {
            bevy_zeroverse::render::depth::DepthFormat::Normalized
        },
        scene_type,
        ovoxel_mode: ov_mode,
        ovoxel_resolution: ov_resolution,
        ovoxel_max_output_voxels: ov_max_output_voxels,
        ..Default::default()
    }
}

#[cfg(test)]
mod recovery_tests;

/// Run headless generation with persistent workers in the current process.
pub fn run_chunk_generation(config: GenConfig) -> Result<()> {
    validate_archive_requests(&config)?;
    runtime::generate(config, None)
}

/// Generate with interruptible room-level admission and terminal publication
/// receipts. CPU lookahead continues; idle GPU preflight is disabled.
/// Controlled runs require one worker, explicit indoor seeds and one room per
/// archive transaction, so credit replenishment cannot deadlock a partial batch.
/// A cancelled run drains admitted exports and joins its renderer/writer.
/// Completion stops the process-owned live renderer; use a fresh process for
/// another run. Keep one run open with credits/hold for successive inventory waves.
pub fn run_chunk_generation_controlled(
    config: GenConfig,
    control: Arc<CaptureControl>,
) -> Result<()> {
    validate_archive_requests(&config)?;
    anyhow::ensure!(
        config.workers == 1
            && config.chunk_size == 1
            && (config.seed.is_some() || config.capture_requests.is_some())
            && config.scene_type == ZeroverseSceneType::ProceduralIndoor,
        "controlled generation requires seeded procedural_indoor, one worker and chunk_size=1"
    );
    crate::dataset::ensure_live_renderer_available()?;
    control.start()?;
    if control.snapshot().cancelled {
        // A pre-cancelled run needs no GPU/device/model initialization, including
        // main-thread renderers. Still emit the first request's terminal receipt.
        let request = config
            .capture_requests
            .as_ref()
            .map(|rows| rows[config.sample_offset].clone())
            .unwrap_or_else(|| {
                CaptureRequest::new(
                    config.sample_offset,
                    config
                        .seed
                        .unwrap()
                        .wrapping_add(config.sample_offset as u64),
                )
            });
        let _ = control.acquire(request)?;
        return Ok(());
    }
    runtime::generate(config, Some(control))
}

fn validate_archive_requests(config: &GenConfig) -> Result<()> {
    validate_gen_config(config)?;
    if let Some(requests) = &config.capture_requests {
        for request in requests
            .iter()
            .filter(|r| r.output_cameras_by_timestep.is_some())
        {
            anyhow::ensure!(
                request
                    .output_plan(config.cameras, config.playback_steps as usize)
                    .map_err(anyhow::Error::msg)?
                    .is_none(),
                "output camera selection requires GPU RGB capture"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod flow_tests {
    use super::*;

    #[test]
    fn schematic_gizmo_scale_rejects_invalid_direct_api_values_before_capture() {
        let mut config = GenConfig::indoor("unused-test-output", 17);
        for value in [0., 0.09, 4.1, f32::NAN, f32::INFINITY] {
            config.schematic_camera_gizmo_scale = value;
            assert!(
                validate_gen_config(&config)
                    .unwrap_err()
                    .to_string()
                    .contains("gizmo scale")
            );
        }
        for value in [0.1, 1., 4.] {
            config.schematic_camera_gizmo_scale = value;
            validate_gen_config(&config).unwrap();
        }
    }

    #[test]
    fn indoor_constructor_keeps_quality_and_bounds_multiview_batches() {
        let config = GenConfig::indoor("unused-test-output", 17);
        validate_gen_config(&config).unwrap();
        assert_eq!((config.cameras, config.width, config.height), (3, 512, 512));
        assert_eq!(config.playback_steps, 1);
        assert!(config.indoor_quality.shadows());
        assert!(config.indoor_quality.ssao());
        assert!(config.indoor_quality.diffuse_gi());
        assert!(config.indoor_quality.specular_transmission());
        assert_eq!(config.indoor_gi_rays, GenConfig::default().indoor_gi_rays);
        assert_eq!(
            config.indoor_human_density,
            GenConfig::default().indoor_human_density
        );
        assert_eq!(config.color_codec, ColorCodec::Raw);
        assert_eq!(config.chunk_size, 4);
        assert!(config.human_motion.is_none());
    }
}
