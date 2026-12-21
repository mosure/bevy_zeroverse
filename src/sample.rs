pub(crate) mod camera_activity;
pub use camera_activity::CaptureRenderWork;
pub mod failure;
#[cfg(not(target_arch = "wasm32"))]
pub mod gpu;
#[cfg(not(target_arch = "wasm32"))]
mod ground_truth_decode;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod native_readback;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod render_settling;
#[cfg(all(test, not(target_arch = "wasm32")))]
use ground_truth_decode::unpack_ground_truth;
pub mod qualification;
mod readiness;
pub use readiness::{CaptureBlocker, CaptureReadiness};

/// Consumers of the scene preparation barrier must observe this frame's state,
/// including a regeneration that invalidated the preceding scene's readiness.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct CaptureReadinessUpdate;

use bevy::prelude::*;

use crate::{
    annotation::{
        obb::{ObbTracked, ObjectObb},
        pose::HumanPose,
    },
    app::BevyZeroverseConfig,
    camera::{Playback, PlaybackMode},
    io::{channels, image_copy::ImageCopier},
    ovoxel::{OvoxelExport, OvoxelVolume},
    render::RenderMode,
    scene::{RegenerateSceneEvent, SceneAabb, SceneAabbNode},
};
use bevy_burn_human::BurnHumanAssets;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct View {
    /// Actual captured sensor calibration (pinhole or angular fisheye).
    /// Absent in legacy archives.
    #[serde(default)]
    pub calibration: Option<bevy_zeroverse_capture::calibration::CameraCalibration>,
    /// Capture timeline in seconds only when an explicit clip duration is assigned.
    #[serde(default)]
    pub time_seconds: Option<f32>,
    /// Parameter supplied to scene trajectories after the playback easing map.
    #[serde(default)]
    pub trajectory_progress: Option<f32>,
    pub color: Vec<u8>,
    pub depth: Vec<u8>,
    pub normal: Vec<u8>,
    pub semantic: Vec<u8>,
    /// RGBA f32: forward pixel displacement (right/down), valid, target-visible.
    #[serde(default)]
    pub optical_flow: Vec<u8>,
    /// Same forward correspondence in normalized image coordinates (dx/width, dy/height).
    #[serde(default)]
    pub motion_vectors: Vec<u8>,
    /// RGBA f32: other-camera membership bitmask, popcount, source-valid, zero.
    #[serde(default)]
    pub co_visibility: Vec<u8>,
    /// RGBA f32: world position affine-normalized by Sample::aabb, plus hit alpha.
    /// Visible geometry outside the reconstruction region can be outside [0, 1].
    pub position: Vec<u8>,
    pub world_from_view: [[f32; 4]; 4],
    /// Vertical pinhole FOV, or fisheye angular diameter, in radians. Use
    /// `calibration` for projection; the latter is not a perspective FOV.
    pub fovy: f32,
    pub near: f32,
    pub far: f32,
    pub time: f32,
}

impl View {
    /// Field names and flags in native camera archive order. Empty planes
    /// are included so optional modalities never shift a later flag.
    pub const RASTER_MODES: [(&'static str, RenderMode); 8] = [
        ("color", RenderMode::Color),
        ("depth", RenderMode::Depth),
        ("normal", RenderMode::Normal),
        ("semantic", RenderMode::Semantic),
        ("position", RenderMode::Position),
        ("optical_flow", RenderMode::OpticalFlow),
        ("motion_vectors", RenderMode::MotionVectors),
        ("co_visibility", RenderMode::CoVisibility),
    ];

    /// Borrow a packed raster without cloning the view. Unrequested planes
    /// are empty. Use the calibrated image size for this specific camera.
    pub fn raster(&self, mode: &RenderMode) -> &[u8] {
        match mode {
            RenderMode::Color => &self.color,
            RenderMode::Depth => &self.depth,
            RenderMode::Normal => &self.normal,
            RenderMode::Semantic => &self.semantic,
            RenderMode::Position => &self.position,
            RenderMode::OpticalFlow => &self.optical_flow,
            RenderMode::MotionVectors => &self.motion_vectors,
            RenderMode::CoVisibility => &self.co_visibility,
        }
    }

    /// Access the owned plane for decoding or replacing a capture.
    pub fn raster_mut(&mut self, mode: &RenderMode) -> &mut Vec<u8> {
        match mode {
            RenderMode::Color => &mut self.color,
            RenderMode::Depth => &mut self.depth,
            RenderMode::Normal => &mut self.normal,
            RenderMode::Semantic => &mut self.semantic,
            RenderMode::Position => &mut self.position,
            RenderMode::OpticalFlow => &mut self.optical_flow,
            RenderMode::MotionVectors => &mut self.motion_vectors,
            RenderMode::CoVisibility => &mut self.co_visibility,
        }
    }

    pub fn image_size(&self, legacy: [u32; 2]) -> [u32; 2] {
        self.calibration.as_ref().map_or(legacy, |c| c.image_size)
    }
}

/// Return the independent hit bit of an RGBA position pixel. Geometry outside
/// the reconstruction region can have negative coordinates. A hit can also be
/// exactly at the minimum corner. Reject non-finite XYZ and non-binary alpha.
#[inline]
pub fn checked_position_hit([x, y, z, alpha]: [f32; 4]) -> Option<u8> {
    (x.is_finite() && y.is_finite() && z.is_finite() && (alpha == 0. || alpha == 1.))
        .then_some(u8::from(alpha == 1.))
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ObjectObbSample {
    /// Indoor manifest instance ID; absent for legacy untracked identities.
    #[serde(default)]
    pub instance_id: Option<i64>,
    pub center: [f32; 3],
    pub scale: [f32; 3],
    pub rotation: [f32; 4],
    pub class_name: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct HumanPoseSample {
    pub bone_positions: Vec<[f32; 3]>,
    pub bone_rotations: Vec<[f32; 4]>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct OvoxelSample {
    pub coords: Vec<[u32; 3]>,
    pub dual_vertices: Vec<[u8; 3]>,
    pub intersected: Vec<u8>,
    pub base_color: Vec<[u8; 4]>,
    pub semantics: Vec<u16>,
    pub semantic_labels: Vec<String>,
    pub resolution: u32,
    pub aabb: [[f32; 3]; 2],
}

fn coords_sorted(coords: &[[u32; 3]]) -> bool {
    coords.windows(2).all(|w| w[0] <= w[1])
}

/// Precision of geometry attachments before CPU serialization.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AnnotationPrecision {
    #[default]
    Float16Hdr,
    Float32Geometry,
}

#[derive(Clone, Debug, Default, Resource, Serialize, Deserialize, PartialEq)]
pub struct Sample {
    /// Reproduction manifest for the asset-free indoor generator.
    #[serde(default)]
    pub indoor: Option<crate::scene::procedural_indoor::layout::IndoorManifest>,
    #[serde(default)]
    pub color_encoding: crate::render::color::ColorEncoding,
    #[serde(default)]
    pub annotation_precision: AnnotationPrecision,
    /// Shared first-hit policy for all geometric annotation planes.
    #[serde(default)]
    pub annotation_glass: crate::render::glass::AnnotationGlass,
    /// Shared camera ordering, visibility tolerance and additive RGB legend.
    #[serde(default)]
    pub co_visibility_metadata: Option<serde_json::Value>,
    /// Per-sample renderer settings and measured/declared light-transport provenance.
    #[serde(default)]
    pub indoor_render_metadata: Option<serde_json::Value>,
    /// Absent in older and non-supersampled captures (equivalent to factor 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling: Option<crate::render::ssaa::CaptureSampling>,
    pub views: Vec<View>,

    pub view_dim: u32,

    /// World-space reconstruction bounds for the selected region and enclosing shell.
    pub aabb: [[f32; 3]; 2],

    pub object_obbs: Vec<ObjectObbSample>,

    /// Stable scene instance IDs aligned with the human axis in every pose step.
    #[serde(default)]
    pub human_instance_ids: Vec<i64>,

    /// Compatibility alias of the first timestep; use human_pose_steps for clips.
    pub human_poses: Vec<HumanPoseSample>,

    /// Human pose samples per playback step (outer index aligns with timestep).
    pub human_pose_steps: Vec<Vec<HumanPoseSample>>,

    pub human_bone_names: Vec<String>,

    pub human_bone_parents: Vec<i64>,

    /// Optional O-Voxel representation of the scene.
    pub ovoxel: Option<OvoxelSample>,
}

#[derive(Debug, Resource, Reflect)]
#[reflect(Resource)]
pub struct SamplerState {
    /// Seeded clip address and its single metric cadence for capture provenance.
    #[reflect(ignore)]
    pub temporal_clip: Option<(bevy_zeroverse_capture::temporal::ClipKey, f64)>,
    /// Canonical, request-scoped eligibility indexed by captured timestep and logical camera.
    pub rgb_artifact_eligible_cameras_by_timestep:
        Option<bevy_zeroverse_capture::request::CameraRows>,
    /// Optional device RGB projection. This never changes scene or rig generation.
    #[reflect(ignore)]
    pub output_plan: Option<std::sync::Arc<bevy_zeroverse_capture::request::OutputPlan>>,
    pub enabled: bool,
    pub regenerate_scene: bool,
    pub frames: u32,
    pub render_modes: Vec<RenderMode>,
    /// First normalized trajectory state. Ordinary datasets start at zero;
    /// explicit clip samplers may capture a later state without a discarded frame.
    pub start_progress: f32,
    pub step: u32,
    pub timesteps: Vec<f32>,
    pub warmup_frames: u32,
    pub ovoxel_wait_frames: u32,
}

#[derive(Resource, Debug)]
pub struct StartupDelay {
    pub frames: u32,
    pub done: bool,
}

/// A failed capture never emits a partially populated sample.
#[derive(Resource, Default, Debug)]
pub struct CaptureFailure(pub Option<String>);

pub(crate) fn retire_rejected_buffers(world: &mut World) {
    let mut progress = world.resource_mut::<CaptureProgress>();
    debug_assert!(progress.pending.is_none());
    let playback = progress.saved_playback.take();
    progress.identity = None;
    progress.ovoxel_wait_started = None;
    if let Some(playback) = playback {
        world.insert_resource(playback);
    }
    world.resource_mut::<SamplerState>().enabled = false;
    world.insert_resource(Sample::default());
    world.insert_resource(CaptureReadiness::default());
}

/// Native headless polling interval after all capture copies have been encoded.
/// Zero disables backoff; the effective interval is capped at ten milliseconds.
/// Each update services nonblocking mapping callbacks for at most one polling
/// window before returning to the normal application/render schedules.
#[derive(Resource, Clone, Copy, Debug)]
pub struct CapturePollBackoff {
    pub duration: std::time::Duration,
}

impl Default for CapturePollBackoff {
    fn default() -> Self {
        Self {
            duration: std::time::Duration::from_millis(1),
        }
    }
}

impl CapturePollBackoff {
    pub const MAX_WINDOW: std::time::Duration = std::time::Duration::from_millis(10);

    pub fn effective_duration(&self) -> std::time::Duration {
        self.duration.min(Self::MAX_WINDOW)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn pending_delay(
        &self,
        args: &BevyZeroverseConfig,
        enabled: bool,
        pending: Option<u64>,
        failed: bool,
        copiers: impl IntoIterator<Item = CaptureCopyPollState>,
    ) -> std::time::Duration {
        let duration = self.effective_duration();
        if !args.headless || args.editor || !enabled || failed || duration.is_zero() {
            return std::time::Duration::ZERO;
        }
        let Some(id) = pending else {
            return std::time::Duration::ZERO;
        };
        let mut incomplete = false;
        for copier in copiers {
            if copier.requested != id || copier.submitted != id || copier.failed {
                return std::time::Duration::ZERO;
            }
            incomplete |= !copier.ready;
        }
        if incomplete {
            duration
        } else {
            // An empty query, like an already completed packet, must never wait.
            std::time::Duration::ZERO
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct CaptureCopyPollState {
    requested: u64,
    submitted: u64,
    ready: bool,
    failed: bool,
}

#[derive(Resource, Default)]
pub struct CaptureProgress {
    next_request: u64,
    pending: Option<u64>,
    // Pin the requested outputs across the whole sequence. A legacy renderer
    // advances one mode at a time. Geometry captures consume the entire row.
    outputs: Vec<RenderMode>,
    mode_offset: usize,
    identity: Option<CaptureIdentity>,
    saved_playback: Option<Playback>,
    progress: f32,
    ovoxel_wait_started: Option<bevy::platform::time::Instant>,
    pub completed_requests: u64,
    pub copied_bytes: u64,
    pub waiting_updates: u64,
    pub backoff_sleeps: u64,
}

impl CaptureProgress {
    /// A requested capture retains ownership of its queue-ordered copies.
    /// Future compute waits for submission; future asset uploads retain this
    /// readback boundary instead of changing bindings during RGB settling.
    pub(crate) fn readback_in_flight(&self) -> bool {
        self.pending.is_some()
    }

    /// Speculative work cannot enter the queue ahead of any attachment from the
    /// current request, including recycled copiers from an earlier room/frame.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn copies_submitted(&self, copiers: impl IntoIterator<Item = (u64, u64)>) -> bool {
        let Some(expected) = self.pending else {
            return false;
        };
        let mut seen = false;
        for (requested, submitted) in copiers {
            if requested != expected || submitted != expected {
                return false;
            }
            seen = true;
        }
        seen
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod speculation_tests {
    use super::*;
    #[test]
    fn only_all_submitted_current_request_copies_release_speculation() {
        let mut capture = CaptureProgress {
            pending: Some(3),
            ..default()
        };
        assert!(!capture.copies_submitted([]));
        assert!(
            !capture.copies_submitted([(2, 2), (2, 2)]),
            "preceding room/frame"
        );
        assert!(!capture.copies_submitted([(0, 0)]), "recycled staging");
        assert!(
            !capture.copies_submitted([(3, 3), (3, 2)]),
            "unsubmitted current attachment"
        );
        assert!(
            !capture.copies_submitted([(3, 3), (2, 2)]),
            "mixed frame IDs"
        );
        assert!(capture.copies_submitted([(3, 3), (3, 3)]));
        capture.pending = None;
        assert!(
            !capture.copies_submitted([(3, 3)]),
            "consumed or inactive capture"
        );
    }
}

#[derive(Debug, PartialEq)]
struct CaptureIdentity {
    scene: Entity,
    world_from_scene: Option<[[f32; 4]; 4]>,
    cameras: Vec<Entity>,
    indoor: Option<(u64, u32, u32)>,
}

fn camera_metadata_matches(
    view: &View,
    transform: &GlobalTransform,
    projection: &Projection,
    time: f32,
    lens: Option<&crate::camera::lens::LensCamera>,
) -> bool {
    let Some((perspective, _)) = crate::camera::pinhole::parameters(projection) else {
        return false;
    };
    view.world_from_view == transform.to_matrix().to_cols_array_2d()
        && view.fovy
            == lens.map_or(perspective.fov, |l| {
                l.calibration.fisheye.unwrap().max_angle * 2.
            })
        && view.near == lens.map_or(perspective.near, |l| l.near)
        && view.far == lens.map_or(perspective.far, |l| l.far)
        && view.calibration.as_ref().is_none_or(|c| {
            lens.map_or_else(
                || {
                    crate::camera::pinhole::calibration(
                        projection,
                        c.image_size[0],
                        c.image_size[1],
                    )
                },
                |l| Ok(l.calibration.clone()),
            )
            .is_ok_and(|expected| expected == *c)
        })
        && view.time == time
}

// Sampling owns trajectory time until the entire multimodal sequence is complete.
// Legacy animated human poses read this same Playback during PreUpdate.
fn prepare_sampling_motion(
    config: Option<Res<BevyZeroverseConfig>>,
    mut state: ResMut<SamplerState>,
    mut capture: ResMut<CaptureProgress>,
    mut playback: ResMut<Playback>,
    mut sample: ResMut<Sample>,
    mut failure: ResMut<CaptureFailure>,
) {
    if !state.enabled {
        return;
    }
    if capture.saved_playback.is_none() {
        if !state.start_progress.is_finite() || !(0.0..=1.0).contains(&state.start_progress) {
            failure.0 = Some("sampler start_progress must be finite and in [0, 1]".into());
            state.enabled = false;
            return;
        }
        capture.saved_playback = Some(*playback);
        capture.progress = state.start_progress;
        capture.identity = None;
        capture.ovoxel_wait_started = None;
        *sample = Sample::default();
    }
    playback.mode = config
        .as_deref()
        .filter(|c| c.temporal_clip.is_some())
        .map_or(PlaybackMode::Still, |c| c.playback_mode);
    playback.speed = 0.0;
    playback.progress = capture.progress;
}

fn restore_sampling_motion(
    state: Res<SamplerState>,
    mut capture: ResMut<CaptureProgress>,
    mut playback: ResMut<Playback>,
) {
    if !state.enabled {
        if let Some(previous) = capture.saved_playback.take() {
            *playback = previous;
        }
        capture.identity = None;
        capture.pending = None;
        capture.ovoxel_wait_started = None;
    }
}

/// The same logical ID must gate both readback waits and speculative preparation.
pub(crate) type IndexedCopier = (
    &'static ImageCopier,
    Option<&'static crate::camera::CaptureCameraIndex>,
);

// Service already submitted work without repeatedly extracting and submitting
// empty frames. The deadline returns control even if mapping is not registered
// yet or the pipelined renderer needs the main-thread executor to progress.
#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
fn backoff_capture_poll(
    args: Res<BevyZeroverseConfig>,
    mut state: ResMut<SamplerState>,
    mut capture: ResMut<CaptureProgress>,
    mut failure: ResMut<CaptureFailure>,
    backoff: Res<CapturePollBackoff>,
    copiers: Query<IndexedCopier, (With<GlobalTransform>, With<Projection>)>,
    device: Option<Res<bevy::render::renderer::RenderDevice>>,
) {
    if args.headless && state.enabled && capture.ovoxel_wait_started.is_some() {
        std::thread::sleep(std::time::Duration::from_millis(1));
        capture.backoff_sleeps += 1;
        return;
    }
    let Some(device) = device else {
        return;
    };
    let pending = capture.pending;
    let started = std::time::Instant::now();
    let mut sleeps = 0;
    let result = run_capture_poll_window(
        backoff.effective_duration(),
        || {
            !backoff
                .pending_delay(
                    &args,
                    state.enabled,
                    pending,
                    failure.0.is_some(),
                    copiers
                        .iter()
                        .filter(|(_, id)| state.emits(id.map(|i| i.0)))
                        .map(|(copier, _)| CaptureCopyPollState {
                            requested: copier.requested_id(),
                            submitted: copier.submitted_id(),
                            ready: pending.is_some_and(|id| copier.ready(id)),
                            failed: copier.failure().is_some(),
                        }),
                )
                .is_zero()
        },
        || {
            device
                .poll(wgpu::PollType::Poll)
                .map(|_| ())
                .map_err(|error| format!("capture device poll failed: {error}"))
        },
        || started.elapsed(),
        |duration| {
            sleeps += 1;
            std::thread::sleep(duration);
        },
    );
    capture.backoff_sleeps += sleeps;
    if let Err(error) = result {
        failure.0 = Some(error);
        state.enabled = false;
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run_capture_poll_window(
    interval: std::time::Duration,
    mut waiting: impl FnMut() -> bool,
    mut poll: impl FnMut() -> Result<(), String>,
    mut elapsed: impl FnMut() -> std::time::Duration,
    mut sleep: impl FnMut(std::time::Duration),
) -> Result<(), String> {
    if interval.is_zero() {
        return Ok(());
    }
    loop {
        if elapsed() >= CapturePollBackoff::MAX_WINDOW || !waiting() {
            return Ok(());
        }
        poll()?;
        if !waiting() {
            return Ok(());
        }
        let remaining = CapturePollBackoff::MAX_WINDOW.saturating_sub(elapsed());
        if remaining.is_zero() {
            return Ok(());
        }
        sleep(interval.min(remaining));
    }
}

impl Default for StartupDelay {
    fn default() -> Self {
        Self {
            frames: 64,
            done: false,
        }
    }
}

impl Default for SamplerState {
    fn default() -> Self {
        Self::from_config(&BevyZeroverseConfig::default())
    }
}

impl SamplerState {
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn only_terminal_flow(&self) -> bool {
        self.enabled
            && self.step == 0
            && self.timesteps.is_empty()
            && self.render_modes.iter().any(RenderMode::is_flow)
            && self
                .render_modes
                .iter()
                .all(|mode| *mode == RenderMode::Color || mode.is_flow())
    }

    const FRAME_DELAY: u32 = 1;
    const WARMUP_FRAME_DELAY: u32 = 3;
    const MAX_OVOXEL_WAIT_SECONDS: u64 = 120;

    pub fn for_request(
        config: &BevyZeroverseConfig,
        rows: Option<bevy_zeroverse_capture::request::CameraRows>,
    ) -> Result<Self, String> {
        Self::for_sample(
            config,
            rows,
            bevy_zeroverse_capture::temporal::ClipKey {
                dataset_seed: config.indoor_seed.unwrap_or_default(),
                sequence: 0,
            },
        )
    }

    /// Bind an immutable dataset address to the exposure schedule before the first draw.
    pub fn for_sample(
        config: &BevyZeroverseConfig,
        mut rows: Option<bevy_zeroverse_capture::request::CameraRows>,
        key: bevy_zeroverse_capture::temporal::ClipKey,
    ) -> Result<Self, String> {
        if rows.is_some() && config.scene_type != crate::scene::ZeroverseSceneType::ProceduralIndoor
        {
            return Err("RGB artifact eligibility requires a procedural indoor room".into());
        }
        bevy_zeroverse_capture::request::validate_eligibility(
            rows.as_deref(),
            config.num_cameras,
            config.playback_steps as usize,
        )?;
        if let Some(rows) = &mut rows {
            for row in rows {
                row.sort_unstable();
            }
        }
        let (start_progress, timesteps, temporal_clip) = if let (Some(clip), Some(duration)) =
            (config.temporal_clip, config.validate_sample_schedule()?)
        {
            let schedule = clip.sample(key, config.playback_steps, duration)?;
            let mut times = schedule.positions();
            (
                times.next().expect("validated exposure count"),
                times.collect(),
                Some((key, schedule.interval_ms())),
            )
        } else {
            (
                0.,
                (1..config.playback_steps)
                    .map(|i| i as f32 * config.playback_step)
                    .collect(),
                None,
            )
        };
        Ok(Self {
            temporal_clip,
            enabled: true,
            regenerate_scene: true,
            rgb_artifact_eligible_cameras_by_timestep: rows,
            output_plan: None,
            frames: Self::FRAME_DELAY,
            render_modes: if config.render_modes.is_empty() {
                vec![config.render_mode.clone()]
            } else {
                config.render_modes.clone()
            },
            step: 0,
            start_progress,
            timesteps,
            warmup_frames: Self::WARMUP_FRAME_DELAY,
            ovoxel_wait_frames: 0,
        })
    }

    pub fn emits(&self, camera: Option<usize>) -> bool {
        self.output_plan.as_ref().is_none_or(|plan| {
            camera.is_some_and(|id| plan.row(self.step as usize).binary_search(&id).is_ok())
        })
    }

    pub(crate) fn rgb_artifact_eligible(&self, camera: Option<usize>) -> bool {
        self.rgb_artifact_eligible_cameras_by_timestep
            .as_ref()
            .is_none_or(|rows| {
                rows.get(self.step as usize)
                    .is_some_and(|row| camera.is_some_and(|c| row.binary_search(&c).is_ok()))
            })
    }

    /// Construct a complete timestep schedule for a concrete dataset configuration.
    pub fn from_config(config: &BevyZeroverseConfig) -> Self {
        Self::for_request(config, None).expect("invalid dataset schedule")
    }

    pub fn inference_only() -> Self {
        Self {
            regenerate_scene: false,
            ..default()
        }
    }

    pub fn reset(&mut self) {
        self.frames = SamplerState::FRAME_DELAY;
        self.warmup_frames = SamplerState::WARMUP_FRAME_DELAY;
    }
}

/// Installs the common CPU-side scene and lighting barrier without a sampler.
pub(crate) fn install_preparation_readiness(app: &mut App) {
    #[derive(Resource)]
    struct Installed;
    if !app.world().contains_resource::<Installed>() {
        app.insert_resource(Installed)
            .init_resource::<CaptureFailure>()
            .init_resource::<CaptureReadiness>()
            .add_systems(PostUpdate, readiness::update.in_set(CaptureReadinessUpdate));
    }
}

pub fn configure_sampler(app: &mut App, initial_state: SamplerState) {
    app.init_resource::<Sample>();
    app.insert_resource(initial_state);
    app.register_type::<SamplerState>();
    let indoor = app.world().resource::<BevyZeroverseConfig>().scene_type
        == crate::scene::ZeroverseSceneType::ProceduralIndoor;
    app.insert_resource(StartupDelay {
        frames: if indoor { 4 } else { 64 },
        done: false,
    });
    install_preparation_readiness(app);
    app.init_resource::<failure::SceneCaptureError>();
    app.init_resource::<CaptureProgress>();
    app.init_resource::<CapturePollBackoff>();
    #[cfg(not(target_arch = "wasm32"))]
    app.add_systems(First, backoff_capture_poll);

    app.add_systems(
        PreUpdate,
        prepare_sampling_motion.before(crate::procedural_human::update_burn_human_inputs),
    );

    app.add_systems(
        PostUpdate,
        sample_stream
            .after(CaptureReadinessUpdate)
            .after(bevy::transform::TransformSystems::Propagate)
            .after(crate::scene::create_scene_aabb)
            .after(crate::scene::procedural_indoor::humans::update_human_poses)
            .after(crate::annotation::pose::compute_human_poses)
            .after(crate::annotation::obb::compute_object_obbs),
    );
    app.add_systems(PostUpdate, restore_sampling_motion.after(sample_stream));
    camera_activity::configure(app);
    #[cfg(not(target_arch = "wasm32"))]
    render_settling::configure(app);
}

#[derive(bevy::ecs::system::SystemParam)]
pub struct CaptureStatus<'w> {
    environment: Option<Res<'w, crate::scene::procedural_indoor::IndoorEnvironment>>,
    preparation: Option<Res<'w, crate::scene::procedural_indoor::preparation::PreparationTimings>>,
    prefetch: Option<Res<'w, crate::scene::procedural_indoor::preparation::IndoorPrefetch>>,
    readiness: Res<'w, CaptureReadiness>,
    motion: Option<Res<'w, crate::human_motion::HumanMotionReport>>,
    draw_policy: Res<'w, crate::camera::CaptureDrawPolicy>,
    pipeline: Option<Res<'w, crate::io::image_copy::CapturePipelineReadiness>>,
    clustering: Option<Res<'w, bevy::light::cluster::GlobalClusterSettings>>,
    failure: ResMut<'w, CaptureFailure>,
    #[cfg(not(target_arch = "wasm32"))]
    gpu_sink: Option<ResMut<'w, gpu::GpuSampleSink>>,
    gi_settings: Option<Res<'w, crate::scene::procedural_indoor::gi::IndoorGiSettings>>,
    gi_statistics: Option<Res<'w, crate::scene::procedural_indoor::gi::BakeStatistics>>,
    material_bake:
        Option<Res<'w, crate::scene::procedural_indoor::materials::gpu::MaterialBakeStatistics>>,
    #[cfg(not(target_arch = "wasm32"))]
    gi: Option<Res<'w, crate::scene::procedural_indoor::gi::gpu::GiGpuReadiness>>,
    #[cfg(not(target_arch = "wasm32"))]
    settling: Option<Res<'w, render_settling::RenderSettling>>,
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn sample_stream(
    args: Res<BevyZeroverseConfig>,
    mut buffered_sample: ResMut<Sample>,
    mut state: ResMut<SamplerState>,
    mut startup_delay: ResMut<StartupDelay>,
    cameras: Query<(
        Entity,
        Option<&crate::camera::CaptureCameraIndex>,
        &GlobalTransform,
        &Projection,
        &ImageCopier,
        Option<&crate::camera::lens::LensCamera>,
        Option<&crate::render::ssaa::SsaaCamera>,
        Option<&crate::render::ground_truth::GroundTruthCamera>,
    )>,
    scene: Query<(Entity, &SceneAabb, Option<&GlobalTransform>), With<SceneAabbNode>>,
    object_obbs: Query<
        (
            Entity,
            &ObjectObb,
            Option<&crate::scene::procedural_indoor::objects::IndoorInstance>,
            Option<&crate::scene::procedural_indoor::humans::IndoorHumanInstance>,
        ),
        With<ObbTracked>,
    >,
    human_poses: Query<(
        Entity,
        &HumanPose,
        Option<&crate::scene::procedural_indoor::humans::IndoorHumanInstance>,
    )>,
    mut capture: ResMut<CaptureProgress>,
    mut render_mode: ResMut<RenderMode>,
    mut playback: ResMut<Playback>,
    mut regenerate_event: MessageWriter<RegenerateSceneEvent>,
    ovoxels: Query<
        (
            &OvoxelVolume,
            Option<&crate::ovoxel::OvoxelStatistics>,
            Option<&crate::ovoxel::OvoxelCache>,
        ),
        With<OvoxelExport>,
    >,
    burn_human_assets: Option<Res<BurnHumanAssets>>,
    indoor: Option<Res<crate::scene::procedural_indoor::layout::IndoorManifest>>,
    capture_status: CaptureStatus,
) {
    #[cfg(not(target_arch = "wasm32"))]
    let mut gpu_sink = capture_status.gpu_sink;
    let pipeline_readiness = capture_status.pipeline;
    let mut failure = capture_status.failure;
    if !state.enabled {
        return;
    }
    if failure.0.is_some() {
        state.enabled = false;
        return;
    }
    if !capture_status.readiness.scene_ready() {
        state.warmup_frames = state.warmup_frames.max(SamplerState::WARMUP_FRAME_DELAY);
        return;
    }
    let mut camera_entities: Vec<_> = cameras
        .iter()
        .map(|(entity, index, ..)| (index.map_or(usize::MAX, |i| i.0), entity))
        .collect();
    camera_entities.sort_by_key(|(index, entity)| (*index, entity.to_bits()));
    let current_identity = scene
        .single()
        .ok()
        .map(|(entity, _, transform)| CaptureIdentity {
            scene: entity,
            world_from_scene: transform.map(|transform| transform.to_matrix().to_cols_array_2d()),
            cameras: camera_entities
                .into_iter()
                .map(|(_, entity)| entity)
                .collect(),
            indoor: indoor.as_ref().map(|scene| {
                (
                    scene.seed,
                    scene.generator_version,
                    scene.world_yaw.to_bits(),
                )
            }),
        });
    let capture_root = current_identity.as_ref().map(|id| id.scene);
    if capture
        .identity
        .as_ref()
        .is_some_and(|expected| current_identity.as_ref() != Some(expected))
    {
        failure.0 = Some("scene or camera identities changed during an unfinished capture".into());
        state.enabled = false;
        return;
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(gi) = capture_status.gi.as_ref() {
        if let Some(error) = gi.failure() {
            failure.0 = Some(error);
            state.enabled = false;
            capture.pending = None;
            return;
        }
        if !gi.ready() {
            return;
        }
    }
    let config_error = if args.playback_steps == 0
        || state.step as usize + state.timesteps.len() + 1 != args.playback_steps as usize
        || state
            .timesteps
            .iter()
            .any(|t| !t.is_finite() || !(0.0..=1.0).contains(t))
    {
        Some("sampler timestep schedule must match playback_steps and stay in [0, 1]".into())
    } else {
        pipeline_readiness
            .as_ref()
            .and_then(|ready| ready.failure())
    };
    if let Some(message) = config_error {
        error!("capture failed: {message}");
        failure.0 = Some(message);
        state.enabled = false;
        return;
    }
    #[cfg(not(target_arch = "wasm32"))]
    let guarded_render = capture_status
        .settling
        .as_ref()
        .is_some_and(|s| s.can_capture());
    #[cfg(target_arch = "wasm32")]
    let guarded_render = false;
    if !guarded_render
        && pipeline_readiness.as_ref().is_some_and(|ready| {
            !ready.ready() || capture_root.is_some_and(|root| !ready.ready_for_scene(root))
        })
    {
        // Hold the current mode until its pipelines exist; otherwise a previous
        // mode's readback can be mistaken for a completed geometric annotation.
        state.warmup_frames = state.warmup_frames.max(SamplerState::WARMUP_FRAME_DELAY);
        return;
    }

    if cameras.is_empty() || current_identity.is_none() {
        return;
    }

    // Pin intent for the current supported render state. The render-thread gate
    // verifies the exact scene/views and all dependencies before copying this
    // frame; unsupported temporal paths retain ordinary settling.
    #[cfg(not(target_arch = "wasm32"))]
    if guarded_render {
        if state.warmup_frames != 0 || state.frames != 0 || !startup_delay.done {
            capture_status.settling.as_ref().unwrap().record_hit();
        }
        state.warmup_frames = 0;
        state.frames = 0;
        startup_delay.done = true;
    }

    if !startup_delay.done {
        if startup_delay.frames > 0 {
            startup_delay.frames -= 1;
            return;
        }
        startup_delay.done = true;
    }

    if state.warmup_frames > 0 {
        state.warmup_frames -= 1;
        return;
    }

    if state.frames > 0 {
        state.frames -= 1;
        return;
    }

    let float32_geometry = cameras
        .iter()
        .all(|(_, _, _, _, copier, ..)| copier.attachment_count() >= 3);
    let camera_count = cameras.iter().count();
    if capture.ovoxel_wait_started.is_none() {
        if state.render_modes.is_empty() {
            state.render_modes = args.render_modes.clone();
            if state.render_modes.is_empty() {
                state.render_modes.push(args.render_mode.clone());
            }
        }
        if capture.identity.is_none() {
            capture.outputs.clone_from(&state.render_modes);
            capture.mode_offset = 0;
        } else if capture.outputs.get(capture.mode_offset..) != Some(state.render_modes.as_slice())
        {
            // Equal-sized subsets can encode completely different data.
            failure.0 = Some("output modes changed during an unfinished capture".into());
            state.enabled = false;
            return;
        }
        if !float32_geometry
            && cameras
                .iter()
                .any(|(_, _, _, _, copier, ..)| copier.attachment_count() >= 3)
        {
            failure.0 = Some("cannot mix legacy and geometry readbacks in one capture".into());
            state.enabled = false;
            return;
        }
        let needs_extra = state.render_modes.iter().any(RenderMode::is_flow)
            || state.render_modes.contains(&RenderMode::CoVisibility);
        #[cfg(not(target_arch = "wasm32"))]
        let readback = ground_truth_decode::Readback::for_modes(&state.render_modes);
        #[cfg(not(target_arch = "wasm32"))]
        let compatible = float32_geometry
            && cameras.iter().all(|(_, _, _, _, copier, _, _, gt)| {
                readback.matches(copier.source_handles(), gt)
            });
        #[cfg(target_arch = "wasm32")]
        let compatible = false;
        if (needs_extra || float32_geometry) && !compatible {
            failure.0 = Some(if needs_extra {
                "flow/co-visibility capture requires the native geometry attachments; configure these modes before creating cameras".into()
            } else {
                "geometry attachments do not match the requested outputs".into()
            });
            state.enabled = false;
            return;
        }
        let desired_mode = if float32_geometry {
            RenderMode::Color
        } else {
            state.render_modes[0].clone()
        };
        if *render_mode != desired_mode {
            *render_mode = desired_mode;
            state.reset();
            return;
        }

        if let Some(message) = cameras
            .iter()
            .find_map(|(_, _, _, _, copier, ..)| copier.failure())
        {
            failure.0 = Some(message);
            state.enabled = false;
            capture.pending = None;
            return;
        }
        let mut ordered_cameras: Vec<_> = cameras.iter().collect();
        ordered_cameras.sort_by_key(|(entity, index, ..)| {
            (index.map_or(usize::MAX, |i| i.0), entity.to_bits())
        });
        if (state.temporal_clip.is_some() || state.output_plan.is_some())
            && ordered_cameras
                .iter()
                .enumerate()
                .any(|(id, (_, index, ..))| index.map(|index| index.0) != Some(id))
        {
            failure.0 =
                Some("scheduled capture requires one stable logical ID for every camera".into());
            state.enabled = false;
            return;
        }
        for (i, (_, _, transform, projection, _, lens, ..)) in ordered_cameras.iter().enumerate() {
            let view_idx = i + camera_count * state.step as usize;
            if let Some(view) = buffered_sample.views.get(view_idx) {
                let captured_modality = !view.color.is_empty()
                    || !view.depth.is_empty()
                    || !view.normal.is_empty()
                    || !view.position.is_empty()
                    || !view.semantic.is_empty()
                    || !view.optical_flow.is_empty()
                    || !view.motion_vectors.is_empty();
                let captured_modality = captured_modality || !view.co_visibility.is_empty();
                if (capture.pending.is_some() || captured_modality)
                    && !camera_metadata_matches(
                        view,
                        transform,
                        projection,
                        playback.progress,
                        *lens,
                    )
                {
                    failure.0 = Some(
                        "camera pose/projection/time changed between modalities or during readback"
                            .into(),
                    );
                    state.enabled = false;
                    return;
                }
            }
        }
        if capture.pending.is_none() {
            if state.render_modes.contains(&RenderMode::CoVisibility) {
                if let Err(error) =
                    crate::render::co_visibility::validate_config(&state.render_modes, camera_count)
                {
                    failure.0 = Some(error);
                    state.enabled = false;
                    return;
                }
                let indices = ordered_cameras
                    .iter()
                    .enumerate()
                    .map(|(slot, (_, i, ..))| i.map_or(slot, |i| i.0))
                    .collect::<Vec<_>>();
                buffered_sample.co_visibility_metadata =
                    Some(crate::render::co_visibility::annotation_metadata(&indices));
            }
            let view_count = camera_count * args.playback_steps as usize;
            if buffered_sample.views.len() != view_count {
                buffered_sample.views.clear();

                for _ in 0..view_count {
                    buffered_sample.views.push(View::default());
                }
            }

            let scene_aabb = scene.single().unwrap().1;
            buffered_sample.aabb = [scene_aabb.min.into(), scene_aabb.max.into()];
            buffered_sample.object_obbs.clear();
            let mut ordered_obbs: Vec<_> = object_obbs.iter().collect();
            let instance_id = |object: Option<
                &crate::scene::procedural_indoor::objects::IndoorInstance,
            >,
                               human: Option<
                &crate::scene::procedural_indoor::humans::IndoorHumanInstance,
            >| {
                object
                    .map(|o| o.id as i64)
                    .or_else(|| human.map(|h| h.id as i64))
            };
            ordered_obbs.sort_unstable_by(|a, b| {
                instance_id(a.2, a.3)
                    .unwrap_or(i64::MAX)
                    .cmp(&instance_id(b.2, b.3).unwrap_or(i64::MAX))
                    .then_with(|| {
                        if args.scene_type != crate::scene::ZeroverseSceneType::ProceduralIndoor {
                            return a.0.to_bits().cmp(&b.0.to_bits());
                        }
                        // Unnumbered architectural OBBs have no persistent ECS entity across regenerations.
                        let key = |obb: &ObjectObb| {
                            (
                                obb.center.to_array().map(f32::to_bits),
                                obb.scale.to_array().map(f32::to_bits),
                                obb.rotation.to_array().map(f32::to_bits),
                            )
                        };
                        a.1.class_name
                            .cmp(&b.1.class_name)
                            .then_with(|| key(a.1).cmp(&key(b.1)))
                    })
            });
            for (_, obb, object, human) in ordered_obbs {
                buffered_sample.object_obbs.push(ObjectObbSample {
                    instance_id: instance_id(object, human),
                    center: obb.center.into(),
                    scale: obb.scale.into(),
                    rotation: [
                        obb.rotation.x,
                        obb.rotation.y,
                        obb.rotation.z,
                        obb.rotation.w,
                    ],
                    class_name: obb.class_name.clone(),
                });
            }

            let pose_steps = args.playback_steps.max(1) as usize;
            if buffered_sample.human_pose_steps.len() != pose_steps {
                buffered_sample.human_pose_steps = vec![Vec::new(); pose_steps];
            }
            let mut current_poses = Vec::new();
            let mut ordered_people: Vec<_> = human_poses.iter().collect();
            ordered_people.sort_by_key(|(entity, _, human)| {
                (human.map_or(usize::MAX, |h| h.id), entity.to_bits())
            });
            buffered_sample.human_instance_ids = ordered_people
                .iter()
                .enumerate()
                .map(|(index, (_, _, human))| human.map_or(index as i64, |human| human.id as i64))
                .collect();
            let indoor_pose_rig =
                !ordered_people.is_empty() && ordered_people.iter().all(|(_, _, h)| h.is_some());
            for (_, pose, _) in ordered_people {
                current_poses.push(HumanPoseSample {
                    bone_positions: pose.bone_positions.iter().map(|p| (*p).into()).collect(),
                    bone_rotations: pose
                        .bone_rotations
                        .iter()
                        .map(|r| [r.x, r.y, r.z, r.w])
                        .collect(),
                });
            }
            if state.step == 0 {
                buffered_sample.human_poses = current_poses.clone();
            }
            let step_idx = state.step as usize;
            if let Some(slot) = buffered_sample.human_pose_steps.get_mut(step_idx) {
                *slot = current_poses;
            }

            if indoor_pose_rig
                || args.scene_type == crate::scene::ZeroverseSceneType::ProceduralIndoor
            {
                use crate::scene::procedural_indoor::humans::{
                    HUMAN_BONE_NAMES, HUMAN_BONE_PARENTS,
                };
                buffered_sample.human_bone_names =
                    HUMAN_BONE_NAMES.iter().map(|s| (*s).to_owned()).collect();
                buffered_sample.human_bone_parents = HUMAN_BONE_PARENTS.to_vec();
            } else if let Some(assets) = burn_human_assets.as_ref() {
                buffered_sample.human_bone_names =
                    assets.body.metadata().metadata.bone_labels.clone();
                buffered_sample.human_bone_parents =
                    assets.body.metadata().metadata.bone_parents.clone();
            } else {
                buffered_sample.human_bone_names.clear();
                buffered_sample.human_bone_parents.clear();
            }

            for (i, (_, _, camera_transform, projection, _, lens, ..)) in
                ordered_cameras.iter().enumerate()
            {
                let view_idx = i + camera_count * state.step as usize;
                let view = &mut buffered_sample.views[view_idx];
                view.time = playback.progress;
                view.trajectory_progress = Some(playback.trajectory_progress());
                view.time_seconds = indoor
                    .as_ref()
                    .and_then(|scene| scene.camera_settings.duration_seconds)
                    .map(|duration| duration * playback.progress);

                let (perspective, _) = crate::camera::pinhole::parameters(projection)
                    .expect("supported capture projection");
                view.fovy = lens.map_or(perspective.fov, |l| {
                    l.calibration.fisheye.unwrap().max_angle * 2.
                });
                view.near = lens.map_or(perspective.near, |l| l.near);
                view.far = lens.map_or(perspective.far, |l| l.far);
                let size = indoor
                    .as_ref()
                    .and_then(|s| s.cameras.get(i))
                    .and_then(|c| c.output_extent)
                    .map_or([args.width as u32, args.height as u32], |e| e.size());
                view.calibration = lens.map(|l| l.calibration.clone()).or_else(|| {
                    Some(
                        crate::camera::pinhole::calibration(projection, size[0], size[1])
                            .expect("validated capture projection"),
                    )
                });

                let world_from_view = camera_transform.to_matrix().to_cols_array_2d();
                view.world_from_view = world_from_view;
            }
            capture.identity = current_identity;
        }
        // Decode against the exact bounds stored when the GPU request was issued.
        #[cfg(not(target_arch = "wasm32"))]
        let scene_aabb = SceneAabb {
            min: buffered_sample.aabb[0].into(),
            max: buffered_sample.aabb[1].into(),
        };
        let request_id = match capture.pending {
            Some(id) => id,
            None => {
                capture.next_request = capture
                    .next_request
                    .checked_add(1)
                    .expect("capture request overflow");
                let id = capture.next_request;
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(settling) = &capture_status.settling {
                    settling.begin_capture(id);
                }
                for (_, index, _, _, copier, ..) in &cameras {
                    if !state.emits(index.map(|id| id.0)) {
                        continue;
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    if gpu_sink.is_some() && !copier.gpu_target_armed() {
                        failure.0 = Some(
                            "GPU sampler requires a consumer-owned target for every view".into(),
                        );
                        state.enabled = false;
                        return;
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    if float32_geometry && gpu_sink.is_none() {
                        copier.request_selected(id, &readback.indices(copier.attachment_count()));
                        continue;
                    }
                    copier.request(id);
                }
                capture.pending = Some(id);
                return;
            }
        };
        if !cameras.iter().all(|(_, index, _, _, copier, ..)| {
            !state.emits(index.map(|id| id.0)) || copier.ready(request_id)
        }) {
            capture.waiting_updates += 1;
            return;
        }
        capture.pending = None;
        capture.completed_requests += 1;

        let write_to = state.render_modes[0].clone();
        #[allow(unused_variables)] // Float32 geometry is a native capture path.
        let requested_modes = if float32_geometry {
            std::mem::take(&mut state.render_modes)
        } else {
            vec![state.render_modes.remove(0)]
        };

        for (i, (_, _, _, _, image_copier, ..)) in ordered_cameras.into_iter().enumerate() {
            if !state.emits(Some(i)) {
                continue;
            }
            let view_idx = i + camera_count * state.step as usize;
            let view = &mut buffered_sample.views[view_idx];

            #[cfg(not(target_arch = "wasm32"))]
            if let Some(sink) = &mut gpu_sink {
                let Some(packet) = image_copier.take_gpu(request_id) else {
                    failure.0 = Some("GPU sampler received a CPU packet".into());
                    state.enabled = false;
                    return;
                };
                sink.images.push((view_idx, packet));
                continue;
            }
            let Some(packet) = image_copier.take(request_id) else {
                failure.0 = Some(format!("missing CPU capture {request_id} for camera {i}"));
                state.enabled = false;
                return;
            };
            capture.copied_bytes += packet.planes.iter().map(|p| p.len() as u64).sum::<u64>();
            if float32_geometry {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let size = view.image_size([args.width as u32, args.height as u32]);
                    let mut planes = packet.planes;
                    if requested_modes.contains(&RenderMode::CoVisibility) {
                        let Some(plane) = planes.pop() else {
                            failure.0 = Some("missing co-visibility attachment".into());
                            state.enabled = false;
                            return;
                        };
                        if let Err(error) = crate::render::co_visibility::validate_plane(
                            &plane,
                            size[0] as usize * size[1] as usize,
                            camera_count,
                            i,
                        ) {
                            failure.0 = Some(error);
                            state.enabled = false;
                            return;
                        }
                        view.co_visibility = plane;
                    }
                    let flow = if requested_modes.iter().any(RenderMode::is_flow) {
                        let Some(plane) = planes.pop() else {
                            failure.0 = Some("missing flow attachment".into());
                            state.enabled = false;
                            return;
                        };
                        Some(plane)
                    } else {
                        None
                    };
                    if let Err(message) =
                        readback.unpack(view, planes, &requested_modes, &scene_aabb, &args)
                    {
                        failure.0 = Some(message);
                        state.enabled = false;
                        return;
                    }
                    if let Some(flow) = flow {
                        // The pair rendered at step N describes pixels in source N-1.
                        // The terminal source has no successor and stays explicitly invalid.
                        if state.timesteps.is_empty() {
                            initialize_flow(view, flow.len(), &requested_modes);
                        }
                        if state.step > 0 {
                            let previous = &mut buffered_sample.views[view_idx - camera_count];
                            if let Err(message) =
                                unpack_flow(previous, flow, &requested_modes, size[0], size[1])
                            {
                                failure.0 = Some(message);
                                state.enabled = false;
                                return;
                            }
                        }
                    }
                }
            } else {
                let Some(image_data) = packet.planes.into_iter().next() else {
                    failure.0 = Some(format!("missing {write_to:?} raster for camera {i}"));
                    state.enabled = false;
                    return;
                };
                *view.raster_mut(&write_to) = image_data;
            }
        }

        if !state.render_modes.is_empty() {
            capture.mode_offset += 1;
            render_mode.set_if_neq(state.render_modes[0].clone());
            state.reset();
            return;
        }

        if !state.timesteps.is_empty() {
            capture.progress = state.timesteps.remove(0);
            playback.progress = capture.progress;
            state.step += 1;
            capture.mode_offset = 0;
            state.render_modes.clone_from(&capture.outputs);
            // A geometry pass produces all modes without changing scene materials.
            if !float32_geometry {
                render_mode.set_if_neq(state.render_modes[0].clone());
            }
            state.reset();
            return;
        }
    }

    let include_ovoxel = matches!(
        args.ovoxel_mode,
        crate::app::OvoxelMode::CpuAsync | crate::app::OvoxelMode::GpuCompute
    );
    if !include_ovoxel {
        state.ovoxel_wait_frames = 0;
    }
    let ovoxel = if !include_ovoxel {
        None
    } else {
        match capture_root.and_then(|id| ovoxels.get(id).ok()) {
            Some((v, _, _)) => {
                let mut coords = v.coords.clone();
                let mut dual_vertices = v.dual_vertices.clone();
                let mut intersected = v.intersected.clone();
                let mut base_color = v.base_color.clone();
                let mut semantics = v.semantics.clone();

                if [
                    dual_vertices.len(),
                    intersected.len(),
                    base_color.len(),
                    semantics.len(),
                ]
                .into_iter()
                .any(|n| n != coords.len())
                {
                    failure.0 = Some("O-voxel fields have mismatched lengths".into());
                    state.enabled = false;
                    return;
                }

                if !coords_sorted(&coords) {
                    #[allow(clippy::type_complexity)]
                    let mut zipped: Vec<([u32; 3], [u8; 3], u8, [u8; 4], u16)> = coords
                        .into_iter()
                        .zip(dual_vertices)
                        .zip(intersected)
                        .zip(base_color)
                        .zip(semantics)
                        .map(|((((c, d), i), bc), s)| (c, d, i, bc, s))
                        .collect();
                    zipped.sort_unstable_by_key(|a| a.0);

                    let len = zipped.len();
                    coords = Vec::with_capacity(len);
                    dual_vertices = Vec::with_capacity(len);
                    intersected = Vec::with_capacity(len);
                    base_color = Vec::with_capacity(len);
                    semantics = Vec::with_capacity(len);

                    for (c, d, i, bc, s) in zipped {
                        coords.push(c);
                        dual_vertices.push(d);
                        intersected.push(i);
                        base_color.push(bc);
                        semantics.push(s);
                    }
                }

                let volume = OvoxelSample {
                    coords,
                    dual_vertices,
                    intersected,
                    base_color,
                    semantics,
                    semantic_labels: v.semantic_labels.clone(),
                    resolution: v.resolution,
                    aabb: v.aabb,
                };
                if let Err(error) = volume.validate() {
                    failure.0 = Some(error);
                    state.enabled = false;
                    return;
                }
                Some(volume)
            }
            None => {
                state.ovoxel_wait_frames = state.ovoxel_wait_frames.saturating_add(1);
                let started = capture
                    .ovoxel_wait_started
                    .get_or_insert_with(bevy::platform::time::Instant::now);
                if started.elapsed().as_secs() < SamplerState::MAX_OVOXEL_WAIT_SECONDS {
                    // The captured planes stay buffered; do not request or render them again.
                    return;
                }
                failure.0 = Some(format!(
                    "required ovoxel volume unavailable after 120 seconds ({} wait updates)",
                    state.ovoxel_wait_frames
                ));
                state.enabled = false;
                return;
            }
        }
    };

    let ovoxel_metadata = ovoxel.as_ref().map(|volume| serde_json::json!({
        "scope": if indoor.as_ref().is_some_and(|s| s.camera_settings.reconstruction_scope == crate::scene::procedural_indoor::program::region::ReconstructionScope::MainEnvelope) {
            "main indoor envelope including enclosing wall and slab thickness; objects/static people selected by unpadded envelope membership; neighboring/outdoor geometry excluded"
        } else {
            "primary camera room plus 0.20m enclosing architecture shell; objects/static people selected by unpadded room membership; neighboring/outdoor geometry excluded"
        },
        "reconstruction_scope": indoor.as_ref().map(|s| s.camera_settings.reconstruction_scope),
        "local_region": indoor.as_ref().map(|s| crate::ovoxel::OvoxelRegion::for_capture(s)),
        "world_aabb": volume.aabb,
        "wait_updates": state.ovoxel_wait_frames,
        "completed_capture_requests": capture.completed_requests,
        "coords": "unique lexicographic xyz grid coordinates",
        "dual_position": "aabb_min + (coord + dual_vertex/255) * (aabb_max-aabb_min)/resolution",
        "representation": "conservative triangle surface occupancy; no solid interior fill; colors are semantic palette colors, not RGB albedo",
        "statistics": capture_root.and_then(|id| ovoxels.get(id).ok()).and_then(|(_,s,_)| s),
        "cache_version": capture_root.and_then(|id| ovoxels.get(id).ok()).and_then(|(_,_,c)| c).map(|c| c.version),
    }));
    let human_pose_steps = std::mem::take(&mut buffered_sample.human_pose_steps);
    let views = std::mem::take(&mut buffered_sample.views);
    // An unaugmented angular camera may integrate the box during the
    // calibrated lens warp, with no standalone SSAA component.
    let sampling_factor =
        |lens: Option<&crate::camera::lens::LensCamera>,
         ssaa: Option<&crate::render::ssaa::SsaaCamera>| {
            lens.map_or_else(|| ssaa.map_or(1, |s| s.factor), |l| l.native_factor)
        };
    let native_factors = indoor
        .as_ref()
        .filter(|m| m.cameras.iter().any(|c| c.output_extent.is_some()))
        .map(|_| {
            let mut factors = vec![1; camera_count];
            for (_, index, _, _, _, lens, ssaa, _) in &cameras {
                if let Some(factor) = index.and_then(|id| factors.get_mut(id.0)) {
                    *factor = sampling_factor(lens, ssaa);
                }
            }
            factors
        });
    let ssaa_factor = if let Some(factors) = &native_factors {
        factors
            .first()
            .copied()
            .filter(|first| factors.iter().all(|v| v == first))
            .unwrap_or(1)
    } else if args.scene_type == crate::scene::ZeroverseSceneType::ProceduralIndoor {
        cameras
            .iter()
            .next()
            .map_or(1, |camera| sampling_factor(camera.5, camera.6))
    } else {
        crate::render::ssaa::effective_factor(
            UVec2::new(args.width as u32, args.height as u32),
            args.ssaa_factor,
        )
    };
    // Readback counters span captures. The consumer can change between
    // requests on the same renderer, including after a CPU archive export.
    #[cfg(not(target_arch = "wasm32"))]
    let gpu_resident = gpu_sink.is_some();
    #[cfg(target_arch = "wasm32")]
    let gpu_resident = false;
    let mut sample: Sample = Sample {
        annotation_glass: args.annotation_glass,
        co_visibility_metadata: buffered_sample.co_visibility_metadata.take(),
        indoor: if args.scene_type == crate::scene::ZeroverseSceneType::ProceduralIndoor {
            indoor.as_deref().cloned()
        } else {
            None
        },
        color_encoding: if args.tonemapping.preserves_hdr(args.hdr) {
            crate::render::color::ColorEncoding::LinearHdr
        } else if args.scene_type == crate::scene::ZeroverseSceneType::ProceduralIndoor || args.tonemapping != Default::default() {
            crate::render::color::ColorEncoding::TonemappedLinear
        } else {
            crate::render::color::ColorEncoding::Legacy
        },
        sampling: (ssaa_factor > 1).then_some(crate::render::ssaa::CaptureSampling { schema_version: 1, ssaa_factor }),
        indoor_render_metadata: (args.scene_type == crate::scene::ZeroverseSceneType::ProceduralIndoor).then(|| serde_json::json!({
            "reconstruction_scope": indoor.as_ref().map(|s| s.camera_settings.reconstruction_scope),
            "ssaa": {"configured_factor": args.ssaa_factor, "linear_factor": ssaa_factor, "rgb_filter": "linear_light_box_after_tonemapping", "annotation_filter": "final_pixel_center"},
            "rgb_gizmos": (crate::render::sensor::captures_rgb(&args) && args.rgb_gizmos.enabled()).then_some(args.rgb_gizmos),
            "camera_sensor": indoor.as_ref().filter(|_| crate::render::sensor::captures_rgb(&args))
                .and_then(|s| crate::render::sensor::metadata(s, &views, camera_count, args.tonemapping.preserves_hdr(args.hdr))),
            "schema_version": 1,
            "build_provenance": crate::provenance::capture_provenance(),
            "world_from_scene": capture.identity.as_ref().and_then(|identity|identity.world_from_scene),
            "camera_qualification": indoor.as_ref().map(|scene| qualification::metadata(scene, &views, camera_count, buffered_sample.aabb)),
            "functional_programs": indoor.as_ref().map(|s| s.functional_programs()),
            "support_regions": indoor.as_ref().filter(|s|s.layout.is_public()||s.layout.is_kitchen()).map(|s| crate::scene::procedural_indoor::layout::functional::support_regions(s)),
            "region_topology": indoor.as_ref().filter(|s| s.program.is_some()).map(|s| s.room_topology()),
            "quality": args.indoor_quality,
            "material_synthesis": {"gpu_requested": args.indoor_gpu_materials, "gpu": capture_status.material_bake.as_deref(), "policy": "qualified GPU programs; original CPU recipes for other programs or unsupported devices"},
            "exposure": {
                "ev100": indoor.as_ref().map(|s| s.ev100()),
                "auto_sdr_highlight_gamma": capture_status.environment.as_ref().map(|s| if args.tonemapping == crate::render::color::RgbTonemapping::Auto && !args.hdr {s.daylight_highlight_gamma} else {1.}),
                "auto_sdr_temperature_tint": capture_status.environment.as_ref().map(|s| if args.tonemapping == crate::render::color::RgbTonemapping::Auto && !args.hdr {s.white_balance} else {Vec2::ZERO}),
                "scope": "all capture cameras; RGB only; geometry annotations unchanged"
            },
            "exterior_background": {"semantic_label": "sky", "semantic_id": crate::render::ground_truth::semantic_id(&crate::render::semantic::SemanticLabel::Sky), "proxy_radius_metres": indoor.as_ref().map(|s| crate::scene::procedural_indoor::architecture::background::radius(s)), "depth": "metric distance to finite proxy geometry; not physical astronomical sky distance", "primary_room_voxels": false},
            "ovoxel": ovoxel_metadata,
            "diffuse_gi_supported": args.indoor_quality.diffuse_gi(),
            "human_motion": capture_status.motion.as_deref(),
            "capture_readiness": &*capture_status.readiness,
            "render_readiness": pipeline_readiness.as_ref().map(|p| serde_json::json!({
                "ready": p.ready(), "missing_assets": p.missing_assets(),
                "pipelines": p.pipeline_count(),
            })),
            "flow": capture.outputs.iter().any(RenderMode::is_flow).then(crate::render::optical_flow::annotation_metadata),
            "gi_human_motion_policy": "planned motion candidates omitted from static indirect transport; live direct shadows retained",
            "gi_settings": capture_status.gi_settings.as_deref(),
            "gi_statistics": capture_status.gi_statistics.as_deref(),
            "shadow_map_size": args.indoor_quality.shadow_map_size(),
            "shadows": args.indoor_quality.shadows(),
            "annotation_glass": args.annotation_glass,
            "annotation_policy": "first geometric surface according to annotation_glass; unrefracted rays; geometric interpolated view normals; camera z-depth by default; no per-pixel instance IDs",
            "capture_transport": if gpu_resident { "queue-ordered GPU-resident consumer buffers" } else { "requested asynchronous queue-ordered GPU readback" },
            "draw_submission": if !cfg!(target_arch = "wasm32") && args.image_copiers && !capture_status.draw_policy.indirect { "direct_gpu_preprocessing" } else { "bevy_default" },
            "light_clustering": capture_status.clustering.as_ref().map(|settings|
                if settings.gpu_clustering.is_some() { "gpu" } else { "cpu_deterministic" }),
            "pipeline_compilation": if !cfg!(target_arch = "wasm32") && args.image_copiers {
                "synchronous_on_render_thread"
            } else {
                "asynchronous_default"
            },
            "capture_engine": crate::CAPTURE_ENGINE_IDENTITY,
        })),
        annotation_precision: if float32_geometry {
            AnnotationPrecision::Float32Geometry
        } else {
            AnnotationPrecision::Float16Hdr
        },
        views,
        view_dim: camera_count as u32,
        aabb: buffered_sample.aabb,
        object_obbs: buffered_sample.object_obbs.clone(),
        human_instance_ids: buffered_sample.human_instance_ids.clone(),
        human_poses: buffered_sample.human_poses.clone(),
        human_pose_steps,
        human_bone_names: buffered_sample.human_bone_names.clone(),
        human_bone_parents: buffered_sample.human_bone_parents.clone(),
        ovoxel,
    };
    if let (Some(factors), Some(scene), Some(meta)) = (
        native_factors,
        sample.indoor.as_ref(),
        sample.indoor_render_metadata.as_mut(),
    ) {
        let bank: Vec<_> = scene
            .cameras
            .iter()
            .filter_map(|c| c.output_extent)
            .collect();
        let pixels: u64 = bank
            .iter()
            .map(|e| u64::from(e.width) * u64::from(e.height))
            .sum();
        meta["camera_formats"] = serde_json::json!({"schema_version":1,"policy":scene.camera_settings.formats,
            "extents_by_camera":bank,"rgba32f_bytes_per_row_by_camera":bank.iter().map(|e|e.padded_width()*16).collect::<Vec<_>>(),"native_pixels_per_timestep":pixels,"ssaa_factor_by_camera":factors,
            "pinhole_fov":"vertical","fisheye_fov":"angular_diameter","pixel_coordinates":"calibration.image_size"});
        if !factors.iter().all(|v| *v == ssaa_factor) {
            meta["ssaa"]["linear_factor"] = serde_json::Value::Null;
        }
    }

    if let Some(metadata) = sample.indoor_render_metadata.as_mut() {
        if let Some((key, interval)) = state.temporal_clip {
            metadata["temporal_clip"] = serde_json::json!({
                "schema_version": 1, "dataset_seed": key.dataset_seed, "sequence": key.sequence,
                "policy": args.temporal_clip, "interval_ms": interval,
                "logical_camera_ids": (0..camera_count).collect::<Vec<_>>()
            });
        }
        let rows = state.rgb_artifact_eligible_cameras_by_timestep.as_deref();
        if let Some(rows) = rows {
            metadata["rgb_artifact_eligibility_sha256"] = bevy_zeroverse_capture::provenance::sha(
                &serde_json::to_vec(rows).expect("logical camera indices serialize"),
            )
            .into();
        }
        if let Some(plan) = &state.output_plan {
            let selected = plan.rows();
            metadata["output_cameras_sha256"] = bevy_zeroverse_capture::provenance::sha(
                &serde_json::to_vec(&selected).expect("logical camera indices serialize"),
            )
            .into();
            metadata["output_cameras_by_timestep"] = serde_json::json!(selected);
        }
        if state.output_plan.is_some()
            || rows.is_some()
            || crate::render::sensor::captures_rgb(&args)
        {
            let profiles = &metadata["camera_sensor"]["cameras"];
            let mut receipt = bevy_zeroverse_capture::request::RgbArtifactReceipt::for_capture(
                rows,
                camera_count,
                args.playback_steps as usize,
                |i| profiles.get(i).is_some_and(|profile| !profile.is_null()),
            );
            if let Some(plan) = &state.output_plan {
                receipt.restrict_outputs(plan);
            }
            metadata["rgb_artifacts"] = serde_json::json!(receipt);
        }
    }
    if let Some(metadata) = sample
        .indoor_render_metadata
        .as_mut()
        .filter(|_| args.hdr || args.tonemapping != Default::default())
    {
        metadata["rgb_output"] = serde_json::json!({"tonemapping":args.tonemapping, "hdr_requested":args.hdr, "encoding":sample.color_encoding});
    }
    let telemetry = channels::CaptureTelemetry {
        seed: sample.indoor.as_ref().map(|s| s.seed),
        preparation: capture_status.preparation.as_deref().cloned(),
        prefetch: capture_status.prefetch.as_deref().cloned(),
        completed_readbacks: capture.completed_requests,
        copied_bytes: capture.copied_bytes,
    };
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(sink) = &mut gpu_sink {
        sink.metadata = Some(sample);
    } else {
        // Diagnostics belong to this channel transaction. Independent GPU tensor
        // renderers must not overwrite a channel consumer's pending telemetry.
        channels::report_capture_telemetry(telemetry);
        channels::sample_sender().send(sample).unwrap();
    }
    #[cfg(target_arch = "wasm32")]
    {
        channels::report_capture_telemetry(telemetry);
        channels::sample_sender().send(sample).unwrap();
    }

    // Restore interactive previews. Keep headless geometry on the same PBR
    // pass between captures and avoid retagging every mesh on an unchanged mode.
    if !float32_geometry || !args.headless || args.editor {
        render_mode.set_if_neq(
            args.render_modes
                .first()
                .unwrap_or(&args.render_mode)
                .clone(),
        );
    }

    if state.regenerate_scene {
        regenerate_event.write(RegenerateSceneEvent);
    }

    state.ovoxel_wait_frames = 0;
    state.enabled = false;
}

#[cfg(not(target_arch = "wasm32"))]
fn initialize_flow(view: &mut View, bytes: usize, modes: &[RenderMode]) {
    if modes.contains(&RenderMode::OpticalFlow) {
        view.optical_flow = vec![0; bytes];
    }
    if modes.contains(&RenderMode::MotionVectors) {
        view.motion_vectors = vec![0; bytes];
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn unpack_flow(
    view: &mut View,
    mut data: Vec<u8>,
    modes: &[RenderMode],
    width: u32,
    height: u32,
) -> Result<(), String> {
    if (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(16))
        != Some(data.len())
    {
        return Err("malformed flow attachment".into());
    }
    let optical = modes.contains(&RenderMode::OpticalFlow);
    let motion = modes.contains(&RenderMode::MotionVectors);
    // Keep the incoming allocation as one requested output. Only a second
    // representation needs separate storage. Publish both after validation.
    let mut normalized = Vec::with_capacity(if motion && optical { data.len() } else { 0 });
    for pixel in data.as_chunks_mut::<16>().0 {
        let mut p: [f32; 4] = bytemuck::cast(*pixel);
        if p.iter().any(|v| !v.is_finite())
            || ![0.0, 1.0].contains(&p[2])
            || ![0.0, 1.0].contains(&p[3])
            || p[3] > p[2]
        {
            return Err("nonfinite flow or invalid correspondence masks".into());
        }
        if motion {
            p[0] /= width as f32;
            p[1] /= height as f32;
            if optical {
                normalized.extend_from_slice(bytemuck::bytes_of(&p));
            } else {
                *pixel = bytemuck::cast(p);
            }
        }
    }
    if optical {
        view.optical_flow = data;
    } else if motion {
        view.motion_vectors = data;
    }
    if optical && motion {
        view.motion_vectors = normalized;
    }
    Ok(())
}

#[cfg(test)]
mod capture_motion_tests {
    use super::*;

    #[test]
    fn raster_fields_match_native_archive_bits_and_json_names() {
        let mut view = View::default();
        assert_eq!(
            View::RASTER_MODES.map(|(name, _)| name),
            [
                "color",
                "depth",
                "normal",
                "semantic",
                "position",
                "optical_flow",
                "motion_vectors",
                "co_visibility"
            ]
        );
        for (index, (_, mode)) in View::RASTER_MODES.into_iter().enumerate() {
            view.raster_mut(&mode).push(index as u8);
        }
        let json = serde_json::to_value(&view).unwrap();
        for (index, (name, mode)) in View::RASTER_MODES.into_iter().enumerate() {
            assert_eq!(view.raster(&mode), &[index as u8]);
            assert_eq!(json[name][0], index);
        }
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn only_a_single_exposure_without_geometric_outputs_can_skip_flow_geometry() {
        let mut sampler = SamplerState {
            enabled: true,
            step: 0,
            timesteps: vec![],
            render_modes: vec![RenderMode::Color],
            ..default()
        };
        assert!(!sampler.only_terminal_flow());
        sampler.render_modes.push(RenderMode::OpticalFlow);
        assert!(sampler.only_terminal_flow());
        for mode in [
            RenderMode::Depth,
            RenderMode::Position,
            RenderMode::Normal,
            RenderMode::Semantic,
            RenderMode::CoVisibility,
        ] {
            sampler.render_modes.push(mode);
            assert!(!sampler.only_terminal_flow());
            sampler.render_modes.pop();
        }
        sampler.render_modes = vec![RenderMode::MotionVectors];
        assert!(sampler.only_terminal_flow());
        sampler.timesteps.push(0.25);
        assert!(!sampler.only_terminal_flow());
        sampler.timesteps.clear();
        sampler.step = 1;
        assert!(!sampler.only_terminal_flow());
        sampler.step = 0;
        sampler.enabled = false;
        assert!(!sampler.only_terminal_flow());
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn position_annotation_preserves_surfaces_outside_reconstruction_aabb() {
        let aabb = SceneAabb {
            min: Vec3::new(-2., 0., -3.),
            max: Vec3::new(2., 4., 3.),
        };
        // One room hit, two context hits, then a background miss.
        let hits = [
            [0., 1., -2., 2.],
            [-8., 2., -10., 10.],
            [8., 7., -8., 8.],
            [0.; 4],
        ];
        let planes = vec![
            vec![0; hits.len() * 16],
            bytemuck::cast_slice(&hits).to_vec(),
            bytemuck::cast_slice(&[[0.5_f32, 1., 0.5, 0.]; 4]).to_vec(),
        ];
        let mut view = View::default();
        unpack_ground_truth(
            &mut view,
            planes,
            &[RenderMode::Position, RenderMode::Depth],
            &aabb,
            &BevyZeroverseConfig {
                z_depth: true,
                depth_format: crate::render::depth::DepthFormat::Linear,
                ..default()
            },
        )
        .unwrap();
        let positions: &[[f32; 4]] = bytemuck::cast_slice(&view.position);
        let depths: &[[f32; 4]] = bytemuck::cast_slice(&view.depth);
        for (index, hit) in hits[..3].iter().enumerate() {
            let normalized = Vec3::from_slice(&positions[index]);
            let decoded = aabb.min + normalized * (aabb.max - aabb.min);
            assert!(decoded.abs_diff_eq(Vec3::from_slice(hit), 1e-6));
            assert_eq!(positions[index][3], 1.);
            assert_eq!(depths[index][0], hit[3]);
        }
        assert!(positions[1][0] < 0. && positions[2][0] > 1.);
        assert_eq!(positions[3], [0.; 4]);
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn polling_window_yields_at_deadline_and_stops_immediately_on_completion() {
        use std::{cell::Cell, time::Duration};

        // Even when map registration never completes, the renderer gets control
        // again at the deadline; the final sleep is clipped to remaining time.
        for interval in [1, 7, 10] {
            let elapsed = Cell::new(Duration::ZERO);
            let polls = Cell::new(0);
            run_capture_poll_window(
                Duration::from_millis(interval),
                || true,
                || {
                    polls.set(polls.get() + 1);
                    Ok(())
                },
                || elapsed.get(),
                |sleep| elapsed.set(elapsed.get() + sleep),
            )
            .unwrap();
            assert_eq!(elapsed.get(), CapturePollBackoff::MAX_WINDOW);
            assert_eq!(polls.get(), 10_u64.div_ceil(interval));
        }

        let elapsed = Cell::new(Duration::ZERO);
        let polls = Cell::new(0);
        run_capture_poll_window(
            Duration::from_millis(1),
            || polls.get() < 2,
            || {
                polls.set(polls.get() + 1);
                Ok(())
            },
            || elapsed.get(),
            |sleep| elapsed.set(elapsed.get() + sleep),
        )
        .unwrap();
        assert_eq!(polls.get(), 2);
        assert_eq!(elapsed.get(), Duration::from_millis(1));
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn polling_window_skips_ineligible_work_and_propagates_poll_failure() {
        use std::time::Duration;

        for (interval, eligible) in [(Duration::ZERO, true), (Duration::from_millis(1), false)] {
            run_capture_poll_window(
                interval,
                || eligible,
                || panic!("ineligible capture must not poll the device"),
                || Duration::ZERO,
                |_| panic!("ineligible capture must not sleep"),
            )
            .unwrap();
        }
        let failure = run_capture_poll_window(
            Duration::from_millis(1),
            || true,
            || Err("device lost".into()),
            || Duration::ZERO,
            |_| panic!("poll failure must not sleep"),
        )
        .unwrap_err();
        assert_eq!(failure, "device lost");
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn readback_backoff_requires_all_copies_submitted_and_an_incomplete_packet() {
        let args = BevyZeroverseConfig {
            headless: true,
            editor: false,
            ..default()
        };
        let backoff = CapturePollBackoff::default();
        let pending = CaptureCopyPollState {
            requested: 7,
            submitted: 7,
            ready: false,
            failed: false,
        };
        let complete = CaptureCopyPollState {
            ready: true,
            ..pending
        };
        let delay = |copies: &[CaptureCopyPollState]| {
            backoff.pending_delay(&args, true, Some(7), false, copies.iter().copied())
        };
        assert_eq!(delay(&[pending, complete]), backoff.duration);
        for copies in [
            vec![],
            vec![complete, complete],
            vec![
                pending,
                CaptureCopyPollState {
                    submitted: 6,
                    ..pending
                },
            ],
            vec![
                pending,
                CaptureCopyPollState {
                    requested: 8,
                    ..pending
                },
            ],
            vec![
                pending,
                CaptureCopyPollState {
                    failed: true,
                    ..pending
                },
            ],
        ] {
            assert_eq!(delay(&copies), std::time::Duration::ZERO);
        }
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn readback_backoff_is_bounded_and_excludes_interactive_idle_and_failed_capture() {
        let args = BevyZeroverseConfig {
            headless: true,
            editor: false,
            ..default()
        };
        let copy = CaptureCopyPollState {
            requested: 1,
            submitted: 1,
            ready: false,
            failed: false,
        };
        let backoff = CapturePollBackoff::default();
        assert_eq!(backoff.duration, std::time::Duration::from_millis(1));
        let delay = |args: &BevyZeroverseConfig, enabled, pending, failed| {
            backoff.pending_delay(args, enabled, pending, failed, [copy])
        };
        assert!(delay(&args, false, Some(1), false).is_zero());
        assert!(delay(&args, true, None, false).is_zero());
        assert!(delay(&args, true, Some(1), true).is_zero());
        assert!(delay(
            &BevyZeroverseConfig {
                headless: false,
                ..args.clone()
            },
            true,
            Some(1),
            false
        )
        .is_zero());
        assert!(delay(
            &BevyZeroverseConfig {
                editor: true,
                ..args.clone()
            },
            true,
            Some(1),
            false
        )
        .is_zero());
        for (configured, effective) in [(0, 0), (2, 2), (100, 10)] {
            let backoff = CapturePollBackoff {
                duration: std::time::Duration::from_millis(configured),
            };
            assert_eq!(
                backoff.pending_delay(&args, true, Some(1), false, [copy]),
                std::time::Duration::from_millis(effective)
            );
        }
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn forward_flow_preserves_sign_masks_and_pixel_units() {
        let modes = [RenderMode::OpticalFlow, RenderMode::MotionVectors];
        let values = [[-2.5_f32, 3.25, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]];
        let mut view = View::default();
        let raw = bytemuck::cast_slice(&values).to_vec();
        let base = raw.as_ptr();
        unpack_flow(&mut view, raw, &modes, 2, 1).unwrap();
        assert_eq!(view.optical_flow.as_ptr(), base);
        assert_eq!(view.optical_flow, bytemuck::cast_slice::<_, u8>(&values));
        assert_eq!(
            bytemuck::cast_slice::<u8, f32>(&view.motion_vectors),
            &[-1.25, 3.25, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0]
        );
        initialize_flow(&mut view, 32, &modes);
        assert!(view
            .optical_flow
            .iter()
            .chain(&view.motion_vectors)
            .all(|v| *v == 0));
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn single_flow_output_reuses_the_plane_and_invalid_packets_are_atomic() {
        let values = [[-0.0f32, 0.375, 1.0, 0.0], [2.5, -1.25, 1.0, 1.0]];
        for mode in [RenderMode::OpticalFlow, RenderMode::MotionVectors] {
            let mut view = View::default();
            let raw = bytemuck::cast_slice(&values).to_vec();
            let base = raw.as_ptr();
            unpack_flow(&mut view, raw, std::slice::from_ref(&mode), 1, 2).unwrap();
            let mut expected = values;
            let output = if mode == RenderMode::MotionVectors {
                for pixel in &mut expected {
                    pixel[1] /= 2.;
                }
                assert!(view.optical_flow.is_empty());
                &view.motion_vectors
            } else {
                assert!(view.motion_vectors.is_empty());
                &view.optical_flow
            };
            assert_eq!(output.as_ptr(), base);
            assert_eq!(output.as_slice(), bytemuck::cast_slice::<_, u8>(&expected));
            let original = (view.optical_flow.clone(), view.motion_vectors.clone());
            for invalid in [[1., f32::NAN, 1., 0.], [0., 0., 0., 1.], [0., 0., 1., 0.5]] {
                let bytes = bytemuck::cast_slice(&[values[0], invalid]).to_vec();
                assert!(unpack_flow(&mut view, bytes, std::slice::from_ref(&mode), 1, 2).is_err());
                assert_eq!(view.optical_flow, original.0);
                assert_eq!(view.motion_vectors, original.1);
            }
            assert!(unpack_flow(&mut view, vec![0; 15], &[mode], 1, 1).is_err());
        }
    }

    #[test]
    fn capture_owns_normalized_time_and_restores_interactive_playback() {
        let previous = Playback {
            mode: PlaybackMode::Sin,
            progress: 0.73,
            speed: 3.5,
            direction: -1.0,
        };
        let mut app = App::new();
        app.insert_resource(previous);
        app.insert_resource(SamplerState::from_config(&BevyZeroverseConfig::default()));
        app.init_resource::<CaptureProgress>();
        app.init_resource::<CaptureFailure>();
        app.init_resource::<failure::SceneCaptureError>();
        app.insert_resource(Sample {
            views: vec![View::default()],
            ..default()
        });
        app.add_systems(PreUpdate, prepare_sampling_motion);
        app.add_systems(PostUpdate, restore_sampling_motion);
        app.update();
        assert_eq!(
            *app.world().resource::<Playback>(),
            Playback {
                mode: PlaybackMode::Still,
                progress: 0.0,
                speed: 0.0,
                direction: -1.0,
            }
        );
        assert!(app.world().resource::<Sample>().views.is_empty());
        app.world_mut().resource_mut::<CaptureProgress>().progress = 0.6;
        app.update();
        assert_eq!(app.world().resource::<Playback>().progress, 0.6);
        // Both completion and failure disable the sampler and take this same restore path.
        app.world_mut().resource_mut::<SamplerState>().enabled = false;
        app.update();
        assert_eq!(*app.world().resource::<Playback>(), previous);
        assert!(app
            .world()
            .resource::<CaptureProgress>()
            .saved_playback
            .is_none());
    }

    #[test]
    fn explicit_clip_start_is_captured_and_invalid_starts_cannot_change_playback() {
        for first in [0.15, 0.75, f32::NAN, -0.1, 1.1] {
            let mut app = App::new();
            let previous = Playback {
                progress: 0.4,
                ..default()
            };
            app.insert_resource(previous);
            app.insert_resource(SamplerState {
                start_progress: first,
                ..default()
            });
            app.init_resource::<CaptureProgress>();
            app.init_resource::<CaptureFailure>();
            app.init_resource::<failure::SceneCaptureError>();
            app.init_resource::<Sample>();
            app.add_systems(PreUpdate, prepare_sampling_motion);
            app.add_systems(PostUpdate, restore_sampling_motion);
            app.update();
            if first.is_finite() && (0.0..=1.0).contains(&first) {
                assert_eq!(app.world().resource::<Playback>().progress, first);
                assert!(app.world().resource::<CaptureFailure>().0.is_none());
                app.world_mut().resource_mut::<SamplerState>().enabled = false;
                app.update();
            } else {
                assert!(app.world().resource::<CaptureFailure>().0.is_some());
                assert!(!app.world().resource::<SamplerState>().enabled);
            }
            assert_eq!(*app.world().resource::<Playback>(), previous);
        }
    }

    #[test]
    fn camera_snapshot_rejects_pose_intrinsics_and_time_drift() {
        let transform = GlobalTransform::from(Transform::from_xyz(1.0, 2.0, 3.0));
        let perspective = PerspectiveProjection {
            fov: 1.1,
            near: 0.1,
            far: 25.0,
            ..default()
        };
        let view = View {
            world_from_view: transform.to_matrix().to_cols_array_2d(),
            fovy: perspective.fov,
            near: perspective.near,
            far: perspective.far,
            time: 0.4,
            ..default()
        };
        let projection = Projection::Perspective(perspective.clone());
        assert!(camera_metadata_matches(
            &view,
            &transform,
            &projection,
            0.4,
            None
        ));
        assert!(!camera_metadata_matches(
            &view,
            &GlobalTransform::IDENTITY,
            &projection,
            0.4,
            None
        ));
        assert!(!camera_metadata_matches(
            &view,
            &transform,
            &projection,
            0.41,
            None
        ));
        assert!(!camera_metadata_matches(
            &view,
            &transform,
            &Projection::Perspective(PerspectiveProjection {
                fov: 1.2,
                ..perspective
            }),
            0.4,
            None
        ));
    }
}
