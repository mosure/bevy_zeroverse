//! Resolved scene/output policy, independent of transport and queue scheduling.
use super::*;
use bevy_zeroverse::render::{RenderMode, depth::DepthFormat, lighting::PreviewLighting};
use bevy_zeroverse::scene::procedural_indoor::cameras::MAX_INDOOR_CAMERAS;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub use bevy_zeroverse_capture::gpu::{ColorOutput, Plane};

/// Raw planes needed internally and copied to the consumer are distinct.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttachmentPlan {
    pub rendered: Vec<Plane>,
    pub copied: Vec<Plane>,
}
impl AttachmentPlan {
    fn resolve(modes: &[RenderMode]) -> Self {
        let geometry = modes.iter().any(|mode| *mode != RenderMode::Color);
        let flow = modes.iter().any(RenderMode::is_flow);
        let cov = modes.contains(&RenderMode::CoVisibility);
        let mut rendered = vec![Plane::Color];
        if geometry {
            rendered.extend([Plane::WorldDepth, Plane::NormalSemantic]);
        }
        if flow {
            rendered.push(Plane::OpticalFlow);
        }
        if cov {
            rendered.push(Plane::CoVisibility);
        }
        let copied = rendered
            .iter()
            .copied()
            .filter(|plane| match plane {
                Plane::Color => modes.contains(&RenderMode::Color),
                Plane::WorldDepth => {
                    modes.contains(&RenderMode::Depth) || modes.contains(&RenderMode::Position)
                }
                Plane::NormalSemantic => {
                    modes.contains(&RenderMode::Normal) || modes.contains(&RenderMode::Semantic)
                }
                Plane::OpticalFlow => flow,
                Plane::CoVisibility => cov,
            })
            .collect();
        Self { rendered, copied }
    }
    pub fn source_indices(&self) -> Vec<usize> {
        self.copied
            .iter()
            .map(|p| self.rendered.iter().position(|r| r == p).unwrap())
            .collect()
    }
    /// The copier already interprets an empty selection as all planes in order.
    /// RGB-only and full-attachment captures can use that allocation-free path.
    pub(super) fn binding_indices(&self) -> Vec<usize> {
        if self.copied == self.rendered {
            Vec::new()
        } else {
            self.source_indices()
        }
    }
    pub fn index(&self, plane: Plane) -> Option<usize> {
        self.copied.iter().position(|p| *p == plane)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CaptureSpec {
    pub scene: BevyZeroverseConfig,
    /// Explicit output transfer function/channel layout. Rendering is always linear.
    pub color_output: ColorOutput,
}
impl CaptureSpec {
    pub fn from_scene(scene: BevyZeroverseConfig) -> Self {
        Self {
            scene,
            color_output: ColorOutput::TonemappedLinearRgbaF32,
        }
    }
    pub fn color_output(mut self, output: ColorOutput) -> Self {
        self.color_output = output;
        self
    }
    pub fn from_gen(config: &crate::generator::GenConfig) -> Result<Self> {
        crate::generator::validate_gen_config(config)?;
        ensure!(
            !config.export_schematic && !config.export_ovoxel,
            "GPU capture does not export archives, schematics or O-voxels"
        );
        ensure!(
            config.rgb_sensor.is_none(),
            "rgb_sensor is an archive postprocess. Use indoor_appearance.sensor for GPU RGB artifacts"
        );
        Ok(Self::from_scene(config.scene_config()).color_output(ColorOutput::SrgbRgbF32))
    }
    pub fn resolve(mut self) -> Result<ResolvedCaptureSpec> {
        let config = &mut self.scene;
        ensure!(
            config.scene_type == ZeroverseSceneType::ProceduralIndoor,
            "GPU capture requires procedural_indoor"
        );
        ensure!(
            config.ovoxel_mode == bevy_zeroverse::app::OvoxelMode::Disabled,
            "GPU capture does not export O-voxels"
        );
        ensure!(
            [config.width, config.height]
                .iter()
                .all(|v| v.is_finite() && *v >= 1. && v.fract() == 0. && *v <= 16384.),
            "capture dimensions must be integral in 1..=16384"
        );
        ensure!(
            (1..=MAX_INDOOR_CAMERAS).contains(&config.num_cameras) && config.playback_steps > 0,
            "capture requires 1..={MAX_INDOOR_CAMERAS} indoor cameras and at least one timestep"
        );
        ensure!(config.ssaa_factor <= 4, "SSAA factor must be 0..=4");
        ensure!(
            config.playback_step.is_finite()
                && config.playback_step >= 0.
                && config.playback_step * config.playback_steps.saturating_sub(1) as f32 <= 1.,
            "capture trajectory progress must remain in [0,1]"
        );
        ensure!(
            (0.0..=1.0).contains(&config.indoor_density)
                && (0.0..=1.0).contains(&config.indoor_human_density),
            "indoor densities must be finite in [0,1]"
        );
        if let Some(policy) = config
            .effective_human_motion()
            .map_err(anyhow::Error::msg)?
        {
            policy.check_runtime().map_err(anyhow::Error::msg)?;
        }
        // Reuse field validators (camera, motion, appearance, GI), including when
        // Rust callers assembled the config directly rather than deserializing.
        *config = serde_json::from_slice(&serde_json::to_vec(&config)?)?;
        if config.render_modes.is_empty() {
            config.render_modes.push(config.render_mode.clone());
        }
        config.render_modes.sort_by_key(|m| m.clone() as u8);
        config.render_modes.dedup();
        if config.render_modes.contains(&RenderMode::Depth) {
            ensure!(
                config.depth_format == DepthFormat::Linear && config.z_depth,
                "GPU depth uses the per-view calibration metric (pinhole Z / fisheye range); request depth_format=Linear and z_depth=true"
            );
        }
        ensure!(
            !config.render_modes.contains(&RenderMode::CoVisibility) || config.num_cameras <= 16,
            "co-visibility supports at most 16 cameras"
        );
        config.headless = true;
        config.image_copiers = true;
        // Session metadata and its fingerprint describe the lighting used by capture.
        config.preview_lighting = PreviewLighting::Raster;
        config.editor = false;
        config.keybinds = false;
        config.press_esc_close = false;
        config.render_mode = RenderMode::Color; // Native MRT provides requested geometry.
        config.regenerate_ms = 0;
        config.validate_ovoxel().map_err(anyhow::Error::msg)?;
        let plan = AttachmentPlan::resolve(&config.render_modes);
        let views = config
            .num_cameras
            .checked_mul(config.playback_steps as usize)
            .context("view count overflow")?;
        ensure!(views <= 4096, "capture exceeds 4096 views per room");
        let formats = config
            .indoor_camera
            .as_deref()
            .map(procedural_indoor::cameras::CameraSettings::parse)
            .transpose()
            .map_err(anyhow::Error::msg)?
            .and_then(|settings| settings.formats);
        let legacy = CameraExtent {
            width: config.width as u32,
            height: config.height as u32,
        };
        let per_step = match &formats {
            Some(policy) => policy
                .max_plane_bytes(config.num_cameras)
                .map_err(anyhow::Error::msg)?,
            None => legacy.plane_bytes() * config.num_cameras as u64,
        };
        let room_bytes = per_step
            .checked_mul(config.playback_steps as u64)
            .and_then(|v| v.checked_mul(plan.copied.len() as u64))
            .context("capture byte count overflow")?;
        // Seed belongs to a request, not the immutable session policy.
        let mut identity = self.clone();
        identity.scene.indoor_seed = None;
        let fingerprint = bevy_zeroverse_capture::provenance::sha(&serde_json::to_vec(&identity)?);
        Ok(ResolvedCaptureSpec {
            spec: self,
            plan,
            views,
            formats,
            room_bytes,
            fingerprint,
        })
    }
}

/// Construct only through resolve(), so budgets and copied-plane offsets agree.
#[derive(Clone, Debug)]
pub struct ResolvedCaptureSpec {
    pub(crate) spec: CaptureSpec,
    pub(crate) plan: AttachmentPlan,
    pub(crate) views: usize,
    pub(crate) formats: Option<CameraFormatPolicy>,
    pub(crate) room_bytes: u64,
    pub(crate) fingerprint: String,
}
impl ResolvedCaptureSpec {
    pub fn scene(&self) -> &BevyZeroverseConfig {
        &self.spec.scene
    }
    pub(super) fn check_extent_budget(&self, extents: &[CameraExtent]) -> Result<()> {
        let bytes = extents.iter().map(|e| e.plane_bytes()).sum::<u64>()
            * self.scene().playback_steps as u64
            * self.plan.copied.len() as u64;
        ensure!(
            bytes <= self.room_bytes,
            "requested camera extents exceed the registered capture budget"
        );
        Ok(())
    }
    pub(super) fn validate_request(
        &self,
        request: &bevy_zeroverse_capture::request::CaptureRequest,
    ) -> Result<()> {
        request
            .validate(
                self.scene().num_cameras,
                self.scene().playback_steps as usize,
            )
            .map_err(anyhow::Error::msg)?;
        if let Some(bank) = &request.camera_extents {
            self.check_extent_budget(bank)?;
        }
        Ok(())
    }
    /// Ordered native output extents for the admitted logical cameras.
    pub fn camera_extents(
        &self,
        seed: u64,
        exact: Option<&[CameraExtent]>,
    ) -> Result<Vec<CameraExtent>> {
        let count = self.scene().num_cameras;
        match (exact, &self.formats) {
            (Some(bank), _) => {
                ensure!(bank.len() == count, "camera extent count mismatch");
                for e in bank {
                    e.validate().map_err(anyhow::Error::msg)?;
                }
                self.check_extent_budget(bank)?;
                Ok(bank.to_vec())
            }
            (None, Some(policy)) => policy.resolve(seed, count).map_err(anyhow::Error::msg),
            (None, None) => Ok(vec![
                CameraExtent {
                    width: self.scene().width as u32,
                    height: self.scene().height as u32
                };
                count
            ]),
        }
    }
    pub fn attachments(&self) -> &AttachmentPlan {
        &self.plan
    }
    pub fn color_output(&self) -> ColorOutput {
        self.spec.color_output
    }
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }
    /// Registered capture capacity, including row padding and all timesteps.
    /// Sampled rooms can use less; `GpuCaptureTimings::captured_storage_bytes` reports actual use.
    pub fn captured_room_bytes(&self) -> u64 {
        self.room_bytes
    }
    pub fn view_count(&self) -> usize {
        self.views
    }
}

/// Bounds transport work; never changes scene quality, shadows or annotations.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CaptureRuntimeOptions {
    pub asset_root: Option<PathBuf>,
    pub initialization_timeout: Duration,
    pub capture_timeout: Duration,
    /// Global outstanding/unreceived room bound for an in-process session,
    /// not a per-camera queue. CUDA IPC instead admits at most one room per
    /// connected lane and sizes its completion queue from the lane count.
    pub queue_capacity: usize,
    pub preparation_depth: usize,
    /// Raw capture storage budget per renderer, excluding model and owned outputs.
    pub max_capture_bytes: u64,
    /// Aggregate registered arenas across a CUDA receiver's supervised lanes.
    /// Delivered tensor inventory remains owned/budgeted by the training caller.
    pub max_imported_bytes: u64,
    pub preparation_threads: Option<usize>,
    /// Optional pin for supervised workers built separately from the consumer.
    pub expected_generator_source: Option<String>,
}
impl Default for CaptureRuntimeOptions {
    fn default() -> Self {
        Self {
            asset_root: None,
            initialization_timeout: Duration::from_secs(120),
            capture_timeout: Duration::from_secs(120),
            queue_capacity: 2,
            preparation_depth: 3,
            max_capture_bytes: 512 * 1024 * 1024,
            max_imported_bytes: 1024 * 1024 * 1024,
            preparation_threads: None,
            expected_generator_source: None,
        }
    }
}
impl CaptureRuntimeOptions {
    pub fn from_gen(config: &crate::generator::GenConfig) -> Self {
        Self {
            asset_root: config.asset_root.clone(),
            capture_timeout: Duration::from_secs(config.timeout_secs),
            preparation_depth: if config.indoor_prefetch {
                config.indoor_prefetch_depth
            } else {
                0
            },
            ..Self::default()
        }
    }
    pub(crate) fn validate(&self, spec: &ResolvedCaptureSpec) -> Result<()> {
        ensure!(
            (1..=16).contains(&self.queue_capacity),
            "queue capacity must be 1..=16"
        );
        ensure!(
            self.preparation_depth <= 4,
            "preparation depth must be 0..=4"
        );
        ensure!(
            !self.initialization_timeout.is_zero() && !self.capture_timeout.is_zero(),
            "deadlines must be positive"
        );
        ensure!(
            self.preparation_threads
                .is_none_or(|n| (1..=64).contains(&n)),
            "preparation threads must be 1..=64"
        );
        // Include warmup/retiring camera targets and the next set of bindings.
        ensure!(
            spec.room_bytes
                .checked_mul(2)
                .is_some_and(|n| n <= self.max_capture_bytes),
            "capture policy exceeds raw storage budget; raise the explicit budget or reduce requested outputs"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn scene() -> BevyZeroverseConfig {
        BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::ProceduralIndoor,
            width: 256.,
            height: 256.,
            num_cameras: 8,
            playback_steps: 5,
            ..Default::default()
        }
    }
    #[test]
    fn dynamic_scene_archive_and_gpu_share_presets_overrides_and_identity() {
        use bevy_zeroverse::human_motion::HumanMotionEngine::Procedural;
        let mut archive = crate::generator::GenConfig::indoor("unused", 1);
        let static_id = CaptureSpec::from_gen(&archive)
            .unwrap()
            .resolve()
            .unwrap()
            .fingerprint()
            .to_owned();
        archive.dynamic_scene = true;
        archive.indoor_motion = Some(r#"{"door_fraction":0}"#.to_owned());
        let dynamic = CaptureSpec::from_gen(&archive).unwrap().resolve().unwrap();
        let wire: CaptureSpec = serde_json::from_slice(
            &serde_json::to_vec(
                &CaptureSpec::from_scene(archive.scene_config())
                    .color_output(ColorOutput::SrgbRgbF32),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(dynamic.fingerprint(), wire.resolve().unwrap().fingerprint());
        assert_ne!(dynamic.fingerprint(), static_id);
        assert_eq!(
            dynamic
                .scene()
                .effective_human_motion()
                .unwrap()
                .unwrap()
                .engine,
            Procedural
        );
        let objects = dynamic.scene().effective_indoor_motion().unwrap().unwrap();
        assert_eq!(objects.door_fraction, 0.);
        assert!(objects.light_change_fraction > 0.);
        archive.human_motion = Some("false".into());
        archive.indoor_motion = Some("false".into());
        assert!(
            CaptureSpec::from_gen(&archive)
                .unwrap()
                .resolve()
                .unwrap()
                .scene()
                .effective_human_motion()
                .unwrap()
                .is_none()
        );
        archive.export_ovoxel = true;
        archive.ov_mode = bevy_zeroverse::app::OvoxelMode::CpuAsync;
        archive.indoor_motion = None;
        assert!(
            crate::generator::validate_gen_config(&archive)
                .unwrap_err()
                .to_string()
                .contains("static geometry")
        );
    }

    #[test]
    fn procedural_people_share_archive_and_gpu_policy_without_inference() {
        let mut archive = crate::generator::GenConfig::indoor("unused", 93000);
        archive.indoor_human_density = 0.8;
        archive.playback_steps = 3;
        archive.playback_step = 0.375;
        let mut scene = archive.scene_config();
        let static_id = CaptureSpec::from_scene(scene.clone())
            .color_output(ColorOutput::SrgbRgbF32)
            .resolve()
            .unwrap()
            .fingerprint()
            .to_owned();
        archive.human_motion = Some(r#"{"engine":"procedural","fraction":1}"#.into());
        scene.human_motion = archive.human_motion.clone();
        let direct = CaptureSpec::from_scene(scene)
            .color_output(ColorOutput::SrgbRgbF32)
            .resolve()
            .unwrap();
        let generated = CaptureSpec::from_gen(&archive).unwrap().resolve().unwrap();
        assert_eq!(generated.fingerprint(), direct.fingerprint());
        assert_ne!(generated.fingerprint(), static_id);
        assert_eq!(generated.scene().human_motion, archive.human_motion);
        assert_eq!(generated.view_count(), 9);
    }

    #[test]
    fn rgb_only_has_no_annotation_dependency_and_production_sizes_are_checked() {
        let spec = CaptureSpec::from_scene(scene()).resolve().unwrap();
        assert_eq!(spec.plan.rendered, [Plane::Color]);
        assert_eq!(spec.room_bytes, 40 * 1024 * 1024);
        assert_eq!(spec.views, 40);
        CaptureRuntimeOptions::default().validate(&spec).unwrap();
        let mut config = scene();
        config.width = 512.;
        config.height = 512.;
        config.playback_steps = 3;
        assert_eq!(
            CaptureSpec::from_scene(config)
                .resolve()
                .unwrap()
                .room_bytes,
            96 * 1024 * 1024
        );
    }
    #[test]
    fn requested_modes_override_stale_viewer_mode_and_dependencies_are_not_copied() {
        let mut config = scene();
        config.render_modes = vec![RenderMode::OpticalFlow];
        config.render_mode = RenderMode::Semantic;
        let spec = CaptureSpec::from_scene(config).resolve().unwrap();
        assert_eq!(
            spec.plan.rendered,
            [
                Plane::Color,
                Plane::WorldDepth,
                Plane::NormalSemantic,
                Plane::OpticalFlow
            ]
        );
        assert_eq!(spec.plan.copied, [Plane::OpticalFlow]);
        assert_eq!(spec.plan.source_indices(), [3]);
    }
    #[test]
    fn every_annotation_subset_has_a_consistent_copy_plan() {
        let modes = [
            RenderMode::Color,
            RenderMode::Depth,
            RenderMode::Normal,
            RenderMode::Position,
            RenderMode::Semantic,
            RenderMode::OpticalFlow,
            RenderMode::MotionVectors,
            RenderMode::CoVisibility,
        ];
        for mask in 1..(1_u16 << modes.len()) {
            let mut config = scene();
            config.depth_format = DepthFormat::Linear;
            config.render_modes = modes
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, mode)| mode.clone())
                .collect();
            let spec = CaptureSpec::from_scene(config.clone()).resolve().unwrap();
            assert!(!spec.plan.copied.is_empty());
            assert_eq!(
                spec.plan.index(Plane::Color).is_some(),
                config.render_modes.contains(&RenderMode::Color)
            );
            let indices = spec.plan.source_indices();
            let selection = spec.plan.binding_indices();
            if selection.is_empty() {
                assert_eq!(spec.plan.copied, spec.plan.rendered);
                assert!(indices.iter().copied().eq(0..spec.plan.rendered.len()));
            } else {
                assert_eq!(selection, indices);
            }
            assert!(indices.windows(2).all(|w| w[0] < w[1]));
            for (i, plane) in indices.iter().zip(&spec.plan.copied) {
                assert_eq!(spec.plan.rendered[*i], *plane);
            }
        }
    }
    #[test]
    fn invalid_policy_and_budget_fail_before_gpu_initialization() {
        let mut excessive = scene();
        excessive.width = 1.;
        excessive.height = 1.;
        excessive.num_cameras = MAX_INDOOR_CAMERAS + 1;
        let error = CaptureSpec::from_scene(excessive).resolve().err().unwrap();
        assert!(error.to_string().contains("1..=256 indoor cameras"));
        let mut config = scene();
        config.width = 256.5;
        assert!(CaptureSpec::from_scene(config).resolve().is_err());
        let mut config = scene();
        config.render_modes = vec![RenderMode::Depth];
        assert!(CaptureSpec::from_scene(config).resolve().is_err());
        let mut config = scene();
        config.indoor_density = f32::NAN;
        assert!(CaptureSpec::from_scene(config).resolve().is_err());
        let spec = CaptureSpec::from_scene(scene()).resolve().unwrap();
        assert!(
            CaptureRuntimeOptions {
                max_capture_bytes: spec.room_bytes,
                ..Default::default()
            }
            .validate(&spec)
            .is_err()
        );
    }
    #[test]
    fn format_budget_charges_real_pairs_and_rejects_oversize_requests() {
        let mut config = scene();
        config.num_cameras = 2;
        config.playback_steps = 2;
        config.indoor_camera=Some(r#"{"formats":{"mode":"weighted","choices":[{"width":33,"height":17,"weight":2},{"width":17,"height":33,"weight":1}]}}"#.into());
        let spec = CaptureSpec::from_scene(config).resolve().unwrap();
        let choices = [
            CameraExtent {
                width: 33,
                height: 17,
            },
            CameraExtent {
                width: 17,
                height: 33,
            },
        ];
        let largest = choices.iter().map(|e| e.plane_bytes()).max().unwrap();
        assert_eq!(
            spec.captured_room_bytes(),
            largest * 4 * spec.plan.copied.len() as u64
        );
        assert!(
            spec.camera_extents(12, None)
                .unwrap()
                .iter()
                .all(|e| choices.contains(e))
        );
        assert_eq!(spec.camera_extents(12, Some(&choices)).unwrap(), choices);
        assert!(spec.camera_extents(12, Some(&choices[..1])).is_err());
        assert!(
            spec.camera_extents(
                12,
                Some(
                    &[CameraExtent {
                        width: 512,
                        height: 512
                    }; 2]
                )
            )
            .is_err()
        );
    }

    #[test]
    fn policy_identity_includes_color_but_not_request_seed() {
        let mut config = scene();
        config.indoor_seed = Some(42);
        let a = CaptureSpec::from_scene(config.clone()).resolve().unwrap();
        config.indoor_seed = Some(47);
        config.preview_lighting = PreviewLighting::SolariRestir;
        let b = CaptureSpec::from_scene(config.clone()).resolve().unwrap();
        assert_eq!(b.scene().preview_lighting, PreviewLighting::Raster);
        assert_eq!(a.fingerprint, b.fingerprint);
        assert_ne!(
            a.fingerprint,
            CaptureSpec::from_scene(config)
                .color_output(ColorOutput::SrgbRgbF32)
                .resolve()
                .unwrap()
                .fingerprint
        );
    }
}
