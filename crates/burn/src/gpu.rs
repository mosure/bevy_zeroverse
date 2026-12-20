//! Native GPU-resident JIT training. WGPU shares Bevy's exact device/queue and
//! copies textures into Burn storage without host image transfer or completion
//! waits. Opt-in Linux Vulkan/CUDA interop uses an additional device copy and
//! producer fences. Use the renderer's `device()` for model and optimizer too.
use anyhow::{Context as ContextExt, Result, ensure};
use bevy::{
    prelude::*,
    render::{
        RenderApp,
        renderer::{RenderAdapter, RenderDevice, RenderInstance, RenderQueue},
    },
};
use bevy_zeroverse::{
    app::BevyZeroverseConfig,
    camera::CaptureCameraIndex,
    io::image_copy::{GpuCaptureTarget, ImageCopier},
    sample::{CaptureFailure, SamplerState, gpu::GpuSampleSink},
    scene::{RegenerateSceneEvent, ZeroverseSceneType, procedural_indoor},
};
use bevy_zeroverse_capture::formats::{CameraExtent, CameraFormatPolicy};
use bevy_zeroverse_capture::request::OutputPlan;
use burn::{
    backend::wgpu::{AutoCompiler, Wgpu},
    tensor::{Device, Tensor, wgpu::WgpuSetup},
};
use burn_cubecl::tensor::CubeTensor;
use std::{
    any::Any,
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

type Outputs = Option<Arc<OutputPlan>>;

mod color;
#[cfg(all(feature = "cuda_interop", target_os = "linux"))]
mod cuda;
mod diagnostics;
#[cfg(all(feature = "cuda_ipc", target_os = "linux"))]
pub mod ipc;
#[cfg(any(test, all(feature = "cuda_ipc", target_os = "linux")))]
mod packing;
mod spec;
pub use diagnostics::{CudaImportTimings, CudaTransferTimings, GpuCaptureTimings};
pub use spec::{
    AttachmentPlan, CaptureRuntimeOptions, CaptureSpec, ColorOutput, Plane, ResolvedCaptureSpec,
};

#[derive(Clone)]
enum Transport {
    Wgpu,
    #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
    Cuda,
    #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
    CudaOn(Device),
    #[cfg(all(feature = "cuda_ipc", target_os = "linux"))]
    Export,
}

/// Raw planes preserve full precision and the raster oracle contract. All
/// annotation tensors have [height, width, 4] layout, without row padding. RGB
/// channels follow ColorOutput (three or four). Normals are
/// encoded in [0,1]; semantic IDs are integral floats in normal_semantic alpha.
/// Optical flow is forward from this source view; terminal sources are invalid.
pub struct GpuView {
    /// Exposure and original logical ID. Dense calibration and pose live at
    /// metadata.views[timestep * metadata.view_dim as usize + camera].
    pub timestep: usize,
    pub camera: usize,
    pub color: Option<Tensor<3>>,
    pub world_depth: Option<Tensor<3>>,
    pub normal_semantic: Option<Tensor<3>>,
    pub optical_flow: Option<Tensor<3>>,
    /// Forward dx/width, dy/height, source validity, target visibility.
    pub motion_vectors: Option<Tensor<3>>,
    pub co_visibility: Option<Tensor<3>>,
}
/// Small CPU metadata plus GPU images, ordered timestep-major like Sample::views.
/// CPU metadata's image byte vectors are intentionally empty; this type cannot
/// accidentally be passed to the CPU archive/Dataset API as a captured sample.
pub struct GpuSample {
    pub metadata: bevy_zeroverse::sample::Sample,
    /// Only emitted planes, in ascending (timestep, camera) order.
    /// The accompanying metadata always describes the complete admitted rig.
    pub views: Vec<GpuView>,
    /// Contiguous [view,H,W,C] storage when available. Use stack(Color) for a
    /// transport-independent room batch; view tensors share this allocation.
    pub color_batch: Option<Tensor<4>>,
}
impl GpuSample {
    /// A device-resident [view,H,W,channels] room batch in timestep-major order.
    /// RGB remains in the declared color encoding; this never transfers pixels
    /// to the host or applies a second transfer function.
    pub fn stack(&self, plane: Plane) -> Result<Tensor<4>> {
        if plane == Plane::Color
            && let Some(batch) = &self.color_batch
        {
            return Ok(batch.clone());
        }
        let tensors = self
            .views
            .iter()
            .map(|view| {
                view.plane(plane)
                    .cloned()
                    .context("GPU plane was not requested")
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(!tensors.is_empty(), "empty GPU sample");
        ensure!(
            tensors.iter().all(|t| t.dims() == tensors[0].dims()),
            "mixed native camera shapes: access individual views or group equal shapes before stacking"
        );
        Ok(Tensor::stack(tensors, 0))
    }
    /// Explicit qualification guard: reduce on device, read one boolean only.
    /// This adds a completion fence. No image data is mapped; nonfinite color is
    /// deliberately preserved by preprocessing so this detects failed captures.
    pub fn validate_finite(&self) -> Result<()> {
        let mut checks = Vec::new();
        if let Some(batch) = &self.color_batch {
            checks.push(batch.clone().is_finite().all());
        }
        for view in &self.views {
            for tensor in [
                if self.color_batch.is_none() {
                    view.color.as_ref()
                } else {
                    None
                },
                view.world_depth.as_ref(),
                view.normal_semantic.as_ref(),
                view.optical_flow.as_ref(),
                view.motion_vectors.as_ref(),
                view.co_visibility.as_ref(),
            ]
            .into_iter()
            .flatten()
            {
                checks.push(tensor.clone().is_finite().all());
            }
        }
        ensure!(!checks.is_empty(), "empty GPU sample");
        ensure!(
            Tensor::cat(checks, 0).all().into_scalar::<bool>(),
            "nonfinite GPU capture"
        );
        Ok(())
    }
}
impl GpuView {
    pub fn plane(&self, plane: Plane) -> Option<&Tensor<3>> {
        match plane {
            Plane::Color => self.color.as_ref(),
            Plane::WorldDepth => self.world_depth.as_ref(),
            Plane::NormalSemantic => self.normal_semantic.as_ref(),
            Plane::OpticalFlow => self.optical_flow.as_ref(),
            Plane::CoVisibility => self.co_visibility.as_ref(),
        }
    }
    pub fn depth(&self) -> Option<Tensor<3>> {
        self.world_depth
            .as_ref()
            .map(|t| t.clone().slice([0..t.dims()[0], 0..t.dims()[1], 3..4]))
    }
    pub fn semantic_ids(&self) -> Option<Tensor<3>> {
        self.normal_semantic
            .as_ref()
            .map(|t| t.clone().slice([0..t.dims()[0], 0..t.dims()[1], 3..4]))
    }
}

/// Persistent, full-quality indoor renderer. Scene lookahead and tensor
/// allocation are automatic; consumers retain samples for as long as needed.
struct Renderer {
    app: App,
    copiers: QueryState<(&'static ImageCopier, Option<&'static CaptureCameraIndex>)>,
    copy_indices: Vec<usize>,
    device: Option<Device>,
    #[cfg(all(feature = "cuda_ipc", target_os = "linux"))]
    export: Option<ipc::pool::ExportPool>,
    config: BevyZeroverseConfig,
    spec: ResolvedCaptureSpec,
    runtime: CaptureRuntimeOptions,
    queued_seed: Option<u64>,
    next_token: u64,
    tensors: HashMap<u64, Tensor<4>>,
    last_capture_timings: Option<GpuCaptureTimings>,
    #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
    cuda: Option<cuda::Bridge>,
}
mod worker;
pub use worker::{GpuCaptureBuilder, GpuCaptureSession, GpuCompletion, GpuDataset, GpuLiveDataset};

impl Renderer {
    #[cfg(test)]
    fn with_transport(config: BevyZeroverseConfig, transport: Transport) -> Result<Self> {
        Self::configured(
            CaptureSpec::from_scene(config).resolve()?,
            CaptureRuntimeOptions::default(),
            transport,
        )
    }
    fn configured(
        spec: ResolvedCaptureSpec,
        runtime: CaptureRuntimeOptions,
        transport: Transport,
    ) -> Result<Self> {
        runtime.validate(&spec)?;
        if let Some(threads) = runtime.preparation_threads {
            procedural_indoor::preparation::configure_preparation_threads(threads)
                .map_err(anyhow::Error::msg)?;
        }
        let mut config = spec.spec.scene.clone();
        config.indoor_seed.get_or_insert_with(rand::random);
        bevy_zeroverse::headless::setup_globals(
            runtime
                .asset_root
                .as_ref()
                .map(|p| p.display().to_string())
                .or_else(|| std::env::var("BEVY_ASSET_ROOT").ok()),
        );
        let initial_app = match &transport {
            Transport::Wgpu => App::new(),
            #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
            Transport::Cuda | Transport::CudaOn(_) => {
                let mut app = App::new();
                app.insert_resource(cuda::settings());
                app
            }
            #[cfg(all(feature = "cuda_ipc", target_os = "linux"))]
            Transport::Export => {
                let mut app = App::new();
                app.insert_resource(cuda::settings());
                app
            }
        };
        let mut app =
            bevy_zeroverse::headless::try_create_app(Some(initial_app), config.clone(), false)
                .map_err(anyhow::Error::msg)?;
        app.finish();
        let world = app.sub_app(RenderApp).world();
        let adapter = world.resource::<RenderAdapter>();
        let setup = WgpuSetup {
            instance: (**world.resource::<RenderInstance>()).clone(),
            adapter: (**adapter).clone(),
            device: world.resource::<RenderDevice>().wgpu_device().clone(),
            queue: (**world.resource::<RenderQueue>()).clone(),
            backend: adapter.get_info().backend,
        };
        // Use Bevy's normal executor: uploads, light preparation and independent
        // main-world systems must retain the same parallelism as CPU capture.
        // Cleanup transfers RenderApp to the pipelined rendering thread.
        // Clone its instance/device/queue first; handles refer to the same GPU.
        app.cleanup();
        #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
        let mut cuda = match &transport {
            Transport::Cuda => Some(cuda::Bridge::new(&setup)?),
            Transport::CudaOn(device) => Some(cuda::Bridge::on_device(&setup, device.clone())?),
            Transport::Wgpu => None,
            #[cfg(all(feature = "cuda_ipc", target_os = "linux"))]
            Transport::Export => None,
        };
        #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
        if let Some(bridge) = &mut cuda {
            bridge.set_byte_budget(runtime.max_capture_bytes);
        }
        #[cfg(all(feature = "cuda_ipc", target_os = "linux"))]
        let export = if matches!(transport, Transport::Export) {
            Some(ipc::pool::ExportPool::new(
                &setup,
                &spec,
                runtime.max_capture_bytes,
            )?)
        } else {
            None
        };
        let device = match transport {
            Transport::Wgpu => Some(Device::wgpu_options().setup(setup).init()?),
            #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
            Transport::Cuda | Transport::CudaOn(_) => Some(cuda.as_ref().unwrap().device().clone()),
            #[cfg(all(feature = "cuda_ipc", target_os = "linux"))]
            Transport::Export => None,
        };
        app.insert_resource(GpuSampleSink::default());
        app.world_mut()
            .resource_mut::<procedural_indoor::preparation::IndoorPrefetch>()
            .depth = runtime.preparation_depth;
        let copiers = app
            .world_mut()
            .query::<(&ImageCopier, Option<&CaptureCameraIndex>)>();
        let copy_indices = spec.plan.binding_indices();
        Ok(Self {
            app,
            copiers,
            copy_indices,
            device,
            queued_seed: None,
            config,
            spec,
            runtime,
            next_token: 0,
            tensors: HashMap::new(),
            last_capture_timings: None,
            #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
            cuda,
            #[cfg(all(feature = "cuda_ipc", target_os = "linux"))]
            export,
        })
    }
    fn bind_targets(&mut self, expected_views: usize) -> Result<()> {
        // A metadata-only final update never needs more storage. The ECS query
        // follows new camera archetypes across regenerations and borrows each
        // copier directly, including on idle updates while a room is preparing.
        if self.app.world().resource::<GpuSampleSink>().images.len() >= expected_views {
            return Ok(());
        }
        let state = self.app.world().resource::<SamplerState>();
        // Generation keeps the old camera entities alive until the new rig
        // commits. Reserving their slots would leave a gap in the next lease.
        if state.output_plan.is_some() && procedural_indoor::indoor_rig_pending(self.app.world()) {
            return Ok(());
        }
        let mut unbound = self
            .copiers
            .iter(self.app.world())
            .filter(|(copier, id)| state.emits(id.map(|i| i.0)) && !copier.gpu_target_armed());
        // Allocate sparse targets in logical order so a packed lease normally
        // needs one transfer even when ECS archetypes differ between lenses.
        let mut ordered = Vec::new();
        if state.output_plan.is_some() {
            ordered.extend(unbound.by_ref());
            ordered.sort_unstable_by_key(|(_, id)| id.map(|i| i.0));
        }
        let mut copiers = ordered
            .into_iter()
            .chain(unbound)
            .map(|(c, _)| c)
            .peekable();
        while let Some(copier) = copiers.next() {
            if let Some(message) = copier.failure() {
                anyhow::bail!("capture target unavailable: {message}");
            }
            let mut shape = copier.gpu_shape();
            ensure!(
                shape[0] == self.spec.plan.rendered.len(),
                "renderer attachments differ from resolved policy"
            );
            shape[0] = self.spec.plan.copied.len();
            self.next_token = self
                .next_token
                .checked_add(1)
                .context("GPU capture token overflow")?;
            #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
            if let Some(bridge) = &mut self.cuda {
                let mut target = bridge.allocate(shape, self.next_token)?;
                target.source_indices.clone_from(&self.copy_indices);
                copier.bind_gpu_target(target).map_err(anyhow::Error::msg)?;
                continue;
            }
            #[cfg(all(feature = "cuda_ipc", target_os = "linux"))]
            if let Some(export) = &mut self.export {
                let mut target = export.allocate(shape, self.next_token)?;
                target.source_indices.clone_from(&self.copy_indices);
                copier.bind_gpu_target(target).map_err(anyhow::Error::msg)?;
                continue;
            }
            // A host readback can split planes, while this tensor must
            // occupy a single contiguous allocation on the render device.
            let bytes = shape.into_iter().try_fold(4_u64, |n, dimension| {
                n.checked_mul(dimension as u64)
                    .context("GPU tensor size overflow")
            })?;
            let limit = self
                .app
                .world()
                .resource::<RenderDevice>()
                .limits()
                .max_buffer_size;
            ensure!(
                bytes <= limit,
                "GPU capture tensor needs {bytes} bytes, exceeding device buffer limit {limit}"
            );
            let tensor =
                Tensor::<4>::empty(shape, self.device.as_ref().expect("WGPU capture device"));
            // All allocations are resolved on this producer stream. Flush
            // it once before Bevy submits copies, rather than once per view.
            let mut target = target(tensor.clone(), self.next_token, copiers.peek().is_none())?;
            target.source_indices.clone_from(&self.copy_indices);
            copier.bind_gpu_target(target).map_err(anyhow::Error::msg)?;
            self.tensors.insert(self.next_token, tensor);
        }
        Ok(())
    }

    pub fn device(&self) -> &Device {
        self.device
            .as_ref()
            .expect("Vulkan-only exporter has no Burn device")
    }
    #[cfg(test)]
    fn sample_seed(&mut self, seed: u64) -> Result<GpuSample> {
        self.capture(0, seed, None, None, None)
    }
    fn capture(
        &mut self,
        sequence: u64,
        seed: u64,
        rows: Option<bevy_zeroverse_capture::request::CameraRows>,
        extents: Option<Vec<CameraExtent>>,
        outputs: Outputs,
    ) -> Result<GpuSample> {
        let (metadata, images) = self.render(sequence, seed, rows, extents, outputs.clone())?;
        let start = Instant::now();
        let tensors = images
            .into_iter()
            .map(|(_, p)| {
                self.tensors
                    .remove(&p.target.token)
                    .context("unknown GPU target")
            })
            .collect::<Result<Vec<_>>>()?;
        let sample = pack_sample(
            &self.spec,
            self.device(),
            metadata,
            tensors.into_iter().map(|tensor| (tensor, 0)),
            None,
            outputs.as_deref(),
        )?;
        self.tensors.clear();
        if let Some(timing) = &mut self.last_capture_timings {
            timing.tensor_pack_seconds += start.elapsed().as_secs_f64();
            timing.producer_seconds += timing.tensor_pack_seconds;
        }
        Ok(sample)
    }
    fn render(
        &mut self,
        sequence: u64,
        seed: u64,
        rows: Option<bevy_zeroverse_capture::request::CameraRows>,
        extents: Option<Vec<CameraExtent>>,
        outputs: Outputs,
    ) -> Result<(
        bevy_zeroverse::sample::Sample,
        Vec<(usize, bevy_zeroverse::io::image_copy::GpuCapturedImages)>,
    )> {
        let mut sampler =
            SamplerState::for_sample(&self.config, rows, self.spec.clip_key(sequence))
                .map_err(anyhow::Error::msg)?;
        sampler.output_plan = outputs.clone();
        self.last_capture_timings = None;
        let producer_started = Instant::now();
        let before = bevy_zeroverse::sample::CaptureRenderWork::snapshot(self.app.world());
        let geometry_before = self
            .app
            .world()
            .resource::<bevy_zeroverse::render::ground_truth::GroundTruthDiagnostics>()
            .snapshot();
        #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
        if let Some(bridge) = &self.cuda {
            bridge.begin_capture()?;
        }
        self.tensors.clear();
        *self.app.world_mut().resource_mut::<GpuSampleSink>() = GpuSampleSink::default();
        self.app.world_mut().resource_mut::<CaptureFailure>().0 = None;
        self.app.world_mut().resource_mut::<SamplerState>().enabled = false;
        let reset_started = Instant::now();
        self.app
            .world_mut()
            .resource_mut::<procedural_indoor::preparation::IndoorPrefetch>()
            .active_camera_extents = extents.map(|bank| (seed, bank));
        procedural_indoor::reset_indoor_sequence(self.app.world_mut(), seed);
        self.app.world_mut().write_message(RegenerateSceneEvent);
        self.app.update();
        // A reset is also a render frame. Never bind WGPU, CUDA or IPC
        // targets after the renderer has signaled a terminal error.
        if let Some(exit) = self.app.should_exit() {
            anyhow::bail!("GPU renderer exited during scene reset: {exit:?}");
        }
        let sequence_reset_seconds = reset_started.elapsed().as_secs_f64();
        // Preserve the continuous sequence so complete future-room uploads and
        // lighting preparation can overlap capture, just like the CPU transport.
        sampler.regenerate_scene = self
            .app
            .world()
            .resource::<procedural_indoor::preparation::IndoorPrefetch>()
            .explicit_seeds
            .is_none();
        self.app.insert_resource(sampler);
        let start = Instant::now();
        let waiting_before = self
            .app
            .world()
            .resource::<bevy_zeroverse::sample::CaptureProgress>()
            .waiting_updates;
        let mut updates = 0_u64;
        let mut target_binding_seconds = 0.0_f64;
        let mut app_update_seconds = 0.0_f64;
        let expected_views = outputs.as_ref().map_or(self.spec.views, |p| p.view_count());
        while self.app.world().resource::<SamplerState>().enabled {
            ensure!(
                start.elapsed() < self.runtime.capture_timeout,
                "GPU capture timed out for seed {seed} after {updates} updates: {}",
                diagnostics::timeout_context(self.app.world())
            );
            let binding_started = Instant::now();
            self.bind_targets(expected_views)?;
            target_binding_seconds += binding_started.elapsed().as_secs_f64();
            let update_started = Instant::now();
            self.app.update();
            app_update_seconds += update_started.elapsed().as_secs_f64();
            updates += 1;
            if let Some(exit) = self.app.should_exit() {
                anyhow::bail!("GPU renderer exited: {exit:?}");
            }
            if let Some(error) =
                bevy_zeroverse::sample::failure::take_capture_failure(self.app.world_mut())
            {
                if matches!(
                    error,
                    bevy_zeroverse::sample::failure::CaptureError::Rejected { retired: true, .. }
                ) {
                    self.tensors.clear();
                    #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
                    if let Some(bridge) = &mut self.cuda {
                        bridge.retire_rejection()?;
                    }
                    #[cfg(all(feature = "cuda_ipc", target_os = "linux"))]
                    if let Some(export) = &mut self.export {
                        export.retire_rejection()?;
                    }
                }
                return Err(error.into());
            }
        }
        bevy::log::debug!(target: "bevy_zeroverse_burn::gpu", seed, updates, target_binding_seconds, app_update_seconds, waiting_updates = self.app.world().resource::<bevy_zeroverse::sample::CaptureProgress>().waiting_updates - waiting_before, seconds = start.elapsed().as_secs_f64(), "GPU capture submitted");
        let mut sink = std::mem::take(&mut *self.app.world_mut().resource_mut::<GpuSampleSink>());
        for (copier, _) in self.copiers.iter(self.app.world()) {
            copier.unbind_idle_gpu_target();
        }
        let interop_started = Instant::now();
        #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
        if let Some(bridge) = &mut self.cuda {
            self.tensors = bridge.finish(sink.images.iter().map(|(_, p)| p.target.token))?;
        }
        let interop_finish_seconds = interop_started.elapsed().as_secs_f64();
        let tensor_pack_started = Instant::now();
        let captured_storage_bytes = sink.images.iter().map(|(_, p)| p.target.byte_len).sum();
        let mut metadata = sink
            .metadata
            .take()
            .context("GPU capture finished without metadata")?;
        if let Some(object) = metadata
            .indoor_render_metadata
            .as_mut()
            .and_then(|m| m.as_object_mut())
        {
            let transport = serde_json::json!({
                "backend": "wgpu", "host_image_bytes": 0,
                "base_gpu_copies_per_attachment": 1,
                "shared_device_and_queue": true,
                "producer_completion_fence": false,
                "allocated_host_readback_bytes": self.copiers.iter(self.app.world()).map(|(c,_)|c.allocated_readback_bytes()).sum::<u64>(),
                "padding_removal": "GPU only, if required by image width"
            });
            #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
            let transport = if self.cuda.is_some() {
                serde_json::json!({
                    "backend": "vulkan_cuda", "host_image_bytes": 0,
                    "base_gpu_copies_per_attachment": 2,
                    "shared_physical_device_verified_by_uuid": true,
                    "shared_external_device_memory": true,
                    "producer_completion_fence": true,
                    "padding_removal": "GPU only, if required by image width"
                })
            } else {
                transport
            };
            object.insert("gpu_tensor_contract".into(), serde_json::json!({
                "version": 2, "layout": "HWC", "dtype": "float32",
                "color_output": self.spec.color_output(), "attachments": self.spec.plan,
                "capture_policy": self.spec.fingerprint,
                "source_color": if metadata.color_encoding == bevy_zeroverse::render::color::ColorEncoding::LinearHdr {"unbounded display-linear RGBA"} else {"tonemapped linear RGBA"}, "world_depth": "world XYZ; alpha is metric camera Z for pinhole or ray range for angular fisheye (per-view calibration)",
                "normal_semantic": "view normal encoded in [0,1] and integer semantic class ID",
                "optical_flow": "forward pixel dx/dy, source validity, target visibility",
                "co_visibility": "camera membership bits, peer count, source validity, zero",
                "transport": transport
            }));
        }
        sink.images.sort_by_key(|(index, _)| *index);
        ensure!(
            metadata.views.len() == self.spec.views
                && sink.images.len() == expected_views
                && sink
                    .images
                    .iter()
                    .enumerate()
                    .all(|(k, (actual, _))| *actual
                        == outputs.as_ref().map_or(k, |p| p.dense_index(k))),
            "GPU views and metadata do not align"
        );
        verify_output_receipt(&metadata, outputs.as_deref())?;
        self.queued_seed = if self
            .app
            .world()
            .resource::<procedural_indoor::preparation::IndoorPrefetch>()
            .explicit_seeds
            .is_none()
        {
            seed.checked_add(1)
        } else {
            None
        };
        let tensor_pack_seconds = tensor_pack_started.elapsed().as_secs_f64();
        let geometry_after = self
            .app
            .world()
            .resource::<bevy_zeroverse::render::ground_truth::GroundTruthDiagnostics>()
            .snapshot();
        #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
        let cuda = self.cuda.as_ref().map(|bridge| bridge.last_timings.clone());
        #[cfg(not(all(feature = "cuda_interop", target_os = "linux")))]
        let cuda = None;
        self.last_capture_timings = Some(GpuCaptureTimings {
            seed,
            views: expected_views,
            render_work: bevy_zeroverse::sample::CaptureRenderWork::snapshot(self.app.world())
                .since(before),
            updates,
            waiting_updates: self
                .app
                .world()
                .resource::<bevy_zeroverse::sample::CaptureProgress>()
                .waiting_updates
                - waiting_before,
            sequence_reset_seconds,
            target_binding_seconds,
            app_update_seconds,
            interop_finish_seconds,
            tensor_pack_seconds,
            producer_seconds: producer_started.elapsed().as_secs_f64(),
            captured_storage_bytes,
            geometry_uploaded_bytes: geometry_after.geometry_uploaded_bytes
                - geometry_before.geometry_uploaded_bytes,
            geometry_uploads: geometry_after.geometry_uploads - geometry_before.geometry_uploads,
            deformation_uploads: geometry_after.deformation_uploads
                - geometry_before.deformation_uploads,
            flow_uploaded_bytes: geometry_after.flow_uploaded_bytes
                - geometry_before.flow_uploaded_bytes,
            flow_pair_reuses: geometry_after.flow_pair_reuses - geometry_before.flow_pair_reuses,
            cuda,
            cuda_import: None,
        });
        Ok((metadata, sink.images))
    }
}

fn verify_output_receipt(
    metadata: &bevy_zeroverse::sample::Sample,
    outputs: Option<&OutputPlan>,
) -> Result<()> {
    let receipt = metadata.indoor_render_metadata.as_ref();
    let rows = receipt.and_then(|m| m.get("output_cameras_by_timestep"));
    let digest = receipt.and_then(|m| m.get("output_cameras_sha256"));
    if let Some(p) = outputs {
        let expected = p.rows();
        let hash = bevy_zeroverse_capture::provenance::sha(&serde_json::to_vec(&expected)?);
        ensure!(
            rows == Some(&serde_json::to_value(expected)?)
                && digest.and_then(|v| v.as_str()) == Some(hash.as_str()),
            "GPU output schedule differs from request"
        );
    } else {
        ensure!(
            rows.is_none() && digest.is_none(),
            "unexpected GPU output selection"
        );
    }
    Ok(())
}

/// Each input identifies its first copied plane. Equal-sized IPC views share
/// a converted color batch. Only metadata is indexed by dense rig position.
fn pack_sample<T: std::borrow::Borrow<Tensor<4>>>(
    spec: &ResolvedCaptureSpec,
    device: &Device,
    mut metadata: bevy_zeroverse::sample::Sample,
    tensors: impl ExactSizeIterator<Item = (T, usize)>,
    color_batch: Option<Tensor<4>>,
    outputs: Option<&OutputPlan>,
) -> Result<GpuSample> {
    ensure!(
        tensors.len() == outputs.map_or(spec.views, OutputPlan::view_count)
            && metadata.views.len() == spec.views
            && metadata.view_dim as usize == spec.scene().num_cameras,
        "GPU view count or camera order stride mismatch"
    );
    let legacy = [spec.scene().width as u32, spec.scene().height as u32];
    let cameras = metadata.view_dim as usize;
    let flow = spec
        .spec
        .scene
        .render_modes
        .iter()
        .any(bevy_zeroverse::render::RenderMode::is_flow);
    let mut views = Vec::with_capacity(tensors.len());
    for (ordinal, (tensor, first_plane)) in tensors.enumerate() {
        let index = outputs.map_or(ordinal, |p| p.dense_index(ordinal));
        let [width, height] = metadata.views[index].image_size(legacy).map(|v| v as usize);
        let tensor = tensor.borrow();
        let [planes, h, pitch, channels] = tensor.dims();
        ensure!(
            h == height
                && pitch == width.div_ceil(16) * 16
                && channels == 4
                && first_plane + spec.plan.copied.len() <= planes,
            "GPU tensor shape differs from native camera calibration"
        );
        let plane = |offset: usize| {
            let i = first_plane + offset;
            tensor
                .clone()
                .slice([i..i + 1, 0..height, 0..width, 0..4])
                .reshape([height, width, 4])
        };
        let optional = |kind| spec.plan.index(kind).map(plane);
        let color = if let Some(batch) = &color_batch {
            Some(
                batch
                    .clone()
                    .slice([
                        ordinal..ordinal + 1,
                        0..height,
                        0..width,
                        0..spec.color_output().channels(),
                    ])
                    .reshape([height, width, spec.color_output().channels()]),
            )
        } else {
            spec.plan
                .index(Plane::Color)
                .map(|i| {
                    color::convert(tensor.clone(), first_plane + i, width, spec.color_output())
                })
                .transpose()?
        };
        views.push(GpuView {
            timestep: index / cameras,
            camera: index % cameras,
            color,
            world_depth: optional(Plane::WorldDepth),
            normal_semantic: optional(Plane::NormalSemantic),
            // Target zero has no preceding source. Its flow is never exported.
            optical_flow: if index >= cameras {
                optional(Plane::OpticalFlow)
            } else {
                None
            },
            motion_vectors: None,
            co_visibility: optional(Plane::CoVisibility),
        });
    }
    if flow {
        let output_flow = spec
            .scene()
            .render_modes
            .contains(&bevy_zeroverse::render::RenderMode::OpticalFlow);
        let output_vectors = spec
            .scene()
            .render_modes
            .contains(&bevy_zeroverse::render::RenderMode::MotionVectors);
        // All terminal flows are invalid zeros. Share that immutable device
        // allocation across cameras and normalized-vector aliases.
        let mut terminal = HashMap::new();
        // The raster writes source N-1 when target N is rendered. Shift by
        // one timestep exactly like CPU export; terminal sources are invalid.
        for source in 0..views.len() {
            let [width, height] = metadata.views[source]
                .image_size(legacy)
                .map(|v| v as usize);
            let next = source + cameras;
            let pixels = if next < views.len() {
                views[next]
                    .optical_flow
                    .take()
                    .context("optical flow dependency missing")?
            } else {
                terminal
                    .entry([height, width])
                    .or_insert_with(|| Tensor::zeros([height, width, 4], device))
                    .clone()
            };
            if output_vectors {
                views[source].motion_vectors = Some(if next < views.len() {
                    Tensor::cat(
                        vec![
                            pixels.clone().slice([0..height, 0..width, 0..1]) / width as f32,
                            pixels.clone().slice([0..height, 0..width, 1..2]) / height as f32,
                            pixels.clone().slice([0..height, 0..width, 2..4]),
                        ],
                        2,
                    )
                } else {
                    terminal
                        .entry([height, width])
                        .or_insert_with(|| Tensor::zeros([height, width, 4], device))
                        .clone()
                });
            }
            views[source].optical_flow = output_flow.then_some(pixels);
        }
    }
    metadata.color_encoding = if spec.color_output().is_srgb() {
        bevy_zeroverse::render::color::ColorEncoding::Srgb
    } else if metadata.color_encoding == bevy_zeroverse::render::color::ColorEncoding::LinearHdr {
        metadata.color_encoding
    } else {
        bevy_zeroverse::render::color::ColorEncoding::TonemappedLinear
    };
    Ok(GpuSample {
        metadata,
        views,
        color_batch,
    })
}

fn target(tensor: Tensor<4>, token: u64, flush: bool) -> Result<GpuCaptureTarget> {
    let bytes = tensor.dims().iter().product::<usize>() as u64 * 4;
    let primitive = primitive(tensor)?;
    let resource = primitive
        .client
        .get_resource::<burn::cubecl::wgpu::WgpuServer<AutoCompiler>>(primitive.handle.clone())?;
    if flush {
        primitive.client.flush()?;
    }
    let view = resource.resource();
    ensure!(view.size >= bytes, "GPU tensor allocation is undersized");
    Ok(GpuCaptureTarget {
        token,
        source_indices: Vec::new(),
        buffer: view.buffer.clone(),
        offset: view.offset,
        byte_len: bytes,
        lease: Arc::new(resource),
    })
}

fn primitive(tensor: Tensor<4>) -> Result<CubeTensor> {
    let primitive = tensor
        .try_into_primitive::<Wgpu>()
        // Burn 0.22 uses the same Cube backend for WGPU and CUDA tensors.
        .map_err(|e| anyhow::anyhow!("GPU capture requires a Cube tensor: {e:?}"))?;
    let primitive: Box<dyn Any> = Box::new(primitive);
    let primitive = match primitive.downcast::<CubeTensor>() {
        Ok(tensor) => *tensor,
        Err(primitive) => {
            #[cfg(feature = "gpu_tensor_fusion")]
            {
                let tensor = primitive
                    .downcast::<burn_fusion::FusionTensor<burn_cubecl::fusion::FusionCubeRuntime>>()
                    .map_err(|_| anyhow::anyhow!("unknown Cube GPU primitive"))?;
                tensor
                    .client
                    .clone()
                    .resolve_tensor_float::<burn::backend::wgpu::CubeBackend>(*tensor)
            }
            #[cfg(not(feature = "gpu_tensor_fusion"))]
            {
                drop(primitive);
                anyhow::bail!(
                    "Burn fusion is enabled: enable bevy_zeroverse_burn/gpu_tensor_fusion too"
                );
            }
        }
    };
    ensure!(
        primitive.dtype == burn::tensor::DType::F32
            && primitive.is_contiguous()
            && !primitive.meta.is_tiled(),
        "GPU capture requires plain contiguous float32 tensor allocation"
    );
    Ok(primitive)
}

#[cfg(test)]
mod tests {
    mod eligibility;
    mod formats;
    mod outputs;
    mod packing;
    mod people;
    mod temporal;
    use super::*;
    use bevy_zeroverse::{
        headless::update_capture,
        io::channels,
        render::{RenderMode, depth::DepthFormat, glass::AnnotationGlass},
    };

    pub(super) fn setup_test_assets() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .unwrap();
        bevy_zeroverse::headless::setup_globals(Some(root.display().to_string()));
    }

    fn cpu_capture(dataset: &mut Renderer, seed: u64) -> bevy_zeroverse::sample::Sample {
        let sampler = SamplerState::from_config(&dataset.config);
        cpu_capture_with(dataset, seed, sampler)
    }

    fn cpu_capture_with(
        dataset: &mut Renderer,
        seed: u64,
        mut sampler: SamplerState,
    ) -> bevy_zeroverse::sample::Sample {
        dataset.app.world_mut().remove_resource::<GpuSampleSink>();
        procedural_indoor::reset_indoor_sequence(dataset.app.world_mut(), seed);
        dataset.app.world_mut().write_message(RegenerateSceneEvent);
        dataset.app.update();
        sampler.regenerate_scene = false;
        dataset.app.insert_resource(sampler);
        let start = Instant::now();
        while dataset.app.world().resource::<SamplerState>().enabled {
            assert!(start.elapsed() < Duration::from_secs(120));
            update_capture(&mut dataset.app);
            if let Some(failure) = &dataset.app.world().resource::<CaptureFailure>().0 {
                panic!("CPU archive capture of seed {seed} failed: {failure}");
            }
        }
        let sample = channels::sample_receiver()
            .unwrap()
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(1))
            .unwrap();
        dataset.app.insert_resource(GpuSampleSink::default());
        sample
    }
    pub(super) fn values(tensor: Tensor<3>) -> Vec<f32> {
        tensor.into_data().try_to_vec().unwrap()
    }
    pub(super) fn equal_plane(actual: Vec<f32>, expected: Vec<f32>, description: &str) {
        assert_eq!(actual.len(), expected.len());
        let different = actual
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let max = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0_f32, f32::max);
        assert_eq!(
            different, 0,
            "{description}: {different} changed values, max error {max}"
        );
    }
    fn floats(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_ne_bytes(*v))
            .collect()
    }

    #[test]
    #[ignore = "native GPU: RGB-only has no annotation pass and GPU sRGB matches CPU archive oracle"]
    fn rgb_only_srgb_matches_archive_oracle() -> Result<()> {
        check_rgb_archive(None, 0)
    }

    #[test]
    #[ignore = "native GPU: RGB sensor effects survive same-device sRGB conversion at SSAA 1"]
    fn rgb_sensor_srgb_matches_archive_oracle() -> Result<()> {
        check_rgb_archive(Some(r#"{"sensor":{"probability":1}}"#), 1)
    }

    fn check_rgb_archive(appearance: Option<&str>, ssaa_factor: u32) -> Result<()> {
        setup_test_assets();
        channels::init_channels();
        let config = BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::ProceduralIndoor,
            indoor_seed: Some(6),
            indoor_appearance: appearance.map(str::to_owned),
            ssaa_factor,
            num_cameras: 3,
            width: 129.,
            height: 97.,
            playback_steps: 1,
            render_modes: vec![RenderMode::Color],
            ..default()
        };
        let spec = CaptureSpec::from_scene(config)
            .color_output(ColorOutput::SrgbRgbF32)
            .resolve()?;
        let mut renderer =
            Renderer::configured(spec, CaptureRuntimeOptions::default(), Transport::Wgpu)?;
        let gpu = renderer.sample_seed(6)?;
        let timings = renderer.last_capture_timings.as_ref().unwrap();
        assert_eq!(timings.geometry_uploaded_bytes, 0);
        assert_eq!(timings.geometry_uploads, 0);
        assert_eq!(timings.captured_storage_bytes, 3 * 144 * 97 * 16);
        assert_eq!(
            gpu.metadata.color_encoding,
            bevy_zeroverse::render::color::ColorEncoding::Srgb
        );
        gpu.validate_finite()?;
        let cpu = cpu_capture(&mut renderer, 6);
        let sensor = |sample: &bevy_zeroverse::sample::Sample| {
            sample
                .indoor_render_metadata
                .as_ref()
                .and_then(|m| m.get("camera_sensor"))
                .cloned()
                .unwrap_or_default()
        };
        assert_eq!(sensor(&gpu.metadata), sensor(&cpu));
        assert_eq!(sensor(&cpu).is_object(), appearance.is_some());
        for (actual, expected) in gpu.views.iter().zip(cpu.views.iter()) {
            assert!(actual.world_depth.is_none() && actual.normal_semantic.is_none());
            let actual = values(actual.color.clone().unwrap());
            let expected = floats(&expected.color)
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|pixel| {
                    pixel[..3]
                        .iter()
                        .map(|v| bevy_zeroverse::render::color::linear_to_srgb(*v))
                })
                .collect::<Vec<_>>();
            assert_eq!(actual.len(), expected.len());
            let error = actual
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(error < 3e-6, "sRGB rendered maximum error: {error}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "native GPU: same-scene CPU/GPU parity, row padding, glass, retained allocations and replay"]
    fn gpu_transport_matches_cpu_capture_and_retains_old_samples() -> Result<()> {
        transport_parity(
            Transport::Wgpu,
            bevy_zeroverse::scene::procedural_indoor::layout::IndoorLayout::Mixed,
            1,
        )
    }

    #[test]
    #[ignore = "native GPU: new tiered program, poses, float32 annotations and retained tensors"]
    fn public_program_gpu_transport_matches_cpu_capture() -> Result<()> {
        transport_parity(
            Transport::Wgpu,
            bevy_zeroverse::scene::procedural_indoor::layout::IndoorLayout::LectureHall,
            1,
        )
    }

    #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
    #[test]
    #[ignore = "native NVIDIA GPU: Vulkan/CUDA exact annotation parity, padding and retained allocations"]
    fn cuda_transport_matches_cpu_capture_and_retains_old_samples() -> Result<()> {
        transport_parity(
            Transport::Cuda,
            bevy_zeroverse::scene::procedural_indoor::layout::IndoorLayout::Mixed,
            1,
        )
    }

    #[test]
    #[ignore = "native GPU: supersampled RGB and final-grid annotations share the WGPU device"]
    fn ssaa_wgpu_transport_parity() -> Result<()> {
        transport_parity(
            Transport::Wgpu,
            bevy_zeroverse::scene::procedural_indoor::layout::IndoorLayout::Mixed,
            2,
        )
    }

    #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
    #[test]
    #[ignore = "native NVIDIA GPU: supersampled Vulkan/CUDA transport and retained tensors"]
    fn ssaa_cuda_transport_parity() -> Result<()> {
        transport_parity(
            Transport::Cuda,
            bevy_zeroverse::scene::procedural_indoor::layout::IndoorLayout::Mixed,
            2,
        )
    }

    fn transport_parity(
        transport: Transport,
        layout: bevy_zeroverse::scene::procedural_indoor::layout::IndoorLayout,
        ssaa_factor: u32,
    ) -> Result<()> {
        setup_test_assets();
        channels::init_channels();
        let mut dataset = Renderer::with_transport(
            BevyZeroverseConfig {
                scene_type: ZeroverseSceneType::ProceduralIndoor,
                indoor_layout: layout,
                ssaa_factor,
                indoor_seed: Some(6),
                num_cameras: 3,
                width: 321.,
                height: 239.,
                playback_steps: 2,
                indoor_human_density: 0.25,
                indoor_camera: Some(r#"{"principal_point_jitter":[0.12,0.12],"multiview":{"graph":"connected","target_variation":0.7}}"#.into()),
                depth_format: DepthFormat::Linear,
                z_depth: true,
                render_modes: vec![
                    RenderMode::Color,
                    RenderMode::Depth,
                    RenderMode::Normal,
                    RenderMode::Position,
                    RenderMode::Semantic,
                    RenderMode::OpticalFlow,
                    RenderMode::MotionVectors,
                    RenderMode::CoVisibility,
                ],
                ..default()
            },
            transport,
        )?;
        let mut retained = None;
        for policy in [AnnotationGlass::Surface, AnnotationGlass::Through] {
            let _ = channels::take_capture_telemetry();
            dataset.config.annotation_glass = policy;
            dataset
                .app
                .world_mut()
                .resource_mut::<BevyZeroverseConfig>()
                .annotation_glass = policy;
            let gpu = dataset.sample_seed(6)?;
            assert!(
                channels::take_capture_telemetry().is_none(),
                "tensor renderers must not publish channel-consumer telemetry"
            );
            if retained.is_none() {
                assert!(
                    dataset
                        .app
                        .world_mut()
                        .query::<&ImageCopier>()
                        .iter(dataset.app.world())
                        .all(|copier| copier.allocated_readback_bytes() == 0),
                    "GPU capture allocated unused CPU readback storage"
                );
            }
            let cpu = cpu_capture(&mut dataset, 6);
            let telemetry = channels::take_capture_telemetry().expect("CPU capture diagnostics");
            assert_eq!(
                gpu.metadata.indoor_render_metadata.as_ref().unwrap()["capture_transport"],
                "queue-ordered GPU-resident consumer buffers"
            );
            assert_eq!(
                cpu.indoor_render_metadata.as_ref().unwrap()["capture_transport"],
                "requested asynchronous queue-ordered GPU readback"
            );
            assert_eq!(telemetry.seed, Some(6));
            assert!(telemetry.preparation.is_some());
            assert!(
                dataset
                    .app
                    .world_mut()
                    .query::<&ImageCopier>()
                    .iter(dataset.app.world())
                    .all(|copier| copier.allocated_readback_bytes() > 0),
                "CPU fallback did not allocate its readback storage"
            );
            assert_eq!(gpu.metadata.aabb, cpu.aabb);
            assert_eq!(gpu.metadata.sampling, cpu.sampling);
            assert_eq!(
                cpu.sampling.map_or(1, |policy| policy.ssaa_factor),
                ssaa_factor
            );
            assert!(
                !cpu.human_poses.is_empty(),
                "pose parity requires a populated scene"
            );
            assert_eq!(gpu.metadata.human_instance_ids, cpu.human_instance_ids);
            assert_eq!(gpu.metadata.human_bone_names, cpu.human_bone_names);
            assert_eq!(gpu.metadata.human_bone_parents, cpu.human_bone_parents);
            assert_eq!(gpu.metadata.human_pose_steps, cpu.human_pose_steps);
            assert_eq!(gpu.metadata.human_poses, cpu.human_poses);
            assert_eq!(gpu.metadata.annotation_glass, policy);
            assert_eq!(gpu.metadata.views.len(), cpu.views.len());
            for (index, (actual, expected)) in gpu.views.iter().zip(&cpu.views).enumerate() {
                assert_eq!(
                    gpu.metadata
                        .human_poses_for_view(index)
                        .map_err(anyhow::Error::msg)?,
                    cpu.human_poses_for_view(index)
                        .map_err(anyhow::Error::msg)?
                );
                assert_eq!(gpu.metadata.views[index].calibration, expected.calibration);
                let calibration = expected
                    .calibration
                    .as_ref()
                    .expect("full camera calibration");
                assert_ne!(
                    calibration.k[0][2],
                    321. * 0.5,
                    "shifted projection was not exercised"
                );
                assert_eq!(actual.color.as_ref().unwrap().dims(), [239, 321, 4]);
                let vectors = values(actual.motion_vectors.clone().unwrap());
                let expected_vectors = floats(&expected.motion_vectors);
                assert_eq!(vectors.len(), expected_vectors.len());
                assert!(
                    vectors
                        .iter()
                        .zip(expected_vectors)
                        .all(|(a, b)| (a - b).abs() <= 2e-6),
                    "normalized motion-vector mismatch"
                );
                assert_eq!(
                    gpu.metadata.views[index].world_from_view,
                    expected.world_from_view
                );
                equal_plane(
                    values(actual.color.clone().unwrap()),
                    floats(&expected.color),
                    &format!("RGB {index} {policy:?}"),
                );
                equal_plane(
                    values(actual.co_visibility.clone().unwrap()),
                    floats(&expected.co_visibility),
                    "co-visibility",
                );
                equal_plane(
                    values(actual.optical_flow.clone().unwrap()),
                    floats(&expected.optical_flow),
                    "forward optical flow",
                );
                let wd = values(actual.world_depth.clone().unwrap());
                let ns = values(actual.normal_semantic.clone().unwrap());
                let depths = floats(&expected.depth);
                let normals = floats(&expected.normal);
                let positions = floats(&expected.position);
                let semantic = floats(&expected.semantic);
                for pixel in 0..321 * 239 {
                    let k = pixel * 4;
                    let hit = wd[k + 3] > 0.;
                    assert_eq!(wd[k + 3], depths[k]);
                    assert_eq!(&ns[k..k + 3], &normals[k..k + 3]);
                    if hit {
                        for channel in 0..3 {
                            let min = cpu.aabb[0][channel];
                            let range = (cpu.aabb[1][channel] - min).max(1e-5);
                            assert_eq!((wd[k + channel] - min) / range, positions[k + channel]);
                        }
                        let id = ns[k + 3] as u32;
                        let color = bevy_zeroverse::render::ground_truth::semantic_label(id)
                            .unwrap()
                            .color()
                            .to_linear()
                            .to_f32_array();
                        assert_eq!(&color[..3], &semantic[k..k + 3]);
                    }
                }
            }
            retained = Some(gpu);
        }
        let retained = retained.unwrap();
        let original = values(retained.views[0].color.clone().unwrap());
        assert!(
            retained
                .metadata
                .views
                .iter()
                .all(|v| v.color.is_empty() && v.depth.is_empty() && v.normal.is_empty())
        );
        equal_plane(
            values(retained.views[0].color.clone().unwrap() * 0.5 + 0.25),
            original.iter().map(|v| v * 0.5 + 0.25).collect(),
            "consumer arithmetic on training device",
        );
        for seed in 7..11 {
            let _ = dataset.sample_seed(seed)?;
        }
        assert_eq!(
            original,
            values(retained.views[0].color.clone().unwrap()),
            "new rooms reused a retained tensor allocation"
        );
        #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
        if let Some(bridge) = &mut dataset.cuda {
            assert!(bridge.finish(std::iter::empty()).is_err());
            assert!(
                bridge.begin_capture().is_err(),
                "failed batches must fail closed"
            );
        }
        drop(dataset);
        equal_plane(
            values(retained.views[0].color.clone().unwrap()),
            original,
            "tensor survives renderer destruction",
        );
        Ok(())
    }

    #[test]
    #[ignore = "native GPU: aligned 512x512 planes share the capture allocation without GPU slicing copies"]
    fn gpu_aligned_planes_share_capture_allocation() -> Result<()> {
        // Capture tensors live on the Bevy device registered with Burn. A
        // standalone default device can select a different adapter or limits.
        setup_test_assets();
        let dataset = GpuLiveDataset::indoor()?;
        let tensor = Tensor::<4>::empty([5, 512, 512, 4], dataset.device());
        let allocation = target(tensor.clone(), 0, true)?;
        for plane in 0..5 {
            let view = tensor
                .clone()
                .slice([plane..plane + 1, 0..512, 0..512, 0..4]);
            let view = target(view, 0, true)?;
            assert_eq!(view.buffer, allocation.buffer);
            assert_eq!(
                view.offset,
                allocation.offset + plane as u64 * 512 * 512 * 16
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "native GPU: bounded worker sequencing, indexed replay and tensor lifetime"]
    fn gpu_worker_preserves_stream_seeds_across_indexed_capture() -> Result<()> {
        worker_lifetime(Transport::Wgpu)
    }

    #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
    #[test]
    #[ignore = "native NVIDIA GPU: CUDA worker sequencing, consumer thread and shutdown lifetime"]
    fn cuda_worker_preserves_stream_seeds_across_indexed_capture() -> Result<()> {
        worker_lifetime(Transport::Cuda)
    }

    fn worker_lifetime(transport: Transport) -> Result<()> {
        setup_test_assets();
        let config = BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::ProceduralIndoor,
            indoor_seed: Some(6),
            num_cameras: 3,
            width: 128.,
            height: 128.,
            playback_steps: 1,
            indoor_human_density: 0.25,
            ..default()
        };
        let mut dataset = match transport {
            Transport::Wgpu => GpuLiveDataset::new(config)?,
            #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
            Transport::Cuda => GpuLiveDataset::new_cuda(config)?,
            #[cfg(all(feature = "cuda_interop", target_os = "linux"))]
            _ => unreachable!(),
        };
        let retained = dataset.next_sample()?;
        assert_eq!(retained.metadata.indoor.as_ref().unwrap().seed, 6);
        let first_timings = dataset.last_capture_timings().unwrap().clone();
        assert_eq!(first_timings.seed, 6);
        assert_eq!(first_timings.views, retained.views.len());
        assert_eq!(first_timings.captured_storage_bytes, 3 * 128 * 128 * 16);
        assert!(first_timings.producer_seconds.is_finite() && first_timings.producer_seconds > 0.);
        let before = values(retained.views[0].color.clone().unwrap());
        let sample = dataset.next_sample()?;
        assert_eq!(sample.metadata.indoor.as_ref().unwrap().seed, 7);
        let indexed = dataset.sample_seed(19)?;
        assert_eq!(indexed.metadata.indoor.as_ref().unwrap().seed, 19);
        assert_eq!(dataset.last_capture_timings().unwrap().seed, 19);
        assert_eq!(
            first_timings.seed, 6,
            "lookahead never overwrites received diagnostics"
        );
        for seed in 8..11 {
            let sample = dataset.next_sample()?;
            assert_eq!(sample.metadata.indoor.as_ref().unwrap().seed, seed);
            assert!(
                values(sample.views[0].color.clone().unwrap())
                    .iter()
                    .any(|v| *v > 0.1)
            );
        }
        equal_plane(
            values(retained.views[0].color.clone().unwrap()),
            before,
            "retained worker tensor",
        );
        let dataset = dataset.into_dataset(2);
        use burn::data::dataset::Dataset;
        assert_eq!(dataset.len(), 2);
        let sample = dataset.get(0).map_err(|e| anyhow::anyhow!(e.to_string()))?;
        assert_eq!(sample.metadata.indoor.as_ref().unwrap().seed, 11);
        let sample = dataset.get(0).map_err(|e| anyhow::anyhow!(e.to_string()))?;
        assert_eq!(sample.metadata.indoor.as_ref().unwrap().seed, 12);
        drop(dataset);
        assert!(
            values(retained.views[0].color.clone().unwrap())
                .iter()
                .any(|v| *v > 0.1)
        );
        Ok(())
    }
}

#[cfg(test)]
mod material_qualification;
