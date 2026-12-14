// TODO: bevy/multi_threaded support - see: https://github.com/bevyengine/bevy/pull/13006/files

pub mod channels {
    use std::sync::{
        mpsc::{self, Receiver, Sender},
        Arc, Mutex,
    };

    use once_cell::sync::OnceCell;

    use crate::sample::Sample;

    /// An indexed indoor request regenerates exactly this seed before capture.
    /// A default request advances the existing scene stream.
    #[derive(Clone, Debug, Default)]
    pub struct AppFrameRequest {
        pub indoor_seed: Option<u64>,
        /// Global address independent of the renderer's startup seed and prefetch cursor.
        pub clip_key: Option<bevy_zeroverse_capture::temporal::ClipKey>,
        pub camera_extents: Option<Vec<bevy_zeroverse_capture::formats::CameraExtent>>,
        pub rgb_artifact_eligible_cameras_by_timestep:
            Option<bevy_zeroverse_capture::request::CameraRows>,
        /// Future consecutive indoor rooms to prepare on the CPU (capped at 4).
        /// Limit to remaining requests; zero disables speculative preparation.
        pub prefetch_indoor: usize,
        /// Optional exact banks for the next consecutive requests. An empty
        /// plan lets each future room sample from the generator policy.
        pub planned_camera_extents: Vec<Option<Vec<crate::camera::formats::CameraExtent>>>,
        /// During consumer idle, permit one known successor's asset/GI preflight.
        /// Demand-controlled producers use `CpuOnly`: dispatched CPU jobs finish,
        /// but the app does not update, upload or dispatch future GPU work.
        pub idle_work: IdleWork,
        /// Retire typed construction rejections so a controlled caller can continue.
        /// Disabled unless an explicit bounded rejection policy was selected.
        pub recover_scene_rejections: bool,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum IdleWork {
        CpuOnly,
        #[default]
        Preflight,
    }

    pub static APP_FRAME_RECEIVER: OnceCell<Arc<Mutex<Receiver<AppFrameRequest>>>> =
        OnceCell::new();
    pub static APP_FRAME_SENDER: OnceCell<Sender<AppFrameRequest>> = OnceCell::new();

    pub static SAMPLE_RECEIVER: OnceCell<Arc<Mutex<Receiver<Sample>>>> = OnceCell::new();
    pub static SAMPLE_SENDER: OnceCell<Sender<Sample>> = OnceCell::new();
    static CAPTURE_ERROR: Mutex<Option<crate::sample::failure::CaptureError>> = Mutex::new(None);
    /// Diagnostics are deliberately outside deterministic samples/archive identity.
    #[derive(Clone, Debug, serde::Serialize)]
    pub struct CaptureTelemetry {
        pub seed: Option<u64>,
        pub preparation: Option<crate::scene::procedural_indoor::preparation::PreparationTimings>,
        pub prefetch: Option<crate::scene::procedural_indoor::preparation::IndoorPrefetch>,
        pub completed_readbacks: u64,
        pub copied_bytes: u64,
    }
    static CAPTURE_TELEMETRY: Mutex<Option<CaptureTelemetry>> = Mutex::new(None);
    pub(crate) fn report_capture_telemetry(value: CaptureTelemetry) {
        *CAPTURE_TELEMETRY.lock().unwrap() = Some(value);
    }
    /// Consume the most recent diagnostics while holding ownership of the capture
    /// transaction. The canonical controlled generator associates these with its
    /// sequence/seed before starting another request.
    pub fn take_capture_telemetry() -> Option<CaptureTelemetry> {
        CAPTURE_TELEMETRY.lock().unwrap().take()
    }

    pub fn report_capture_failure(message: String) {
        report_capture_error(crate::sample::failure::CaptureError::Failed(message));
    }

    pub fn take_capture_failure() -> Option<String> {
        take_capture_error().map(|error| error.to_string())
    }

    pub(crate) fn report_capture_error(error: crate::sample::failure::CaptureError) {
        *CAPTURE_ERROR.lock().expect("capture error lock poisoned") = Some(error);
    }

    pub fn take_capture_error() -> Option<crate::sample::failure::CaptureError> {
        CAPTURE_ERROR
            .lock()
            .expect("capture error lock poisoned")
            .take()
    }

    pub fn channels_initialized() -> bool {
        APP_FRAME_RECEIVER.get().is_some()
    }

    pub fn init_channels() {
        if channels_initialized() {
            return;
        }

        let (app_sender, app_receiver) = mpsc::channel();
        let receiver = Arc::new(Mutex::new(app_receiver));
        let _ = APP_FRAME_RECEIVER.set(receiver);
        let _ = APP_FRAME_SENDER.set(app_sender);

        let (sample_sender, sample_receiver) = mpsc::channel();
        let sample_receiver = Arc::new(Mutex::new(sample_receiver));
        let _ = SAMPLE_RECEIVER.set(sample_receiver);
        let _ = SAMPLE_SENDER.set(sample_sender);
    }

    pub fn app_frame_sender() -> &'static Sender<AppFrameRequest> {
        APP_FRAME_SENDER
            .get()
            .expect("app frame sender not initialized")
    }

    pub fn app_frame_receiver() -> Option<&'static Arc<Mutex<Receiver<AppFrameRequest>>>> {
        APP_FRAME_RECEIVER.get()
    }

    pub fn sample_sender() -> &'static Sender<Sample> {
        SAMPLE_SENDER.get().expect("sample sender not initialized")
    }

    pub fn sample_receiver() -> Option<&'static Arc<Mutex<Receiver<Sample>>>> {
        SAMPLE_RECEIVER.get()
    }
}

/// Derived from: https://github.com/bevyengine/bevy/pull/5550
/// Remove WebGPU's row alignment before exposing tightly packed image pixels.
fn packed_readback_rows(
    mapped: &[u8],
    row_bytes: usize,
    padded_row_bytes: usize,
    rows: usize,
) -> Vec<u8> {
    if row_bytes == padded_row_bytes {
        // Common native capture widths are already WebGPU aligned. Copy the
        // requested pixel extent once, without hundreds of tiny row appends.
        return mapped[..row_bytes * rows].to_vec();
    }
    let mut packed = Vec::with_capacity(row_bytes * rows);
    for row in 0..rows {
        let offset = row * padded_row_bytes;
        packed.extend_from_slice(&mapped[offset..offset + row_bytes]);
    }
    packed
}

#[cfg(test)]
mod readback_tests {
    #[test]
    fn gpu_padding_is_not_exposed_as_pixels() {
        let mapped = [1, 2, 3, 99, 4, 5, 6, 99];
        assert_eq!(
            super::packed_readback_rows(&mapped, 3, 4, 2),
            [1, 2, 3, 4, 5, 6]
        );
        assert_eq!(super::packed_readback_rows(&mapped, 4, 4, 2), mapped);
        assert_eq!(super::packed_readback_rows(&mapped, 4, 4, 1), mapped[..4]);
        assert!(super::packed_readback_rows(&mapped, 4, 4, 0).is_empty());
    }
}

pub mod image_copy {
    #[cfg(not(target_arch = "wasm32"))]
    mod gpu;
    #[cfg(not(target_arch = "wasm32"))]
    mod staging;
    use bevy::render::diagnostic::RecordDiagnostics;
    use bevy::{
        prelude::*,
        render::{
            render_asset::RenderAssets,
            render_resource::{
                Buffer, BufferDescriptor, BufferUsages, Extent3d, MapMode, TextureFormat,
            },
            renderer::{
                render_system, RenderContext, RenderDevice, RenderGraph, RenderGraphSystems,
            },
            texture::GpuImage,
            Extract, Render, RenderApp, RenderSystems,
        },
    };
    #[cfg(not(target_arch = "wasm32"))]
    pub use gpu::{GpuCaptureTarget, GpuCapturedImages};
    use std::sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    };
    use wgpu::{PollType, TexelCopyBufferInfo, TexelCopyBufferLayout};

    #[derive(Debug, Hash, PartialEq, Eq, Clone, SystemSet)]
    pub struct ImageCopyLabel;
    pub struct ImageCopyPlugin;

    /// A capture is published only after every attachment from the same request completes.
    #[derive(Debug)]
    pub struct CapturedImages {
        pub request_id: u64,
        pub planes: Vec<Vec<u8>>,
    }

    #[derive(Default)]
    struct CaptureState {
        requested: AtomicU64,
        busy: AtomicBool,
        submitted: AtomicU64,
        // Encoded copies alone do not prove map_async callbacks are registered.
        #[cfg(not(target_arch = "wasm32"))]
        mapping: AtomicU64,
        completed: Mutex<Option<CapturedImages>>,
        #[cfg(not(target_arch = "wasm32"))]
        gpu_target: Mutex<Option<GpuCaptureTarget>>,
        #[cfg(not(target_arch = "wasm32"))]
        gpu_completed: Mutex<Option<GpuCapturedImages>>,
        failure: Mutex<Option<String>>,
    }

    /// Bounded staging storage for one view. Native attachments share one mapping
    /// when the combined buffer fits the device limit. Nothing is copied during warmup
    /// or while the sampler is idle. Mapping never waits for the GPU on the render thread.
    #[derive(Clone, Component)]
    pub struct ImageCopier {
        // Immutable for this view's lifetime; extraction/recycling clones only
        // their ownership, while each recycled view receives a fresh epoch.
        sources: Arc<[Handle<Image>]>,
        // GPU consumers never need host-visible storage. Allocate it on the
        // first CPU copy, and share that allocation across recycled epochs.
        buffers: Arc<OnceLock<Arc<[Buffer]>>>,
        shared_bytes: Option<usize>,
        state: Arc<CaptureState>,
        #[cfg(not(target_arch = "wasm32"))]
        format: TextureFormat,
        row_bytes: usize,
        padded_row_bytes: usize,
        rows: usize,
    }

    impl ImageCopier {
        #[cfg(test)]
        pub(crate) fn test_idle() -> Self {
            Self {
                sources: Arc::default(),
                buffers: Arc::default(),
                shared_bytes: None,
                state: Arc::default(),
                #[cfg(not(target_arch = "wasm32"))]
                format: TextureFormat::Rgba32Float,
                row_bytes: 0,
                padded_row_bytes: 0,
                rows: 0,
            }
        }

        #[cfg(test)]
        pub(crate) fn test_submit(&self, id: u64) {
            self.state.submitted.store(id, Ordering::Release);
        }

        /// Compatibility constructor for a single color attachment. The CPU image is no
        /// longer uploaded back to the GPU; consumers take the completed packet directly.
        pub fn new(
            src: Handle<Image>,
            _dst: Handle<Image>,
            size: Extent3d,
            format: TextureFormat,
            device: &RenderDevice,
        ) -> Self {
            Self::for_targets(vec![src], size, format, device)
        }
        pub fn for_targets(
            sources: Vec<Handle<Image>>,
            size: Extent3d,
            format: TextureFormat,
            _device: &RenderDevice,
        ) -> Self {
            let block = format.block_dimensions();
            let row_bytes = size.width as usize / block.0 as usize
                * format
                    .block_copy_size(None)
                    .expect("copyable capture format") as usize;
            let padded_row_bytes = RenderDevice::align_copy_bytes_per_row(row_bytes);
            let rows = size.height as usize / block.1 as usize;
            #[cfg(not(target_arch = "wasm32"))]
            let shared_bytes = staging::combined_buffer_size(
                padded_row_bytes * rows,
                sources.len(),
                _device.limits().max_buffer_size,
            );
            #[cfg(target_arch = "wasm32")]
            let shared_bytes: Option<usize> = None;
            Self {
                sources: sources.into(),
                buffers: Arc::default(),
                shared_bytes,
                state: Arc::default(),
                #[cfg(not(target_arch = "wasm32"))]
                format,
                row_bytes,
                padded_row_bytes,
                rows,
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        pub(crate) fn source_ids(&self) -> Vec<AssetId<Image>> {
            self.sources.iter().map(Handle::id).collect()
        }
        #[cfg(not(target_arch = "wasm32"))]
        fn combined_staging(&self) -> bool {
            self.sources.len() > 1 && self.shared_bytes.is_some()
        }
        fn cpu_buffers(&self, device: &RenderDevice) -> &[Buffer] {
            self.buffers.get_or_init(|| {
                let count = if self.shared_bytes.is_some() {
                    1
                } else {
                    self.sources.len()
                };
                (0..count)
                    .map(|_| {
                        device.create_buffer(&BufferDescriptor {
                            label: Some("zeroverse_async_readback"),
                            size: self
                                .shared_bytes
                                .unwrap_or(self.padded_row_bytes * self.rows)
                                as u64,
                            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        })
                    })
                    .collect()
            })
        }
        /// Host-visible readback storage actually allocated by this view.
        /// GPU-only capture leaves this at zero; CPU captures reuse the storage.
        pub fn allocated_readback_bytes(&self) -> u64 {
            self.buffers.get().map_or(0, |buffers| {
                buffers.iter().map(|buffer| buffer.size()).sum()
            })
        }
        pub fn request(&self, id: u64) {
            assert_ne!(id, 0, "zero is reserved for idle readback");
            if id == self.requested_id() {
                return;
            }
            if self.state.busy.swap(true, Ordering::AcqRel) {
                *self.state.failure.lock().unwrap() =
                    Some("capture requested before consuming the preceding packet".into());
                return;
            }
            self.state.requested.store(id, Ordering::Release);
        }
        pub fn requested_id(&self) -> u64 {
            self.state.requested.load(Ordering::Acquire)
        }
        /// Last request whose copies have been encoded into the render graph.
        pub fn submitted_id(&self) -> u64 {
            self.state.submitted.load(Ordering::Acquire)
        }
        /// An exact epoch registered after queue submission and every attachment map.
        #[cfg(not(target_arch = "wasm32"))]
        pub(crate) fn mapping_id(&self) -> u64 {
            self.state.mapping.load(Ordering::Acquire)
        }
        pub fn ready(&self, id: u64) -> bool {
            #[cfg(not(target_arch = "wasm32"))]
            if self
                .state
                .gpu_completed
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|p| p.request_id == id)
            {
                return true;
            }
            self.state
                .completed
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|p| p.request_id == id)
        }
        pub fn take(&self, id: u64) -> Option<CapturedImages> {
            let mut packet = self.state.completed.lock().unwrap();
            if packet.as_ref().is_some_and(|p| p.request_id == id) {
                self.state.busy.store(false, Ordering::Release);
                packet.take()
            } else {
                None
            }
        }
        pub(crate) fn idle(&self) -> bool {
            !self.state.busy.load(Ordering::Acquire) && self.failure().is_none()
        }
        pub fn failure(&self) -> Option<String> {
            self.state.failure.lock().unwrap().clone()
        }
        pub fn attachment_count(&self) -> usize {
            self.sources.len()
        }
        pub fn staging_bytes(&self) -> usize {
            self.sources.len() * self.padded_row_bytes * self.rows
        }

        /// Reuse storage only after the prior packet has been consumed. A fresh
        /// epoch prevents a late render-world status from satisfying a new room.
        pub(crate) fn recycled(&self) -> Option<Self> {
            if self.state.busy.load(Ordering::Acquire) || self.failure().is_some() {
                return None;
            }
            Some(Self {
                state: Arc::default(),
                ..self.clone()
            })
        }
    }

    #[derive(Resource, Default)]
    struct ImageCopiers(Vec<ExtractedCopier>);

    #[cfg(test)]
    mod recycling_tests {
        use super::*;

        #[cfg(not(target_arch = "wasm32"))]
        #[test]
        fn a_failed_annotation_reaches_the_copier_before_any_frame_is_ready() {
            let ground_truth = crate::render::ground_truth::GroundTruthCamera::new(
                &mut Assets::default(),
                UVec2::ONE,
            );
            ground_truth.fail("annotation binding exceeds adapter limit".to_owned());
            let view = ExtractedCopier {
                copier: ImageCopier::test_idle(),
                ground_truth: Some(ground_truth),
                lens: None,
                ssaa: None,
            };
            assert!(!propagate_annotation_failure(&view));
            view.copier.request(11);
            assert!(propagate_annotation_failure(&view));
            assert_eq!(
                view.copier.failure().as_deref(),
                Some("annotation binding exceeds adapter limit")
            );
            assert!(!view.copier.ready(11));
        }

        #[test]
        fn only_consumed_successful_packets_can_reuse_staging() {
            let copier = ImageCopier {
                sources: Arc::default(),
                buffers: Arc::default(),
                shared_bytes: None,
                state: Arc::default(),
                #[cfg(not(target_arch = "wasm32"))]
                format: TextureFormat::Rgba32Float,
                row_bytes: 0,
                padded_row_bytes: 0,
                rows: 0,
            };
            copier.request(17);
            assert!(copier.recycled().is_none(), "in-flight packet");
            *copier.state.completed.lock().unwrap() = Some(CapturedImages {
                request_id: 17,
                planes: vec![],
            });
            assert!(copier.recycled().is_none(), "unconsumed packet");
            copier.take(17).unwrap();
            let fresh = copier.recycled().unwrap();
            assert_eq!(fresh.requested_id(), 0);
            assert_eq!(fresh.submitted_id(), 0);
            #[cfg(not(target_arch = "wasm32"))]
            assert_eq!(fresh.mapping_id(), 0);
            assert!(!fresh.ready(17));
            assert!(!Arc::ptr_eq(&fresh.state, &copier.state));
            assert!(Arc::ptr_eq(&fresh.sources, &copier.sources));
            assert!(Arc::ptr_eq(&fresh.buffers, &copier.buffers));
            *copier.state.failure.lock().unwrap() = Some("map failed".into());
            assert!(copier.recycled().is_none(), "failed storage");
        }
    }
    struct ExtractedCopier {
        lens: Option<crate::camera::lens::LensCamera>,
        copier: ImageCopier,
        ssaa: Option<crate::render::ssaa::SsaaCamera>,
        #[cfg(not(target_arch = "wasm32"))]
        ground_truth: Option<crate::render::ground_truth::GroundTruthCamera>,
    }

    pub(crate) mod readiness;
    pub use readiness::CapturePipelineReadiness;

    // The render graph appends copies to its own encoder. Only map after render_system
    // has submitted that encoder; submitting a separate encoder here can read stale GT.
    struct MapJob {
        copier: ImageCopier,
        request_id: u64,
    }
    #[derive(Resource, Default)]
    struct PendingMaps(Mutex<Vec<MapJob>>);
    fn map_submitted(
        pending: Res<PendingMaps>,
        device: Res<RenderDevice>,
        copiers: Res<ImageCopiers>,
        #[cfg(not(target_arch = "wasm32"))] queue: Res<bevy::render::renderer::RenderQueue>,
    ) {
        for job in pending.0.lock().unwrap().drain(..) {
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(target) = job.copier.state.gpu_target.lock().unwrap().clone() {
                // This system is after render_system: consumer work on this same
                // queue observes the complete copy without a GPU completion wait.
                // Retain the allocator lease even if the consumer drops its tensor.
                let lease = target.lease.clone();
                queue.on_submitted_work_done(move || drop(lease));
                *job.copier.state.gpu_completed.lock().unwrap() = Some(GpuCapturedImages {
                    request_id: job.request_id,
                    target,
                });
                continue;
            }
            let buffers = job
                .copier
                .buffers
                .get()
                .expect("encoded CPU copies allocated staging");
            #[cfg(not(target_arch = "wasm32"))]
            if job.copier.combined_staging() {
                let buffer = buffers[0].clone();
                let callback_buffer = buffer.clone();
                let state = job.copier.state.clone();
                let id = job.request_id;
                let (row, padded, rows, count) = (
                    job.copier.row_bytes,
                    job.copier.padded_row_bytes,
                    job.copier.rows,
                    job.copier.sources.len(),
                );
                buffer.slice(..).map_async(MapMode::Read, move |result| {
                    if let Err(error) = result {
                        *state.failure.lock().unwrap() =
                            Some(format!("capture {id} GPU map failed: {error}"));
                        return;
                    }
                    let view = match callback_buffer.slice(..).get_mapped_range() {
                        Ok(view) => view,
                        Err(error) => {
                            *state.failure.lock().unwrap() =
                                Some(format!("capture {id} mapped range failed: {error}"));
                            callback_buffer.unmap();
                            return;
                        }
                    };
                    let planes = staging::packed_planes(&view, row, padded, rows, count);
                    drop(view);
                    callback_buffer.unmap();
                    *state.completed.lock().unwrap() = Some(CapturedImages {
                        request_id: id,
                        planes,
                    });
                });
                // All planes share this mapping, registered after submission.
                job.copier.state.mapping.store(id, Ordering::Release);
                continue;
            }
            let count = buffers.len();
            let planes = Arc::new(Mutex::new((
                0usize,
                (0..count).map(|_| Vec::new()).collect::<Vec<_>>(),
            )));
            for (index, buffer) in buffers.iter().enumerate() {
                let buffer = buffer.clone();
                let callback_buffer = buffer.clone();
                let state = job.copier.state.clone();
                let planes = planes.clone();
                let (row, padded, rows) = (
                    job.copier.row_bytes,
                    job.copier.padded_row_bytes,
                    job.copier.rows,
                );
                let id = job.request_id;
                buffer.slice(..).map_async(MapMode::Read, move |result| {
                    if let Err(error) = result {
                        *state.failure.lock().unwrap() =
                            Some(format!("capture {id} GPU map failed: {error}"));
                        return;
                    }
                    let view = match callback_buffer.slice(..).get_mapped_range() {
                        Ok(view) => view,
                        Err(error) => {
                            *state.failure.lock().unwrap() =
                                Some(format!("capture {id} mapped range failed: {error}"));
                            callback_buffer.unmap();
                            return;
                        }
                    };
                    let data = super::packed_readback_rows(&view, row, padded, rows);
                    drop(view);
                    callback_buffer.unmap();
                    let mut completed = planes.lock().unwrap();
                    completed.1[index] = data;
                    completed.0 += 1;
                    if completed.0 == count {
                        *state.completed.lock().unwrap() = Some(CapturedImages {
                            request_id: id,
                            planes: std::mem::take(&mut completed.1),
                        });
                    }
                });
            }
            // map_submitted runs after render_system submitted the copy encoder.
            // Publish only after *all* attachment callbacks have been registered;
            // native runner polling then needs no extraction/render schedule.
            #[cfg(not(target_arch = "wasm32"))]
            job.copier
                .state
                .mapping
                .store(job.request_id, Ordering::Release);
        }
        if let Err(error) = device.poll(PollType::Poll) {
            for extracted in &copiers.0 {
                *extracted.copier.state.failure.lock().unwrap() =
                    Some(format!("capture device poll failed: {error}"));
            }
        }
    }

    impl Plugin for ImageCopyPlugin {
        fn build(&self, app: &mut App) {
            readiness::install(app);
            #[cfg(not(target_arch = "wasm32"))]
            app.add_systems(Last, stamp_ground_truth);
            let render_app = app.sub_app_mut(RenderApp);
            render_app
                .init_resource::<PendingMaps>()
                .init_resource::<ImageCopiers>();
            render_app.add_systems(Render, readiness::update.in_set(RenderSystems::Cleanup));
            // Capture intent can consume the first qualified render. Check
            // dependencies discovered by this render before accepting any copy.
            render_app.add_systems(
                RenderGraph,
                readiness::update
                    .run_if(copy_requested)
                    .after(bevy::core_pipeline::schedule::camera_driver)
                    .before(ImageCopyLabel)
                    .in_set(RenderGraphSystems::Render),
            );
            render_app.add_systems(
                Render,
                map_submitted
                    .after(render_system)
                    .in_set(RenderSystems::Render),
            );
            render_app.add_systems(ExtractSchedule, image_copy_extract);
            let copy = copy_images
                .run_if(copy_requested)
                .after(bevy::core_pipeline::schedule::camera_driver)
                .after(crate::render::ssaa::SsaaResolveLabel)
                .after(crate::camera::lens::LensResolveLabel)
                .in_set(ImageCopyLabel)
                .in_set(RenderGraphSystems::Render);
            #[cfg(not(target_arch = "wasm32"))]
            let copy = copy.after(crate::render::co_visibility::CoVisibilityLabel);
            render_app.add_systems(RenderGraph, copy);
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn stamp_ground_truth(
        state: Option<Res<crate::sample::SamplerState>>,
        mut cameras: Query<(
            &ImageCopier,
            &Projection,
            Option<&crate::camera::lens::LensCamera>,
            &mut crate::render::ground_truth::GroundTruthCamera,
        )>,
    ) {
        for (copier, projection, lens, mut gt) in &mut cameras {
            let requested = copier.requested_id();
            if requested != gt.frame_id {
                gt.empty_flow = gt.flow.is_some()
                    && gt.co_visibility.is_none()
                    && state.as_ref().is_some_and(|s| s.only_terminal_flow());
                if state.as_ref().is_some_and(|s| s.enabled && s.step == 0) {
                    gt.flow_sequence = requested;
                }
            }
            gt.frame_id = requested;
            if let Some(lens) = lens {
                gt.near = lens.near;
                gt.far = lens.far;
                gt.calibration = Some(lens.calibration.clone());
            } else if let Some((p, _)) = crate::camera::pinhole::parameters(projection) {
                gt.near = p.near;
                gt.far = p.far;
            }
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::type_complexity)] // Extracted per-camera capture attachments.
    fn image_copy_extract(
        sampler: Extract<Option<Res<crate::sample::SamplerState>>>,
        mut copiers: ResMut<ImageCopiers>,
        cameras: Extract<
            Query<(
                &ImageCopier,
                Option<&crate::camera::CaptureCameraIndex>,
                Option<&crate::render::ground_truth::GroundTruthCamera>,
                Option<&crate::render::ssaa::SsaaCamera>,
                Option<&crate::camera::lens::LensCamera>,
            )>,
        >,
    ) {
        copiers.0.clear();
        copiers.0.extend(
            cameras
                .iter()
                .filter(|(_, id, ..)| sampler.as_ref().is_none_or(|s| s.emits(id.map(|i| i.0))))
                .map(|(copier, _, gt, ssaa, lens)| ExtractedCopier {
                    lens: lens.cloned(),
                    copier: copier.clone(),
                    ground_truth: gt.cloned(),
                    ssaa: ssaa.cloned(),
                }),
        );
    }
    #[cfg(target_arch = "wasm32")]
    #[allow(clippy::type_complexity)]
    fn image_copy_extract(
        mut copiers: ResMut<ImageCopiers>,
        cameras: Extract<
            Query<(
                &ImageCopier,
                Option<&crate::render::ssaa::SsaaCamera>,
                Option<&crate::camera::lens::LensCamera>,
            )>,
        >,
    ) {
        copiers.0.clear();
        copiers
            .0
            .extend(cameras.iter().map(|(copier, ssaa, lens)| ExtractedCopier {
                lens: lens.cloned(),
                copier: copier.clone(),
                ssaa: ssaa.cloned(),
            }));
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn propagate_annotation_failure(view: &ExtractedCopier) -> bool {
        let copier = &view.copier;
        let request = copier.requested_id();
        if request == 0 || request == copier.submitted_id() {
            return false;
        }
        if let Some(error) = view.ground_truth.as_ref().and_then(|gt| gt.failure()) {
            *copier.state.failure.lock().unwrap() = Some(error);
            return true;
        }
        false
    }

    // Cleanup publishes readiness even while the generator is idle. Only a
    // pending copy also needs the post-draw asset/pipeline check.
    fn copy_requested(copiers: Res<ImageCopiers>) -> bool {
        copiers.0.iter().any(|view| {
            let id = view.copier.requested_id();
            id != 0 && id != view.copier.submitted_id()
        })
    }

    fn copy_images(world: &World, mut context: RenderContext) {
        let copiers = world.resource::<ImageCopiers>();
        let images = world.resource::<RenderAssets<GpuImage>>();
        let pending = world.resource::<PendingMaps>();
        let diagnostics = context.diagnostic_recorder();
        let diagnostics = diagnostics.as_deref();
        let mut copy_span = None;
        // A failed ground-truth pass cannot mark its epoch ready. Surface the
        // error before any lens, SSAA or all-views readiness gate can mask it.
        #[cfg(not(target_arch = "wasm32"))]
        if copiers.0.iter().any(propagate_annotation_failure) {
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if crate::sample::render_settling::defer_capture_copy(world) {
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((id, count, qualified)) = crate::sample::render_settling::guarded_request(world)
        {
            // Never retire a subset of the pinned views. A missing GT/SSAA
            // attachment must keep every camera active for the retry frame.
            if !qualified
                || copiers.0.len() != count
                || copiers.0.iter().any(|extracted| {
                    extracted.copier.requested_id() != id
                        || extracted.lens.as_ref().is_some_and(|lens| !lens.ready(id))
                        || extracted.ssaa.as_ref().is_some_and(|ssaa| !ssaa.ready(id))
                        || extracted
                            .ground_truth
                            .as_ref()
                            .is_some_and(|gt| gt.rendered_frame() != Some(id))
                        || extracted
                            .copier
                            .sources
                            .iter()
                            .any(|source| images.get(source).is_none())
                })
            {
                return;
            }
        }
        for extracted in &copiers.0 {
            let copier = &extracted.copier;
            let id = copier.requested_id();
            if id == 0 || id == copier.state.submitted.load(Ordering::Acquire) {
                continue;
            }
            if extracted.lens.as_ref().is_some_and(|lens| !lens.ready(id)) {
                continue;
            }
            if extracted.ssaa.as_ref().is_some_and(|ssaa| !ssaa.ready(id)) {
                continue;
            }
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(gt) = &extracted.ground_truth {
                if gt.rendered_frame() != Some(id) {
                    continue;
                }
            }
            if copier
                .sources
                .iter()
                .any(|handle| images.get(handle).is_none())
            {
                continue;
            }
            if copy_span.is_none() {
                copy_span =
                    Some(diagnostics.time_span(context.command_encoder(), "dataset_readback_copy"));
            }
            #[cfg(not(target_arch = "wasm32"))]
            let gpu_target = copier.state.gpu_target.lock().unwrap().clone();
            #[cfg(not(target_arch = "wasm32"))]
            let buffers = gpu_target
                .is_none()
                .then(|| copier.cpu_buffers(world.resource::<RenderDevice>()));
            #[cfg(target_arch = "wasm32")]
            let buffers = copier.cpu_buffers(world.resource::<RenderDevice>());
            for (index, source) in copier.sources.iter().enumerate() {
                #[cfg(not(target_arch = "wasm32"))]
                let target_index = if let Some(target) = &gpu_target {
                    if target.source_indices.is_empty() {
                        index
                    } else {
                        let Some(selected) = target.source_indices.iter().position(|i| *i == index)
                        else {
                            continue;
                        };
                        selected
                    }
                } else {
                    index
                };
                #[cfg(not(target_arch = "wasm32"))]
                let (buffer, offset): (&wgpu::Buffer, u64) = if let Some(target) = &gpu_target {
                    (
                        &target.buffer,
                        target.offset
                            + (target_index * copier.padded_row_bytes * copier.rows) as u64,
                    )
                } else {
                    let buffers = buffers.expect("CPU capture storage");
                    if copier.combined_staging() {
                        (
                            &buffers[0],
                            (index * copier.padded_row_bytes * copier.rows) as u64,
                        )
                    } else {
                        (&buffers[index], 0)
                    }
                };
                #[cfg(target_arch = "wasm32")]
                let (buffer, offset) = (&*buffers[index], 0);
                let image = images.get(source).unwrap();
                context.command_encoder().copy_texture_to_buffer(
                    image.texture.as_image_copy(),
                    TexelCopyBufferInfo {
                        buffer,
                        layout: TexelCopyBufferLayout {
                            offset,
                            bytes_per_row: Some(copier.padded_row_bytes as u32),
                            rows_per_image: None,
                        },
                    },
                    image.texture_descriptor.size,
                );
            }
            copier.state.submitted.store(id, Ordering::Release);
            pending.0.lock().unwrap().push(MapJob {
                copier: copier.clone(),
                request_id: id,
            });
        }
        if let Some(span) = copy_span {
            span.end(context.command_encoder());
        }
    }
}

pub mod prepass_copy {
    use std::sync::Arc;

    use bevy::core_pipeline::prepass::ViewPrepassTextures;
    use bevy::core_pipeline::{schedule::Core3d, Core3dSystems};
    use bevy::prelude::*;
    use bevy::render::render_resource::TextureFormat;
    use bevy::render::renderer::{RenderContext, RenderDevice, ViewQuery};
    use bevy::render::sync_world::RenderEntity;
    use bevy::render::{Extract, Render, RenderApp, RenderSystems};

    use bevy::render::render_resource::{
        Buffer, BufferDescriptor, BufferUsages, Extent3d, MapMode,
    };
    use pollster::FutureExt;
    use wgpu::{PollType, TexelCopyBufferInfo, TexelCopyBufferLayout};

    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::render::RenderMode;

    pub fn receive_images(
        prepass_copiers: Query<&PrepassCopier>,
        images: Option<ResMut<Assets<Image>>>,
        render_device: Res<RenderDevice>,
    ) {
        let Some(mut images) = images else {
            return;
        };
        for prepass_copier in prepass_copiers.iter() {
            if !prepass_copier.enabled() {
                continue;
            }
            if !prepass_copier.try_begin_read() {
                continue;
            }

            // Derived from: https://sotrh.github.io/learn-wgpu/showcase/windowless/#a-triangle-without-a-window
            // We need to scope the mapping variables so that we can
            // unmap the buffer
            async {
                let buffer_slice = prepass_copier.buffer.slice(..);

                // NOTE: We have to create the mapping THEN device.poll() before await
                // the future. Otherwise the application will freeze.
                let (tx, rx) = futures_intrusive::channel::shared::oneshot_channel();
                buffer_slice.map_async(MapMode::Read, move |result| {
                    tx.send(result).unwrap();
                });
                let _ = render_device.poll(PollType::wait_indefinitely());
                rx.receive().await.unwrap().unwrap();
                if let Some(mut image) = images.get_mut(&prepass_copier.dst_image) {
                    let format = image.texture_descriptor.format;
                    let blocks = format.block_dimensions();
                    let row_bytes = image.width() as usize / blocks.0 as usize
                        * format.block_copy_size(None).unwrap() as usize;
                    image.data = Some(super::packed_readback_rows(
                        &buffer_slice
                            .get_mapped_range()
                            .expect("successfully mapped prepass readback"),
                        row_bytes,
                        RenderDevice::align_copy_bytes_per_row(row_bytes),
                        image.height() as usize / blocks.1 as usize,
                    ));
                }

                prepass_copier.buffer.unmap();
            }
            .block_on();

            prepass_copier.finish_read();
        }
    }

    #[derive(Debug, Hash, PartialEq, Eq, Clone, SystemSet)]
    pub struct PrepassCopyLabel;

    pub struct PrepassCopyPlugin;
    impl Plugin for PrepassCopyPlugin {
        fn build(&self, app: &mut App) {
            let render_app = app.sub_app_mut(RenderApp);
            render_app.add_systems(Render, receive_images.in_set(RenderSystems::Cleanup));

            render_app.add_systems(ExtractSchedule, prepass_copy_extract);

            render_app.add_systems(
                Core3d,
                copy_prepass
                    .after(Core3dSystems::MainPass)
                    .before(Core3dSystems::PostProcess)
                    .in_set(PrepassCopyLabel),
            );
        }
    }

    #[derive(Component, Clone, Default, Deref, DerefMut)]
    pub struct PrepassCopiers(pub Vec<PrepassCopier>);

    #[derive(Clone, Component)]
    pub struct PrepassCopier {
        buffer: Buffer,
        enabled: Arc<AtomicBool>,
        mapped: Arc<AtomicBool>,
        pub src_mode: RenderMode,
        pub dst_image: Handle<Image>,
    }

    impl PrepassCopier {
        pub fn new(
            src_mode: RenderMode,
            dst_image: Handle<Image>,
            size: Extent3d,
            texture_format: TextureFormat,
            render_device: &RenderDevice,
        ) -> PrepassCopier {
            let block_dimensions = texture_format.block_dimensions();
            let block_size = texture_format.block_copy_size(None).unwrap();

            let padded_bytes_per_row = RenderDevice::align_copy_bytes_per_row(
                (size.width as usize / block_dimensions.0 as usize) * block_size as usize,
            );
            let buffer_size = padded_bytes_per_row as u64 * size.height as u64;

            let cpu_buffer = render_device.create_buffer(&BufferDescriptor {
                label: "prepass_copier_cpu_buffer".into(),
                size: buffer_size,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            PrepassCopier {
                buffer: cpu_buffer,
                src_mode,
                dst_image,
                enabled: Arc::new(AtomicBool::new(true)),
                mapped: Arc::new(AtomicBool::new(false)),
            }
        }

        pub fn enabled(&self) -> bool {
            self.enabled.load(Ordering::Relaxed)
        }

        pub fn try_begin_read(&self) -> bool {
            self.mapped
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        }

        pub fn finish_read(&self) {
            self.mapped.store(false, Ordering::Release);
        }

        pub fn is_mapped(&self) -> bool {
            self.mapped.load(Ordering::Acquire)
        }
    }

    pub fn prepass_copy_extract(
        mut commands: Commands,
        prepass_copier_bundles: Extract<Query<(RenderEntity, &PrepassCopiers)>>,
    ) {
        for (entity, prepass_copiers) in prepass_copier_bundles.iter() {
            commands.entity(entity).insert(prepass_copiers.clone());
        }
    }

    fn copy_prepass(
        view: ViewQuery<(&PrepassCopiers, &ViewPrepassTextures)>,
        mut context: RenderContext,
    ) {
        let (prepass_copiers, prepass_texture) = view.into_inner();
        for prepass_copier in prepass_copiers.iter() {
            if !prepass_copier.enabled() {
                continue;
            }
            if prepass_copier.is_mapped() {
                continue;
            }

            let src_texture = match &prepass_copier.src_mode {
                RenderMode::Depth => &prepass_texture.depth.as_ref().unwrap().texture,
                RenderMode::Normal => &prepass_texture.normal.as_ref().unwrap().texture,
                RenderMode::MotionVectors => {
                    &prepass_texture.motion_vectors.as_ref().unwrap().texture
                }
                _ => panic!("unsupported prepass src_mode"),
            };

            let format = src_texture.texture.format();
            let size = src_texture.texture.size();

            let block_dimensions = format.block_dimensions();
            let block_size = format.block_copy_size(None).unwrap();

            let padded_bytes_per_row = RenderDevice::align_copy_bytes_per_row(
                (size.width as usize / block_dimensions.0 as usize) * block_size as usize,
            );

            // TODO: image as a compute node target, single sample
            context.command_encoder().copy_texture_to_buffer(
                src_texture.texture.as_image_copy(),
                TexelCopyBufferInfo {
                    buffer: &prepass_copier.buffer,
                    layout: TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(
                            std::num::NonZeroU32::new(padded_bytes_per_row as u32)
                                .unwrap()
                                .into(),
                        ),
                        rows_per_image: None,
                    },
                },
                size,
            );
        }
    }
}
