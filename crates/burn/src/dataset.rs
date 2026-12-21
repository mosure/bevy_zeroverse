use bevy_zeroverse_capture::temporal::ClipKey;
use std::{
    env,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::Result;
use bevy_zeroverse::io::channels;
use bevy_zeroverse_capture::request::CaptureRequest;
use burn::data::dataset::{Dataset, DatasetError};

mod chunks;
pub use chunks::ChunkDataset;

pub type ZeroverseSample = bevy_zeroverse::sample::Sample;

pub struct LiveDatasetConfig {
    pub asset_root: Option<PathBuf>,
    pub num_samples: usize,
    /// Per-capture budget, including time queued behind other clients.
    /// Renderer startup has a separate budget of the same duration.
    pub timeout: Duration,
    pub zeroverse_config: bevy_zeroverse::app::BevyZeroverseConfig,
    pub app_on_main_thread: bool,
    pub app_ready: Option<Arc<AtomicBool>>,
}

impl Default for LiveDatasetConfig {
    fn default() -> Self {
        Self {
            asset_root: None,
            num_samples: 0,
            timeout: Duration::from_secs(120),
            zeroverse_config: bevy_zeroverse::app::BevyZeroverseConfig {
                headless: true,
                image_copiers: true,
                num_cameras: 1,
                editor: false,
                press_esc_close: false,
                keybinds: false,
                ..Default::default()
            },
            app_on_main_thread: false,
            app_ready: None,
        }
    }
}

/// Compatible clients share a single renderer while they are in use.
/// The last background client joins its renderer on close or drop.
pub struct LiveDataset {
    config: LiveDatasetConfig,
    initialized: AtomicBool,
    owns_background: AtomicBool,
    completed: Mutex<usize>,
}

pub(crate) fn normalize_asset_root(root: &Path) -> PathBuf {
    let file_name_is_assets = root.file_name().map(|n| n == "assets").unwrap_or(false);
    if file_name_is_assets {
        root.parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| root.to_path_buf())
    } else {
        root.to_path_buf()
    }
}

static APP_CONTRACT: OnceLock<serde_json::Value> = OnceLock::new();
static APP_STOPPED: AtomicBool = AtomicBool::new(false);
// The process owns one renderer and one response channel. A request and its
// receive are one transaction, including across compatible LiveDataset handles.
struct Background {
    users: usize,
    renderer: Option<bevy_zeroverse::headless::BackgroundRenderer>,
}
static CAPTURE_TRANSACTION: parking_lot::Mutex<Background> = parking_lot::Mutex::new(Background {
    users: 0,
    renderer: None,
});

pub(crate) fn ensure_live_renderer_available() -> Result<()> {
    anyhow::ensure!(
        !APP_STOPPED.load(Ordering::Acquire),
        "the process-owned live renderer has been shut down; use a fresh process for another controlled run"
    );
    Ok(())
}

fn app_contract(config: &LiveDatasetConfig) -> Result<serde_json::Value> {
    let mut engine = config.zeroverse_config.clone();
    // Only indoor scenes consume this seed. Output index offsets for legacy
    // scenes must not look like a renderer configuration change.
    if engine.scene_type != bevy_zeroverse::scene::ZeroverseSceneType::ProceduralIndoor {
        engine.indoor_seed = None;
    }
    let root = config
        .asset_root
        .clone()
        .unwrap_or(std::env::current_dir()?);
    Ok(serde_json::json!({"engine": engine,
        "asset_root": normalize_asset_root(&root).canonicalize()?}))
}

impl LiveDataset {
    /// Check configuration before starting workers. The first capture
    /// starts or attaches to the renderer unless [`Self::initialize`] did so.
    pub fn try_new(config: LiveDatasetConfig) -> Result<Self> {
        config
            .zeroverse_config
            .validate_readback_config()
            .map_err(anyhow::Error::msg)?;
        Ok(Self::new(config))
    }

    /// Construct a stream that reports configuration errors on first use.
    pub fn new(config: LiveDatasetConfig) -> Self {
        Self {
            config,
            initialized: AtomicBool::new(false),
            owns_background: AtomicBool::new(false),
            completed: Mutex::new(0),
        }
    }

    /// Start or attach to the renderer without requesting a sample. Repeated
    /// calls on a live handle keep one lease and do not advance the stream.
    /// A caller-owned renderer signals readiness through `app_ready`, if set.
    pub fn initialize(&self) -> Result<()> {
        self.transaction().map(drop)
    }

    fn transaction(&self) -> Result<(parking_lot::MutexGuard<'static, Background>, Duration)> {
        let mut remaining = self.config.timeout;
        let mut transaction = if let Some(guard) = CAPTURE_TRANSACTION.try_lock() {
            guard
        } else {
            let start = Instant::now();
            let expired = channels::RequestError::Timeout { previous: true };
            let Some(guard) = CAPTURE_TRANSACTION.try_lock_for(remaining) else {
                return Err(expired.into());
            };
            remaining = remaining.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                return Err(expired.into());
            }
            guard
        };
        self.ensure_initialized(&mut transaction)?;
        Ok((transaction, remaining))
    }

    /// Release this client's lease. The last client also reports renderer
    /// shutdown errors. A caller-supplied main-thread renderer remains external.
    pub fn close(self) -> Result<()> {
        self.finish(false)
    }

    pub(crate) fn finish(mut self, terminal: bool) -> Result<()> {
        if terminal {
            APP_STOPPED.store(true, Ordering::Release);
        }
        self.release()
    }

    fn release(&mut self) -> Result<()> {
        if !std::mem::take(self.owns_background.get_mut()) {
            return Ok(());
        }
        // A panic during capture must still release the worker. Hold the
        // transaction through join so startup cannot overtake teardown.
        let mut active = CAPTURE_TRANSACTION.lock();
        active.users -= 1;
        if active.users == 0
            && let Some(renderer) = active.renderer.take()
        {
            renderer
                .close()
                .map_err(|_| anyhow::anyhow!("renderer panicked during shutdown"))?;
        }
        Ok(())
    }

    fn ensure_initialized(&self, active: &mut Background) -> Result<()> {
        ensure_live_renderer_available()?;
        if self.initialized.load(Ordering::Acquire) {
            return Ok(());
        }
        self.config
            .zeroverse_config
            .validate_readback_config()
            .map_err(anyhow::Error::msg)?;
        let live = env::var("BEVY_ZEROVERSE_FAKE_APP").is_err();
        if live {
            let requested = app_contract(&self.config)?;
            let active = APP_CONTRACT.get_or_init(|| requested.clone());
            anyhow::ensure!(
                active == &requested,
                "LiveDataset supports one renderer configuration per process; use a fresh process for different dimensions, timesteps, modes, assets or scene settings"
            );
        }
        // CAPTURE_TRANSACTION serializes both startup and capture across
        // all clients. Publish success only once the renderer is ready.
        bevy_zeroverse::headless::setup_globals(
            self.config
                .asset_root
                .as_ref()
                .map(|p| normalize_asset_root(p).display().to_string()),
        );

        if live {
            if self.config.app_on_main_thread {
                anyhow::ensure!(
                    active.renderer.is_none(),
                    "a background renderer is already active"
                );
                self.wait_for_main_thread()?;
            } else {
                if active.renderer.is_none() {
                    active.renderer = Some(bevy_zeroverse::headless::BackgroundRenderer::start(
                        Some(self.config.zeroverse_config.clone()),
                        self.config.timeout,
                    )?);
                }
                active.users += 1;
                self.owns_background.store(true, Ordering::Release);
            }
        }
        self.initialized.store(true, Ordering::Release);
        Ok(())
    }

    fn wait_for_main_thread(&self) -> Result<()> {
        let Some(ready) = &self.config.app_ready else {
            return Ok(());
        };
        let started = Instant::now();
        while !ready.load(Ordering::Acquire) {
            anyhow::ensure!(
                !bevy_zeroverse::headless::renderer_stopped(),
                "main-thread renderer exited during initialization"
            );
            let remaining = self.config.timeout.saturating_sub(started.elapsed());
            anyhow::ensure!(
                !remaining.is_zero(),
                "main-thread renderer initialization timed out"
            );
            thread::sleep(remaining.min(Duration::from_millis(10)));
        }
        Ok(())
    }

    fn request_next(
        &self,
        timeout: Duration,
        request: Option<&CaptureRequest>,
        clip_key: Option<ClipKey>,
        lookahead: (usize, &[CaptureRequest]),
        idle_work: bevy_zeroverse::io::channels::IdleWork,
        recover_scene_rejections: bool,
    ) -> Result<(ZeroverseSample, Option<channels::CaptureTelemetry>)> {
        // Ensure the app channels are present even if initialization was skipped (e.g. in tests).
        if !bevy_zeroverse::io::channels::channels_initialized() {
            bevy_zeroverse::headless::setup_globals(
                self.config
                    .asset_root
                    .as_ref()
                    .map(|p| normalize_asset_root(p).display().to_string()),
            );
        }

        channels::request_sample(
            channels::AppFrameRequest {
                indoor_seed: request.map(|r| r.seed),
                clip_key,
                camera_extents: request.and_then(|r| r.camera_extents.clone()),
                rgb_artifact_eligible_cameras_by_timestep: request
                    .and_then(|r| r.rgb_artifact_eligible_cameras_by_timestep.clone()),
                prefetch_indoor: lookahead.0,
                planned_camera_extents: if lookahead.1.iter().any(|r| r.camera_extents.is_some()) {
                    lookahead
                        .1
                        .iter()
                        .map(|r| r.camera_extents.clone())
                        .collect()
                } else {
                    Vec::new()
                },
                idle_work,
                recover_scene_rejections,
            },
            timeout,
        )
        .map_err(|error| match error {
            channels::RequestError::Capture(error) => anyhow::Error::new(error),
            timeout => anyhow::Error::new(timeout),
        })
    }

    pub fn mark_initialized_for_tests(&self) {
        self.initialized.store(true, Ordering::Release);
    }

    pub fn inject_sample_for_tests(&self, sample: ZeroverseSample) {
        bevy_zeroverse::io::channels::sample_sender()
            .send(sample)
            .expect("failed to inject sample");
    }
}

impl Drop for LiveDataset {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

impl Dataset<ZeroverseSample> for LiveDataset {
    fn len(&self) -> usize {
        self.config.num_samples
    }

    fn get(&self, index: usize) -> Result<ZeroverseSample, DatasetError> {
        assert!(
            self.config.num_samples == 0 || index < self.len(),
            "live dataset index out of bounds"
        );
        self.next_sample()
            .map_err(|err| DatasetError::new(std::io::Error::other(err)))
    }
}

impl LiveDataset {
    /// Capture the next scene using the persistent renderer. Scheduling and
    /// bounded lookahead are automatic; no thread, upload or queue tuning is
    /// needed. Quality and requested annotations are never reduced for speed.
    ///
    /// Like the Burn `Dataset::get` adapter, this is a live stream, not random
    /// access. `num_samples` bounds each epoch's lookahead; one-sample datasets
    /// do no speculative work. Zero denotes an unbounded stream.
    pub fn next_sample(&self) -> Result<ZeroverseSample> {
        self.next_sample_with_telemetry().map(|(sample, _)| sample)
    }

    /// Capture with per-room CPU preparation and cumulative pipeline diagnostics.
    /// Diagnostics are consumed under the same transaction lock as the pixels.
    pub fn next_sample_with_telemetry(
        &self,
    ) -> Result<(
        ZeroverseSample,
        Option<bevy_zeroverse::io::channels::CaptureTelemetry>,
    )> {
        self.capture(
            None,
            None,
            None,
            bevy_zeroverse::io::channels::IdleWork::Preflight,
            false,
        )
    }

    /// Capture an exact room and apply its timestep-major RGB eligibility on this transaction.
    pub fn capture_request(&self, request: &CaptureRequest) -> Result<ZeroverseSample> {
        self.capture(
            Some(request),
            None,
            Some((0, &[])),
            bevy_zeroverse::io::channels::IdleWork::CpuOnly,
            false,
        )
        .map(|(sample, _)| sample)
    }

    // Compatibility for the generator's existing diagnostic prefetch overrides.
    // Ordinary downstream callers use next_sample or Dataset::get.
    pub(crate) fn capture_next(
        &self,
        request: Option<&CaptureRequest>,
        clip_key: Option<ClipKey>,
        lookahead: (usize, &[CaptureRequest]),
        idle_work: bevy_zeroverse::io::channels::IdleWork,
        recover_scene_rejections: bool,
    ) -> Result<(
        ZeroverseSample,
        Option<bevy_zeroverse::io::channels::CaptureTelemetry>,
    )> {
        self.capture(
            request,
            clip_key,
            Some(lookahead),
            idle_work,
            recover_scene_rejections,
        )
    }

    fn capture(
        &self,
        request: Option<&CaptureRequest>,
        clip_key: Option<ClipKey>,
        lookahead_override: Option<(usize, &[CaptureRequest])>,
        idle_work: bevy_zeroverse::io::channels::IdleWork,
        recover_scene_rejections: bool,
    ) -> Result<(
        ZeroverseSample,
        Option<bevy_zeroverse::io::channels::CaptureTelemetry>,
    )> {
        if let Some(request) = request {
            let scene = &self.config.zeroverse_config;
            anyhow::ensure!(
                scene.scene_type == bevy_zeroverse::scene::ZeroverseSceneType::ProceduralIndoor,
                "indexed capture requires procedural indoor"
            );
            anyhow::ensure!(
                request
                    .output_plan(scene.num_cameras, scene.playback_steps as usize)
                    .map_err(anyhow::Error::msg)?
                    .is_none(),
                "output camera selection requires GPU RGB capture"
            );
        }
        self.config
            .zeroverse_config
            .temporal_clip_duration()
            .map_err(anyhow::Error::msg)?;
        let (_transaction, timeout) = self.transaction()?;
        let mut completed = self
            .completed
            .lock()
            .map_err(|_| anyhow::anyhow!("capture sequence lock poisoned"))?;
        let lookahead = lookahead_override.unwrap_or_else(|| {
            let depth = if self.config.zeroverse_config.scene_type
                == bevy_zeroverse::scene::ZeroverseSceneType::ProceduralIndoor
            {
                automatic_lookahead(self.config.num_samples, *completed)
            } else {
                0
            };
            (depth, &[][..])
        });
        let clip_key = clip_key.or_else(|| {
            self.config.zeroverse_config.temporal_clip.map(|_| ClipKey {
                dataset_seed: self.config.zeroverse_config.indoor_seed.unwrap_or_default(),
                sequence: request.map_or(*completed, |r| r.sequence) as u64,
            })
        });
        let result = self.request_next(
            timeout,
            request,
            clip_key,
            lookahead,
            idle_work,
            recover_scene_rejections,
        );
        if result
            .as_ref()
            .err()
            .and_then(|e| e.downcast_ref::<bevy_zeroverse::sample::failure::CaptureError>())
            .is_some_and(|e| {
                matches!(
                    e,
                    bevy_zeroverse::sample::failure::CaptureError::Rejected { retired: true, .. }
                )
            })
        {
            *completed = completed.wrapping_add(1);
        }
        let reply = result?;
        *completed = completed.wrapping_add(1);
        Ok(reply)
    }
}

fn automatic_lookahead(epoch_samples: usize, completed: usize) -> usize {
    const DEPTH: usize = 3;
    if epoch_samples == 0 {
        DEPTH
    } else {
        DEPTH.min(epoch_samples - completed % epoch_samples - 1)
    }
}

#[cfg(test)]
mod live_tests {
    use super::*;

    #[test]
    fn live_config_errors_precede_renderer_startup() {
        assert!(LiveDataset::try_new(LiveDatasetConfig::default()).is_ok());
        let invalid = || {
            let mut config = LiveDatasetConfig::default();
            config.zeroverse_config.num_cameras = 0;
            config
        };
        assert!(LiveDataset::try_new(invalid()).is_err());
        assert!(LiveDataset::new(invalid()).next_sample().is_err());
    }

    #[test]
    fn public_live_stream_automatically_prefetches_and_owns_each_response() {
        channels::init_channels();
        let dataset = LiveDataset::new(LiveDatasetConfig {
            num_samples: 5,
            zeroverse_config: bevy_zeroverse::app::BevyZeroverseConfig {
                scene_type: bevy_zeroverse::scene::ZeroverseSceneType::ProceduralIndoor,
                indoor_seed: Some(900),
                indoor_camera: Some(r#"{"duration_seconds":4}"#.into()),
                temporal_clip: Some(
                    bevy_zeroverse::app::parse_temporal_clip(
                        r#"{"interval_ms":{"uniform":[33,125]}}"#,
                    )
                    .unwrap(),
                ),
                ..Default::default()
            },
            ..Default::default()
        });
        dataset.mark_initialized_for_tests();
        let server = thread::spawn(|| {
            let rx = channels::app_frame_receiver().unwrap().lock().unwrap();
            for (index, depth) in [3, 3, 2, 1, 0, 3].into_iter().enumerate() {
                let request = rx.recv_timeout(Duration::from_secs(5)).unwrap();
                assert_eq!(request.prefetch_indoor, depth);
                assert_eq!(
                    request.clip_key,
                    Some(ClipKey {
                        dataset_seed: 900,
                        sequence: index as u64
                    })
                );
                channels::sample_sender()
                    .send(ZeroverseSample {
                        view_dim: index as u32,
                        ..Default::default()
                    })
                    .unwrap();
            }
        });
        for index in 0..6 {
            let sample = if index % 2 == 0 {
                dataset.next_sample().unwrap()
            } else {
                Dataset::get(&dataset, index % dataset.len()).unwrap()
            };
            assert_eq!(sample.view_dim, index as u32);
        }
        server.join().unwrap();

        let mut clients = Vec::new();
        let barrier = Arc::new(std::sync::Barrier::new(3));
        for _ in 0..2 {
            let client = LiveDataset::new(LiveDatasetConfig {
                num_samples: 1,
                ..Default::default()
            });
            client.mark_initialized_for_tests();
            let barrier = barrier.clone();
            clients.push(thread::spawn(move || {
                barrier.wait();
                client.next_sample().unwrap()
            }));
        }
        barrier.wait();
        let rx = channels::app_frame_receiver().unwrap().lock().unwrap();
        for index in 0..2 {
            let request = rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(request.prefetch_indoor, 0);
            // A second caller must not submit while another owns the reply.
            assert!(matches!(
                rx.recv_timeout(Duration::from_millis(20)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            ));
            channels::sample_sender()
                .send(ZeroverseSample {
                    view_dim: index,
                    ..Default::default()
                })
                .unwrap();
        }
        drop(rx);
        let mut ids: Vec<_> = clients
            .into_iter()
            .map(|client| client.join().unwrap().view_dim)
            .collect();
        ids.sort_unstable();
        assert_eq!(ids, [0, 1]);
        assert_eq!(automatic_lookahead(1, 0), 0);
        assert_eq!(automatic_lookahead(0, 100), 3);
    }
}
