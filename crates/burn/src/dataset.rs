use bevy_zeroverse_capture::temporal::ClipKey;
use std::{
    env,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};

use anyhow::{Context as ContextExt, Result};
use burn::data::dataset::{Dataset, DatasetError};

use crate::chunk::{discover_chunks, load_chunk};
use bevy_zeroverse_capture::request::CaptureRequest;

pub type ZeroverseSample = bevy_zeroverse::sample::Sample;

pub struct LiveDatasetConfig {
    pub asset_root: Option<PathBuf>,
    pub num_samples: usize,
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

pub struct LiveDataset {
    config: LiveDatasetConfig,
    initialized: AtomicBool,
    completed: Mutex<usize>,
}

fn normalize_asset_root(root: &Path) -> PathBuf {
    let file_name_is_assets = root.file_name().map(|n| n == "assets").unwrap_or(false);
    if file_name_is_assets {
        root.parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| root.to_path_buf())
    } else {
        root.to_path_buf()
    }
}

static APP_STARTED: OnceLock<AtomicBool> = OnceLock::new();
static APP_CONTRACT: OnceLock<serde_json::Value> = OnceLock::new();
static APP_STOPPED: AtomicBool = AtomicBool::new(false);
// The process owns one renderer and one response channel. A request and its
// receive are one transaction, including across compatible LiveDataset handles.
static CAPTURE_TRANSACTION: Mutex<()> = Mutex::new(());

pub(crate) fn ensure_live_renderer_available() -> Result<()> {
    anyhow::ensure!(
        !APP_STOPPED.load(Ordering::Acquire),
        "the process-owned live renderer has been shut down; use a fresh process for another controlled run"
    );
    Ok(())
}

pub(crate) fn shutdown_live_renderer() -> Result<()> {
    let _transaction = CAPTURE_TRANSACTION
        .lock()
        .map_err(|_| anyhow::anyhow!("capture transaction lock poisoned"))?;
    APP_STOPPED.store(true, Ordering::Release);
    bevy_zeroverse::headless::shutdown_app()
        .map_err(|_| anyhow::anyhow!("renderer panicked during shutdown"))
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
    pub fn new(config: LiveDatasetConfig) -> Self {
        config
            .zeroverse_config
            .validate_ovoxel()
            .expect("invalid O-voxel dataset configuration");
        Self {
            config,
            initialized: AtomicBool::new(false),
            completed: Mutex::new(0),
        }
    }

    fn ensure_initialized(&self) -> Result<()> {
        ensure_live_renderer_available()?;
        if self.initialized.load(Ordering::Acquire) {
            return Ok(());
        }
        if env::var("BEVY_ZEROVERSE_FAKE_APP").is_err() {
            let requested = app_contract(&self.config)?;
            let active = APP_CONTRACT.get_or_init(|| requested.clone());
            anyhow::ensure!(
                active == &requested,
                "LiveDataset supports one renderer configuration per process; use a fresh process for different dimensions, timesteps, modes, assets or scene settings"
            );
        }
        if self
            .initialized
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Ok(());
        }

        bevy_zeroverse::headless::setup_globals(
            self.config
                .asset_root
                .as_ref()
                .map(|p| normalize_asset_root(p).display().to_string()),
        );

        // Allow tests to bypass spawning the full Bevy app while still driving channel-based flows.
        if env::var("BEVY_ZEROVERSE_FAKE_APP").is_ok() {
            return Ok(());
        }

        let started = APP_STARTED.get_or_init(|| AtomicBool::new(false));
        if started
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
            && !self.config.app_on_main_thread
        {
            bevy_zeroverse::headless::setup_and_run_app(
                true,
                Some(self.config.zeroverse_config.clone()),
            );
        }

        if self.config.app_on_main_thread
            && let Some(ready) = self.config.app_ready.as_ref()
        {
            while !ready.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(10));
            }
        }
        Ok(())
    }

    fn receive_sample(&self) -> Result<ZeroverseSample> {
        let receiver = bevy_zeroverse::io::channels::sample_receiver()
            .context("sample receiver not initialized")?
            .clone();

        let lock = receiver
            .lock()
            .map_err(|_| anyhow::anyhow!("sample receiver lock poisoned"))?;
        let started = std::time::Instant::now();
        loop {
            if let Some(error) = bevy_zeroverse::io::channels::take_capture_error() {
                anyhow::bail!(error);
            }
            match lock.recv_timeout(Duration::from_millis(100)) {
                Ok(sample) => return Ok(sample),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                    if started.elapsed() < self.config.timeout => {}
                Err(err) => anyhow::bail!("failed to recv sample: {err:?}"),
            }
        }
    }

    fn request_next(
        &self,
        request: Option<&CaptureRequest>,
        clip_key: Option<ClipKey>,
        lookahead: (usize, &[CaptureRequest]),
        idle_work: bevy_zeroverse::io::channels::IdleWork,
        recover_scene_rejections: bool,
    ) -> Result<()> {
        // Ensure the app channels are present even if initialization was skipped (e.g. in tests).
        if !bevy_zeroverse::io::channels::channels_initialized() {
            bevy_zeroverse::headless::setup_globals(
                self.config
                    .asset_root
                    .as_ref()
                    .map(|p| normalize_asset_root(p).display().to_string()),
            );
        }

        let sender = bevy_zeroverse::io::channels::app_frame_sender();
        sender
            .send(bevy_zeroverse::io::channels::AppFrameRequest {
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
            })
            .context("failed to signal zeroverse app for next sample")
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
        let _transaction = CAPTURE_TRANSACTION
            .lock()
            .map_err(|_| anyhow::anyhow!("capture transaction lock poisoned"))?;
        self.ensure_initialized()?;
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
        self.request_next(
            request,
            clip_key,
            lookahead,
            idle_work,
            recover_scene_rejections,
        )?;
        let result = self.receive_sample();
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
        let sample = result?;
        *completed = completed.wrapping_add(1);
        let telemetry = bevy_zeroverse::io::channels::take_capture_telemetry();
        Ok((sample, telemetry))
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

type ChunkCache = Vec<(usize, Vec<ZeroverseSample>)>;

pub struct ChunkDataset {
    chunks: Vec<(PathBuf, usize, usize)>, // (path, start_idx, len)
    total: usize,
    cache: Arc<Mutex<ChunkCache>>,
}

impl ChunkDataset {
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let mut chunks = Vec::new();
        let mut total = 0usize;

        for path in discover_chunks(dir)? {
            let samples = load_chunk(&path)?;
            let len = samples.len();
            let start = total;
            total += len;
            chunks.push((path.clone(), start, len));
        }

        Ok(Self {
            chunks,
            total,
            cache: Arc::new(Mutex::new(Vec::new())),
        })
    }

    fn fetch_chunk(&self, idx: usize) -> Result<Vec<ZeroverseSample>> {
        if let Ok(cache) = self.cache.lock()
            && let Some((_, samples)) = cache.iter().find(|(chunk_start, samples)| {
                let chunk_end = chunk_start + samples.len();
                idx >= *chunk_start && idx < chunk_end
            })
        {
            return Ok(samples.clone());
        }

        let (path, start, _) = self
            .chunks
            .iter()
            .find(|(_, start, len)| {
                let end = *start + *len;
                idx >= *start && idx < end
            })
            .ok_or_else(|| anyhow::anyhow!("chunk index {idx} is not mapped"))?
            .clone();

        let samples = load_chunk(&path)?;

        if let Ok(mut cache) = self.cache.lock() {
            cache.push((start, samples.clone()));
            if cache.len() > 2 {
                cache.remove(0);
            }
        }

        Ok(samples)
    }
}

impl Dataset<ZeroverseSample> for ChunkDataset {
    fn len(&self) -> usize {
        self.total
    }

    fn get(&self, index: usize) -> Result<ZeroverseSample, DatasetError> {
        assert!(index < self.total, "chunk dataset index out of bounds");
        let (_, start, _) = self
            .chunks
            .iter()
            .find(|(_, start, len)| index >= *start && index < *start + *len)
            .expect("validated chunk index map");
        let chunk = self
            .fetch_chunk(index)
            .map_err(|err| DatasetError::new(std::io::Error::other(err)))?;
        chunk.get(index - start).cloned().ok_or_else(|| {
            DatasetError::new(std::io::Error::other("chunk size changed after discovery"))
        })
    }
}

#[cfg(test)]
mod live_tests {
    use super::*;
    use bevy_zeroverse::io::channels;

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
