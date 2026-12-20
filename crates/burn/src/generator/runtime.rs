//! Process-owned renderer lifetime and admission shared by the archive workers.
use super::{CaptureControl, GenConfig};
use crate::dataset::{LiveDataset, LiveDatasetConfig, normalize_asset_root};
use anyhow::{Context, Result, anyhow};
use bevy_zeroverse::headless::{self, ForegroundRenderer};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};

pub(super) struct Run<'a> {
    pub(super) config: &'a GenConfig,
    pub(super) control: Option<&'a Arc<CaptureControl>>,
    pub(super) dataset: LiveDataset,
    pub(super) end: usize,
    next_sample: AtomicUsize,
    next_chunk: AtomicUsize,
    stopped: AtomicBool,
}

pub(super) fn generate(config: GenConfig, control: Option<Arc<CaptureControl>>) -> Result<()> {
    let scene = config.scene_config();
    let asset_root = config.asset_root.as_deref().map(normalize_asset_root);
    let ready = config
        .main_thread_app
        .then(|| Arc::new(AtomicBool::new(false)));
    let dataset = LiveDataset::try_new(LiveDatasetConfig {
        asset_root: asset_root.clone(),
        num_samples: config.samples,
        timeout: Duration::from_secs(config.timeout_secs),
        zeroverse_config: scene.clone(),
        app_on_main_thread: config.main_thread_app,
        app_ready: ready.clone(),
    })?;
    let renderer = if config.main_thread_app {
        // Claim before issuing requests. An early error from any worker can
        // now request exit without racing renderer startup or polling a flag.
        headless::setup_globals(asset_root.map(|root| root.display().to_string()));
        Some(ForegroundRenderer::prepare(Some(scene), ready)?)
    } else {
        None
    };
    let run = Run {
        config: &config,
        control: control.as_ref(),
        dataset,
        end: if config.samples == 0 {
            usize::MAX
        } else {
            config.sample_offset + config.samples
        },
        next_sample: AtomicUsize::new(config.sample_offset),
        next_chunk: AtomicUsize::new(config.chunk_offset),
        stopped: AtomicBool::new(false),
    };
    let result = run.execute(renderer);
    // Join the final renderer even after capture/export errors. Keep the
    // original error if shutdown also failed.
    let shutdown = run.dataset.finish(control.is_some());
    result.and(shutdown)
}

impl Run<'_> {
    fn execute(&self, renderer: Option<ForegroundRenderer>) -> Result<()> {
        // No worker may start waiting on the renderer unless the entire
        // pool was created. A failed thread spawn releases its peers cleanly.
        let start = Mutex::new(());
        let workers = if self.config.samples == 0 {
            self.config.workers
        } else {
            self.config.workers.min(self.config.samples)
        };
        // A failing adapter can otherwise be opened once by every producer
        // already queued on the capture lock. Controlled capture has a single
        // producer and keeps its lazy startup after admission.
        if renderer.is_none() && workers > 1 {
            self.dataset.initialize()?;
        }
        thread::scope(|scope| {
            let gate = start.lock().unwrap();
            let mut handles = Vec::new();
            for index in 0..workers {
                let worker = thread::Builder::new()
                    .name(format!("zeroverse-capture-{index}"))
                    .spawn_scoped(scope, || {
                        drop(start.lock().unwrap());
                        self.stop_on_error(|| self.worker())
                    });
                match worker {
                    Ok(handle) => handles.push(handle),
                    Err(error) => {
                        self.stopped.store(true, Ordering::Release);
                        drop(gate);
                        return Err(error).context("could not start capture worker");
                    }
                }
            }
            let join = move || {
                // Join all writers and capture workers even after the first error.
                let mut result = Ok(());
                for handle in handles {
                    let worker = handle
                        .join()
                        .unwrap_or_else(|_| Err(anyhow!("capture worker panicked")));
                    result = result.and(worker);
                }
                result
            };
            if let Some(renderer) = renderer {
                let monitor = thread::Builder::new()
                    .name("zeroverse-stop".into())
                    .spawn_scoped(scope, move || {
                        let result = join();
                        headless::request_exit();
                        result
                    })
                    .inspect_err(|_| self.stopped.store(true, Ordering::Release))?;
                drop(gate);
                let startup = renderer.try_run();
                let result = monitor
                    .join()
                    .map_err(|_| anyhow!("capture monitor panicked"))?;
                startup.and(result)
            } else {
                drop(gate);
                join()
            }
        })
    }

    fn worker(&self) -> Result<()> {
        if self.stopped() {
            return Ok(());
        }
        // One batch can be encoding while the next is captured. A
        // rendezvous bounds memory and also provides the rejection fence.
        thread::scope(|scope| {
            let (tx, rx) = mpsc::sync_channel(0);
            let writer = thread::Builder::new()
                .name("zeroverse-export".into())
                .spawn_scoped(scope, move || self.stop_on_error(|| self.write(rx)))?;
            let capture = self.stop_on_error(|| self.capture(tx));
            // Prefer the actual I/O error over a disconnected sender.
            writer
                .join()
                .map_err(|_| anyhow!("CPU dataset writer panicked"))??;
            capture
        })
    }

    /// An error or unwind in any stage stops *all* open-ended producers.
    /// Already accepted exports still own their data through publication.
    fn stop_on_error(&self, job: impl FnOnce() -> Result<()>) -> Result<()> {
        struct Stop<'a>(Option<&'a AtomicBool>);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                if let Some(stopped) = self.0 {
                    stopped.store(true, Ordering::Release);
                }
            }
        }
        let mut guard = Stop(Some(&self.stopped));
        job()?;
        guard.0 = None;
        Ok(())
    }

    pub(super) fn stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    pub(super) fn claim(&self) -> Option<usize> {
        if self.stopped() {
            return None;
        }
        self.next_sample
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |i| {
                (i < self.end).then(|| i + 1)
            })
            .ok()
    }

    pub(super) fn publication_index(&self) -> Result<usize> {
        self.next_chunk
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |i| i.checked_add(1))
            .map_err(|_| anyhow!("archive output index exhausted"))
    }
}
