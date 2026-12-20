//! Process-owned Python capture. Never read the embedding interpreter's CLI.
use crate::Sample;
use bevy_zeroverse::{
    app::BevyZeroverseConfig,
    camera::{formats::CameraExtent, PlaybackMode},
    headless::{setup_globals, shutdown_app, start_background_app},
    io::channels,
    scene::ZeroverseSceneType,
};
use pyo3::{
    exceptions::{PyRuntimeError, PyTimeoutError},
    prelude::*,
};
use std::{
    sync::{
        atomic::{AtomicU32, Ordering},
        Mutex, MutexGuard,
    },
    time::Duration,
};

const TIMEOUT: Duration = Duration::from_secs(300);

#[derive(Clone, Copy)]
enum Engine {
    New,
    Active { indoor: bool },
    Stopped,
}

static ENGINE: Mutex<Engine> = Mutex::new(Engine::New);
static OWNER_PID: AtomicU32 = AtomicU32::new(0);

fn engine() -> PyResult<MutexGuard<'static, Engine>> {
    // A fork inherits the channel endpoints and the mutex, but none of
    // Bevy's worker threads. Check before touching a possibly inherited lock.
    let owner = OWNER_PID.load(Ordering::Acquire);
    if owner != 0 && owner != std::process::id() {
        return Err(PyRuntimeError::new_err(
            "cannot reuse a forked renderer; use spawn or initialize only inside DataLoader workers",
        ));
    }
    ENGINE
        .lock()
        .map_err(|_| PyRuntimeError::new_err("renderer lock poisoned"))
}

fn default_capture() -> BevyZeroverseConfig {
    BevyZeroverseConfig {
        editor: false,
        headless: true,
        image_copiers: true,
        width: 256.,
        height: 256.,
        num_cameras: 1,
        playback_mode: PlaybackMode::Still,
        playback_steps: 1,
        ..Default::default()
    }
}

/// Start the renderer. Without overrides, capture one 256x256 RGB object view.
#[pyfunction]
#[pyo3(signature = (override_args=None, asset_root=None))]
pub fn initialize(
    py: Python<'_>,
    override_args: Option<BevyZeroverseConfig>,
    asset_root: Option<String>,
) -> PyResult<()> {
    let config = override_args.unwrap_or_else(default_capture);
    config
        .validate_readback_config()
        .map_err(PyRuntimeError::new_err)?;
    py.detach(move || {
        let mut engine = engine()?;
        if !matches!(*engine, Engine::New) {
            return Err(PyRuntimeError::new_err(
                "one Bevy engine is supported per process; create a fresh process for a different dataset configuration",
            ));
        }
        OWNER_PID.store(std::process::id(), Ordering::Release);
        let indoor = config.scene_type == ZeroverseSceneType::ProceduralIndoor;
        setup_globals(asset_root);
        *engine = Engine::Stopped;
        start_background_app(Some(config), TIMEOUT)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        *engine = Engine::Active { indoor };
        Ok(())
    })
}

/// Stop and join this process's renderer after consuming its final sample.
/// Previously returned samples remain valid. A new run needs a fresh process.
#[pyfunction]
pub fn shutdown(py: Python<'_>) -> PyResult<()> {
    py.detach(|| {
        let mut engine = engine()?;
        if !matches!(*engine, Engine::New) {
            *engine = Engine::Stopped;
            shutdown_app()
                .map_err(|_| PyRuntimeError::new_err("renderer panicked during shutdown"))?;
        }
        Ok(())
    })
}

pub fn next(
    py: Python<'_>,
    indoor_seed: Option<u64>,
    rgb_artifact_eligible_cameras_by_timestep: Option<Vec<Vec<usize>>>,
    camera_extents: Option<Vec<(u32, u32)>>,
) -> PyResult<Sample> {
    next_with_prefetch(
        py,
        indoor_seed,
        rgb_artifact_eligible_cameras_by_timestep,
        camera_extents,
        0,
        None,
    )
}

/// Capture one sample. For an indexed indoor stream, prefetch_indoor permits
/// preparing up to four following consecutive seeds on the CPU.
/// timeout_secs bounds the wait for a capture, including queued work (default 300).
#[pyfunction(name = "next")]
#[pyo3(signature = (indoor_seed=None, rgb_artifact_eligible_cameras_by_timestep=None, camera_extents=None, *, prefetch_indoor=0, timeout_secs=None))]
pub(super) fn next_with_prefetch(
    py: Python<'_>,
    indoor_seed: Option<u64>,
    rgb_artifact_eligible_cameras_by_timestep: Option<Vec<Vec<usize>>>,
    camera_extents: Option<Vec<(u32, u32)>>,
    prefetch_indoor: usize,
    timeout_secs: Option<f64>,
) -> PyResult<Sample> {
    if prefetch_indoor > 4 || (prefetch_indoor > 0 && indoor_seed.is_none()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "prefetch_indoor must be 0..=4 and requires indoor_seed when enabled",
        ));
    }
    let timeout = match timeout_secs {
        None => TIMEOUT,
        Some(seconds) => Duration::try_from_secs_f64(seconds)
            .ok()
            .filter(|_| seconds >= 1e-9)
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(
                    "timeout_secs must be a finite duration in [1e-9, 2**64)",
                )
            })?,
    };
    py.detach(|| {
        let engine = *engine()?;
        match engine {
            Engine::New => {
                return Err(PyRuntimeError::new_err(
                    "bevy_zeroverse_ffi not initialized, call initialize() first",
                ))
            }
            Engine::Stopped => return Err(PyRuntimeError::new_err("renderer shut down")),
            Engine::Active { indoor: false } if indoor_seed.is_some() => {
                return Err(PyRuntimeError::new_err(
                    "indoor_seed requests require a procedural_indoor configuration",
                ))
            }
            Engine::Active { .. } => {}
        }
        channels::request_sample(
            channels::AppFrameRequest {
                indoor_seed,
                prefetch_indoor,
                clip_key: None,
                planned_camera_extents: Vec::new(),
                camera_extents: camera_extents.map(|bank| {
                    bank.into_iter()
                        .map(|(width, height)| CameraExtent { width, height })
                        .collect()
                }),
                rgb_artifact_eligible_cameras_by_timestep,
                ..Default::default()
            },
            timeout,
        )
        .map(|(sample, _)| Sample::from(sample))
        .map_err(|error| match error {
            channels::RequestError::Timeout { .. } => PyTimeoutError::new_err(error.to_string()),
            channels::RequestError::Capture(_) => PyRuntimeError::new_err(error.to_string()),
        })
    })
}
