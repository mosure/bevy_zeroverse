//! Lifetime of the single process-owned renderer and its startup handshake.
use super::{create_app, signaled_runner, BevyZeroverseConfig, EXIT_REQUESTED};
use crate::io::channels;
use anyhow::{bail, ensure, Result};
use bevy::prelude::App;
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, RecvTimeoutError},
        Arc, Condvar, Mutex,
    },
    thread,
    time::Duration,
};

// The slot stays occupied until join returns. Otherwise a second startup can
// clear the exit flag while the first runner is still waiting for a request.
enum Slot {
    Idle,
    Foreground,
    Background(thread::JoinHandle<()>),
    Joining(thread::ThreadId),
}

static APP_THREAD: Mutex<Slot> = Mutex::new(Slot::Idle);
static JOINED: Condvar = Condvar::new();
static STOPPED: AtomicBool = AtomicBool::new(false);

enum Startup {
    Background(mpsc::Sender<()>),
    Foreground(Arc<AtomicBool>),
}

/// Held across construction, the run loop and all early returns. Process-wide
/// channel senders outlive the app, so disconnect alone cannot signal its exit.
pub(super) struct Runner(Option<Startup>);

impl Runner {
    fn claim(slot: &Slot, signal: Option<Startup>) -> Result<Self> {
        ensure!(
            matches!(slot, Slot::Idle),
            "a renderer is already registered"
        );
        channels::init_channels();
        if renderer_stopped() {
            channels::reset_stopped_renderer()?;
        }
        Ok(Self::managed(signal))
    }

    pub(super) fn foreground(ready: Option<Arc<AtomicBool>>) -> Result<Self> {
        let mut slot = APP_THREAD.lock().unwrap();
        let runner = Self::claim(&slot, ready.map(Startup::Foreground))?;
        *slot = Slot::Foreground;
        Ok(runner)
    }

    fn managed(signal: Option<Startup>) -> Self {
        EXIT_REQUESTED.store(false, Ordering::Release);
        STOPPED.store(false, Ordering::Release);
        Self(signal)
    }

    fn run(self, mut app: App) {
        app.set_runner(move |app| signaled_runner(app, self));
        app.run();
    }

    pub(super) fn ready(&self) {
        match &self.0 {
            Some(Startup::Background(signal)) => {
                let _ = signal.send(());
            }
            Some(Startup::Foreground(flag)) => flag.store(true, Ordering::Release),
            None => {}
        }
    }
}

impl Drop for Runner {
    fn drop(&mut self) {
        STOPPED.store(true, Ordering::Release);
        if !matches!(self.0, Some(Startup::Background(_))) {
            *APP_THREAD.lock().unwrap() = Slot::Idle;
        }
    }
}

/// True after the renderer exits or unwinds, even when startup never completed.
pub fn renderer_stopped() -> bool {
    STOPPED.load(Ordering::Acquire)
}

fn managed_config(args: Option<BevyZeroverseConfig>) -> Result<BevyZeroverseConfig> {
    let config = match args {
        Some(config) => config,
        #[cfg(not(target_arch = "wasm32"))]
        None => BevyZeroverseConfig::try_from_viewer_args(std::env::args_os())?,
        #[cfg(target_arch = "wasm32")]
        None => bail!("browser dataset readback is unavailable"),
    };
    config
        .validate_readback_config()
        .map_err(anyhow::Error::msg)?;
    Ok(config)
}

/// Start the single background renderer and wait for its initialization frames.
/// Failed construction retires the worker. A timeout requests cooperative
/// exit. Call [`shutdown_app`] to join after a timeout or a successful run.
pub fn start_background_app(args: Option<BevyZeroverseConfig>, timeout: Duration) -> Result<()> {
    let (id, rx) = spawn_renderer(args)?;
    wait_for_startup(id, rx, timeout)
}

/// An owned background renderer. Its last request can still be in the
/// graphics driver when capture returns. Join before destroying the host.
/// A handle can never shut down a replacement renderer.
#[must_use = "keep the renderer alive until all capture clients finish"]
pub struct BackgroundRenderer(Option<thread::ThreadId>);

impl BackgroundRenderer {
    /// Wait for initialization for up to `timeout`. A failed startup also
    /// waits for cooperative cleanup before returning the error.
    pub fn start(args: Option<BevyZeroverseConfig>, timeout: Duration) -> Result<Self> {
        let (id, rx) = spawn_renderer(args)?;
        let owner = Self(Some(id));
        wait_for_startup(id, rx, timeout)?;
        Ok(owner)
    }

    /// Stop and join, reporting any panic in the renderer thread.
    pub fn close(mut self) -> thread::Result<()> {
        self.join()
    }

    fn join(&mut self) -> thread::Result<()> {
        let Some(id) = self.0.take() else {
            return Ok(());
        };
        shutdown(Some(id))
    }
}

impl Drop for BackgroundRenderer {
    fn drop(&mut self) {
        let _ = self.join();
    }
}

fn spawn_renderer(
    args: Option<BevyZeroverseConfig>,
) -> Result<(thread::ThreadId, mpsc::Receiver<()>)> {
    let args = managed_config(args)?;
    let (tx, rx) = mpsc::channel();
    let id = {
        let mut slot = APP_THREAD.lock().unwrap();
        let runner = Runner::claim(&slot, Some(Startup::Background(tx)))?;
        let worker = thread::Builder::new()
            .name("zeroverse-renderer".into())
            .spawn(move || runner.run(create_app(None, Some(args), false)))?;
        let id = worker.thread().id();
        *slot = Slot::Background(worker);
        id
    };
    Ok((id, rx))
}

fn wait_for_startup(id: thread::ThreadId, rx: mpsc::Receiver<()>, timeout: Duration) -> Result<()> {
    match rx.recv_timeout(timeout) {
        Ok(()) => Ok(()),
        Err(RecvTimeoutError::Disconnected) => {
            // The guard carrying the only ready sender already dropped. Join
            // this exact worker to preserve its failure and retire the slot.
            if let Err(payload) = shutdown(Some(id)) {
                bail!(crate::app::startup_failure(payload));
            }
            bail!("renderer exited during initialization")
        }
        Err(RecvTimeoutError::Timeout) => {
            cancel_startup(id);
            bail!("renderer initialization timed out after {timeout:?}")
        }
    }
}

fn cancel_startup(id: thread::ThreadId) {
    // Shutdown can join this worker and register a replacement between
    // recv_timeout and cancellation. The old timeout must not stop it.
    let slot = APP_THREAD.lock().unwrap();
    if matches!(&*slot, Slot::Background(worker) if worker.thread().id() == id) {
        request_exit();
    }
}

pub fn setup_and_run_app(new_thread: bool, args: Option<BevyZeroverseConfig>) {
    if new_thread {
        start_background_app(args, Duration::from_secs(300)).expect("background renderer startup");
    } else {
        run_app_on_current_thread(args, None);
    }
}

pub fn run_app_on_current_thread(
    args: Option<BevyZeroverseConfig>,
    ready: Option<Arc<AtomicBool>>,
) {
    ForegroundRenderer::prepare(args, ready)
        .expect("foreground renderer startup")
        .run();
}

/// A reservation for the process-owned renderer. Prepare it before starting
/// workers so a cancellation or failure during startup cannot race an exit
/// flag reset. Dropping the reservation releases the slot on every error path.
#[must_use = "call run on the thread that will own the renderer"]
pub struct ForegroundRenderer {
    runner: Runner,
    config: BevyZeroverseConfig,
}

impl ForegroundRenderer {
    /// Validate the settings and claim the renderer without creating a device.
    pub fn prepare(
        args: Option<BevyZeroverseConfig>,
        ready: Option<Arc<AtomicBool>>,
    ) -> Result<Self> {
        let config = managed_config(args)?;
        let runner = Runner::foreground(ready)?;
        Ok(Self { runner, config })
    }

    /// Build the app and process requests on the calling thread until exit.
    pub fn run(self) {
        self.runner.run(create_app(None, Some(self.config), false));
    }

    /// Like [`Self::run`], returning native construction errors to the caller.
    /// A failed construction releases this reservation without signaling ready.
    pub fn try_run(self) -> Result<()> {
        let app = super::try_create_app(None, self.config, false).map_err(anyhow::Error::msg)?;
        self.runner.run(app);
        Ok(())
    }
}

pub fn request_exit() {
    EXIT_REQUESTED.store(true, Ordering::Release);
}

/// Stop and join the process-owned background renderer after its consumers finish.
/// A main-thread runner receives the exit request without a background join.
pub fn shutdown_app() -> thread::Result<()> {
    shutdown(None)
}

fn shutdown(owned: Option<thread::ThreadId>) -> thread::Result<()> {
    let mut slot = APP_THREAD.lock().unwrap();
    let id = match &*slot {
        Slot::Background(worker) => worker.thread().id(),
        Slot::Joining(id) => *id,
        Slot::Idle | Slot::Foreground => {
            if owned.is_none() {
                request_exit();
            }
            return Ok(());
        }
    };
    if owned.is_some_and(|owner| owner != id) {
        return Ok(());
    }
    request_exit();
    if id == thread::current().id() {
        return Err(Box::new(
            "the renderer must be joined by its consumer thread",
        ));
    }
    if matches!(*slot, Slot::Joining(_)) {
        // Another consumer owns the handle. Never join a subsequent runner.
        drop(
            JOINED
                .wait_while(
                    slot,
                    |slot| matches!(slot, Slot::Joining(active) if *active == id),
                )
                .unwrap(),
        );
        return Ok(());
    }
    let Slot::Background(worker) = std::mem::replace(&mut *slot, Slot::Joining(id)) else {
        unreachable!()
    };
    drop(slot);
    let result = worker.join();
    *APP_THREAD.lock().unwrap() = Slot::Idle;
    JOINED.notify_all();
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::prelude::{AppExit, MessageWriter, Update};

    static TEST: Mutex<()> = Mutex::new(());

    #[test]
    fn foreground_reservation_outlives_the_render_world() {
        #[derive(bevy::prelude::Resource)]
        struct OnTeardown(mpsc::Sender<(bool, bool)>);
        impl Drop for OnTeardown {
            fn drop(&mut self) {
                let _ = self
                    .0
                    .send((renderer_stopped(), Runner::foreground(None).is_ok()));
            }
        }

        let _guard = TEST.lock().unwrap();
        let (tx, rx) = mpsc::channel();
        let mut app = App::new();
        app.insert_resource(OnTeardown(tx));
        let runner = Runner::foreground(None).unwrap();
        request_exit();
        assert_eq!(signaled_runner(app, runner), AppExit::Success);
        assert_eq!(rx.try_recv(), Ok((false, false)));
        assert!(renderer_stopped());
        drop(Runner::foreground(None).unwrap());
    }

    #[test]
    fn foreground_reservation_excludes_a_second_startup_and_releases_on_drop() {
        let _guard = TEST.lock().unwrap();
        let config = BevyZeroverseConfig {
            headless: true,
            image_copiers: true,
            num_cameras: 1,
            ..Default::default()
        };
        let prepare = || ForegroundRenderer::prepare(Some(config.clone()), None);
        let renderer = prepare().unwrap();
        request_exit();
        assert!(prepare().is_err());
        assert!(EXIT_REQUESTED.load(Ordering::Acquire));
        drop(renderer);
        assert!(renderer_stopped());
        let next = prepare().unwrap();
        assert!(!EXIT_REQUESTED.load(Ordering::Acquire));
        drop(next);
    }

    #[cfg(panic = "unwind")]
    #[test]
    fn failed_startup_preserves_the_cause_and_releases_only_its_own_slot() {
        let _guard = TEST.lock().unwrap();
        let (tx, rx) = mpsc::channel();
        let id = {
            let mut slot = APP_THREAD.lock().unwrap();
            let runner = Runner::claim(&slot, Some(Startup::Background(tx))).unwrap();
            let worker = thread::spawn(move || {
                let _runner = runner;
                panic!("injected graphics construction failure");
            });
            let id = worker.thread().id();
            *slot = Slot::Background(worker);
            id
        };
        let failure = wait_for_startup(id, rx, Duration::from_secs(5)).unwrap_err();
        assert!(failure
            .to_string()
            .contains("injected graphics construction failure"));
        assert!(renderer_stopped());
        let replacement = Runner::foreground(None).unwrap();
        shutdown(Some(id)).unwrap();
        assert!(!EXIT_REQUESTED.load(Ordering::Acquire));
        drop(replacement);
    }

    #[test]
    fn only_a_primed_runner_can_signal_readiness() {
        let _guard = TEST.lock().unwrap();
        let (tx, rx) = mpsc::channel();
        let thread = thread::spawn(|| {
            let _runner = Runner::managed(Some(Startup::Background(tx)));
            panic!("injected construction failure");
        });
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(2)),
            Err(RecvTimeoutError::Disconnected)
        );
        assert!(thread.join().is_err());
        assert!(renderer_stopped());

        let (tx, rx) = mpsc::channel();
        let mut app = App::new();
        app.add_systems(Update, |mut exits: MessageWriter<AppExit>| {
            exits.write(AppExit::error());
        });
        let runner = Runner::managed(Some(Startup::Background(tx)));
        assert!(signaled_runner(app, runner).is_error());
        assert_eq!(rx.try_recv(), Err(mpsc::TryRecvError::Disconnected));
        assert!(renderer_stopped());

        let (tx, rx) = mpsc::channel();
        let runner = Runner::managed(Some(Startup::Background(tx)));
        assert!(!renderer_stopped());
        runner.ready();
        assert!(rx.try_recv().is_ok());
        drop(runner);
        assert!(renderer_stopped());
    }

    #[test]
    fn a_fatal_regeneration_frame_never_starts_the_sampler() {
        use crate::scene::{
            procedural_indoor::preparation::IndoorPrefetch, RegenerateSceneEvent,
            ZeroverseSceneType,
        };

        let _guard = TEST.lock().unwrap();
        let runner = Runner::foreground(None).unwrap();
        let mut app = App::new();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let frames = calls.clone();
        app.insert_resource(BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::ProceduralIndoor,
            headless: true,
            ..Default::default()
        })
        .init_resource::<IndoorPrefetch>()
        .init_resource::<crate::sample::CaptureFailure>()
        .init_resource::<crate::sample::failure::SceneCaptureError>()
        .add_message::<RegenerateSceneEvent>()
        .add_systems(Update, move |mut exits: MessageWriter<AppExit>| {
            // Four startup frames are followed by the indexed reset.
            if frames.fetch_add(1, Ordering::Relaxed) >= 4 {
                exits.write(AppExit::error());
            }
        });
        channels::app_frame_sender()
            .send(channels::AppFrameRequest {
                indoor_seed: Some(74),
                ..Default::default()
            })
            .unwrap();
        assert!(signaled_runner(app, runner).is_error());
        assert_eq!(calls.load(Ordering::Relaxed), 5);
        assert!(renderer_stopped());
    }

    #[test]
    fn joining_excludes_new_runners_and_restart_retires_abandoned_work() {
        let _guard = TEST.lock().unwrap();
        let (release, exiting) = mpsc::channel();
        let (tx, _) = mpsc::channel();
        let id = {
            let mut slot = APP_THREAD.lock().unwrap();
            let runner = Runner::claim(&slot, Some(Startup::Background(tx))).unwrap();
            let worker = thread::spawn(move || {
                exiting.recv_timeout(Duration::from_secs(5)).unwrap();
                drop(runner);
            });
            let id = worker.thread().id();
            *slot = Slot::Background(worker);
            id
        };
        cancel_startup(thread::current().id());
        assert!(!EXIT_REQUESTED.load(Ordering::Acquire));
        // The managed caller abandons a request before it reaches the renderer.
        assert!(matches!(
            channels::request_sample(Default::default(), Duration::ZERO),
            Err(channels::RequestError::Timeout { previous: false })
        ));
        cancel_startup(id);
        assert!(EXIT_REQUESTED.load(Ordering::Acquire));
        let joiner = thread::spawn(shutdown_app);
        let started = std::time::Instant::now();
        while !matches!(*APP_THREAD.lock().unwrap(), Slot::Joining(_)) {
            assert!(started.elapsed() < Duration::from_secs(3));
            thread::yield_now();
        }
        assert!(Runner::foreground(None).is_err());
        assert!(EXIT_REQUESTED.load(Ordering::Acquire));
        release.send(()).unwrap();
        joiner.join().unwrap().unwrap();
        assert!(renderer_stopped());

        // Old pixels or diagnostics on the process-wide channels must not
        // become the first observation of the replacement renderer.
        channels::sample_sender().send(Default::default()).unwrap();
        channels::report_capture_failure("previous renderer".into());
        let runner = Runner::foreground(None).unwrap();
        cancel_startup(id);
        assert!(!EXIT_REQUESTED.load(Ordering::Acquire));
        assert!(channels::take_capture_error().is_none());
        assert!(channels::app_frame_receiver()
            .unwrap()
            .lock()
            .unwrap()
            .try_recv()
            .is_err());
        assert!(matches!(
            channels::request_sample(Default::default(), Duration::ZERO),
            Err(channels::RequestError::Timeout { previous: false })
        ));
        drop(runner);
        drop(Runner::foreground(None).unwrap());
    }
}
