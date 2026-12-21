//! Recovery for the standalone native kiosk. A heartbeat follows a rendered window frame through
//! surface acquisition and the return from presentation. An independent thread can still act if Winit or present stops.
use super::BevyZeroverseConfig;
use crate::scene::{procedural_indoor::IndoorGenerationStatus, ZeroverseSceneType};
use bevy::{
    prelude::*,
    render::{
        error_handler::{ErrorType, RenderError, RenderErrorHandler, RenderErrorPolicy},
        RenderApp,
    },
    window::{AppLifecycle, ClosingWindow, ExitSystems, PrimaryWindow, WindowOccluded},
};
use std::{
    process::Command,
    sync::{mpsc, Arc, Mutex},
    time::{Duration, Instant},
};

const DEADLINE: Duration = Duration::from_secs(60);
const WAKE_AFTER: Duration = Duration::from_secs(3);
const MAX_RESTARTS: u8 = 3;
const RECOVERY_ENV: &str = "BEVY_ZEROVERSE_KIOSK_RECOVERY";

pub(super) fn automated(config: &BevyZeroverseConfig) -> bool {
    config.kiosk
        && !config.headless
        && config.regenerate_ms != 0
        && config.scene_type == ZeroverseSceneType::ProceduralIndoor
}

pub(super) fn launch_config(cli: BevyZeroverseConfig) -> (BevyZeroverseConfig, u8) {
    std::env::var(RECOVERY_ENV)
        .ok()
        .and_then(|value| serde_json::from_str::<(BevyZeroverseConfig, u8)>(&value).ok())
        .filter(|(c, n)| {
            automated(c) && (1..=MAX_RESTARTS).contains(n) && c.validate_render_config().is_ok()
        })
        .unwrap_or((cli, 0))
}

pub(super) fn open_window(config: BevyZeroverseConfig, failures: u8) -> Result<App, String> {
    if failures == 0 {
        return crate::app::try_viewer_app(None, config);
    }
    // The compositor may still be resetting the connection which just stalled.
    // Reconstruct only in a fresh process: Winit event loops are process-global.
    std::thread::sleep(Duration::from_secs(1 << failures));
    crate::app::try_viewer_app(None, config.clone()).inspect_err(|_| {
        if failures < MAX_RESTARTS {
            eprintln!("Kiosk: window initialization failed during recovery {failures}, retrying seed {:?}", config.indoor_seed);
            if let Err(error) = relaunch(&config, failures + 1) {
                eprintln!("Kiosk: could not reopen the viewer: {error}");
            }
        }
    })
}

struct State {
    config: BevyZeroverseConfig,
    attempted: Option<u64>,
    displayed: Option<u64>,
    rooms: u32,
    since_launch: Instant,
    last_completion: Instant,
    last_update: Option<Instant>,
    wake: Option<Arc<dyn Fn() + Send + Sync>>,
    armed: bool,
    failures: u8,
    room_timeouts: u8,
    device_lost: bool,
}
impl State {
    fn new(config: BevyZeroverseConfig, failures: u8, now: Instant) -> Self {
        let armed = automated(&config);
        Self {
            config,
            attempted: None,
            displayed: None,
            rooms: 0,
            since_launch: now,
            last_completion: now,
            last_update: None,
            wake: None,
            armed,
            failures,
            room_timeouts: 0,
            device_lost: false,
        }
    }
    fn arm(&mut self, enabled: bool, now: Instant) {
        self.last_update = enabled.then_some(now);
        if self.armed != enabled {
            self.armed = enabled;
            self.last_completion = now;
        }
    }
    fn pending_wake(&mut self, now: Instant) -> Option<Arc<dyn Fn() + Send + Sync>> {
        // At most one outstanding redraw. A request to wake the OS loop
        // is never itself evidence that a picture reached the window.
        if now.saturating_duration_since(self.last_update?) < WAKE_AFTER {
            return None;
        }
        self.last_update = None;
        self.wake.clone()
    }
    fn expired(&self, now: Instant) -> bool {
        self.armed && now.duration_since(self.last_completion) >= DEADLINE
    }
    fn presented(&mut self, seed: Option<u64>, now: Instant) {
        self.last_completion = now;
        if seed.is_some() && self.displayed != seed {
            self.displayed = seed;
            self.rooms = self.rooms.saturating_add(1);
        }
    }
    fn after_exit(&self, exit: &AppExit, now: Instant) -> Option<(BevyZeroverseConfig, u8)> {
        if self.device_lost && exit.is_error() {
            self.recovery(now)
        } else {
            None
        }
    }
    fn recovery(&self, now: Instant) -> Option<(BevyZeroverseConfig, u8)> {
        // A permanently unavailable display must not cause an unlimited relaunch loop.
        let healthy = self.rooms >= 2 && now.duration_since(self.since_launch) >= DEADLINE * 2;
        let failures = if healthy { 0 } else { self.failures };
        if failures >= MAX_RESTARTS {
            return None;
        }
        let mut config = self.config.clone();
        config.indoor_seed = self
            .attempted
            .or(self.displayed)
            .or(config.indoor_seed)
            .map(|seed| seed.wrapping_add(1));
        Some((config, failures + 1))
    }
}

#[derive(Resource)]
pub(super) struct Watch {
    state: Arc<Mutex<State>>,
    // Disconnect on normal app teardown, including an intentional window close.
    _lifetime: mpsc::Sender<()>,
}
impl Watch {
    pub(super) fn start(config: BevyZeroverseConfig, failures: u8) -> Self {
        let state = Arc::new(Mutex::new(State::new(config, failures, Instant::now())));
        let (lifetime, shutdown) = mpsc::channel();
        let monitor = state.clone();
        std::thread::Builder::new()
            .name("kiosk-watchdog".into())
            .spawn(move || monitor_render(monitor, shutdown))
            .expect("start native kiosk watchdog");
        Self {
            state,
            _lifetime: lifetime,
        }
    }

    pub(super) fn run(self, mut app: App) -> AppExit {
        let state = self.state.clone();
        self.install(&mut app);
        let exit = app.run();
        // Winit is process-global. Let the old application release its
        // resources before attempting to open a fresh window and device.
        let retry = state.lock().unwrap().after_exit(&exit, Instant::now());
        if let Some((config, failures)) = retry {
            eprintln!(
                "Kiosk lost the graphics device. Reopening at seed {:?} (recovery {failures})",
                config.indoor_seed
            );
            if let Err(error) = relaunch(&config, failures) {
                eprintln!("Kiosk could not reopen the viewer: {error}");
            }
        }
        exit
    }

    fn install(self, app: &mut App) {
        // A reactive window can stop issuing redraws just as we withhold
        // the grid for a room change. Winit's proxy wakes the main run loop
        // on macOS without calling any window or Metal API on this thread.
        if let Some(proxy) = app
            .world()
            .get_resource::<bevy::winit::EventLoopProxyWrapper>()
        {
            let proxy = (**proxy).clone();
            self.state.lock().unwrap().wake = Some(Arc::new(move || {
                let _ = proxy.send_event(bevy::winit::WinitUserEvent::WakeUp);
            }));
        }
        let render_state = self.state.clone();
        let Some(render) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        super::frame::install(render, move |frame| {
            render_state
                .lock()
                .unwrap()
                .presented(frame.seed, Instant::now());
        });
        // The close handler marks the window one frame before it is removed.
        // Disarm recovery as soon as teardown starts, even if present is slow.
        app.insert_resource(self)
            .insert_resource(RenderErrorHandler(render_error))
            .add_systems(Last, observe.after(ExitSystems));
    }
}

/// A reported loss shuts down the renderer before the no-frame watchdog
/// can fire. Reuse its restart budget only for a live, automated kiosk.
/// Closing windows, validation errors and allocation failures stay terminal.
fn render_error(error: &RenderError, main: &mut World, render: &mut World) -> RenderErrorPolicy {
    if matches!(error.ty, ErrorType::DeviceLost) && main.resource::<Messages<AppExit>>().is_empty()
    {
        let mut state = main.resource::<Watch>().state.lock().unwrap();
        if state.armed && automated(&state.config) {
            state.device_lost = true;
            state.arm(false, Instant::now());
        }
    }
    (RenderErrorHandler::default().0)(error, main, render)
}

fn monitor_render(monitor: Arc<Mutex<State>>, shutdown: mpsc::Receiver<()>) {
    let mut previous = Instant::now();
    while let Err(mpsc::RecvTimeoutError::Timeout) = shutdown.recv_timeout(Duration::from_secs(1)) {
        let now = Instant::now();
        let mut state = monitor.lock().unwrap();
        // Sleep/resume can advance a platform clock while every thread is stopped.
        if now.duration_since(previous) > Duration::from_secs(10) {
            state.last_completion = now;
        }
        previous = now;
        // Dropping a future cannot preempt a synchronous CPU call. If an entire
        // preparation pool is stuck, frames may continue to present the old room.
        let workers_stalled = state.armed && state.room_timeouts >= 3;
        if !workers_stalled && !state.expired(now) {
            let wake = state.pending_wake(now);
            drop(state);
            if let Some(wake) = wake {
                wake();
            }
            continue;
        }
        let recovery = state.recovery(now);
        let (displayed, attempted) = (state.displayed, state.attempted);
        drop(state);
        // The logging subscriber or graphics thread may itself be wedged.
        let reason = if workers_stalled {
            "three room generation deadlines expired without a successful transition"
        } else {
            "no live window presentation for 60 s"
        };
        eprintln!("Kiosk: {reason} (displayed {displayed:?}, attempted {attempted:?})");
        let Some((config, failures)) = recovery else {
            eprintln!("Kiosk: viewer did not recover after {MAX_RESTARTS} restarts");
            std::process::exit(1);
        };
        eprintln!(
            "Kiosk: reopening the viewer at seed {:?} (recovery {failures})",
            config.indoor_seed
        );
        if let Err(error) = relaunch(&config, failures) {
            eprintln!("Kiosk: could not reopen the viewer: {error}");
        }
        std::process::exit(1);
    }
}

type OpenPrimaryWindow = (With<PrimaryWindow>, Without<ClosingWindow>);

#[allow(clippy::too_many_arguments)]
fn observe(
    watch: Res<Watch>,
    playback: Option<Res<super::KioskPlayback>>,
    args: Res<BevyZeroverseConfig>,
    generation: Option<Res<IndoorGenerationStatus>>,
    windows: Query<(Entity, &Window), OpenPrimaryWindow>,
    mut occlusion: MessageReader<WindowOccluded>,
    mut lifecycle: MessageReader<AppLifecycle>,
    exit: MessageReader<AppExit>,
    mut hidden: Local<Option<Entity>>,
    mut suspended: Local<bool>,
) {
    let primary = windows.single().ok();
    for event in occlusion.read() {
        if primary.is_some_and(|(entity, _)| entity == event.window) {
            *hidden = event.occluded.then_some(event.window);
        }
    }
    if let Some(event) = lifecycle.read().last() {
        *suspended = matches!(event, AppLifecycle::WillSuspend | AppLifecycle::Suspended);
    }
    let mut state = watch.state.lock().unwrap();
    if args.is_changed() {
        state.config = args.clone();
    }
    state.arm(
        automated(&args)
            // An acquisition miss can precede a hang in the event loop.
            // Only actual OS window/lifecycle events suspend recovery.
            && !*suspended
            && exit.is_empty()
            && primary.is_some_and(|(id, window)| {
                // The kiosk reconciles potentially stale events with AppKit.
                // Non-grid launchers only have the window events.
                let covered = playback.as_ref().map_or(*hidden == Some(id), |p| p.hidden);
                !covered && window.visible && window.physical_width() > 0 && window.physical_height() > 0
            }),
        Instant::now(),
    );
    if let Some(status) = generation {
        state.attempted = if status.consecutive_timeouts >= 3 {
            status.skipped_seed.or(status.attempted_seed)
        } else {
            status.attempted_seed
        };
        state.room_timeouts = status.consecutive_timeouts;
    }
}

fn relaunch(config: &BevyZeroverseConfig, failures: u8) -> std::io::Result<()> {
    // The installed binary can be replaced while a kiosk is running. On Linux
    // execute the kernel's reference to this image even after its path is unlinked.
    #[cfg(target_os = "linux")]
    let mut command = Command::new("/proc/self/exe");
    #[cfg(not(target_os = "linux"))]
    let mut command = Command::new(std::env::current_exe()?);
    command
        .args(std::env::args_os().skip(1))
        .env(RECOVERY_ENV, serde_json::to_string(&(config, failures))?);
    #[cfg(unix)]
    {
        // Retain the PID, terminal and ordinary close/signal behavior.
        Err(std::os::unix::process::CommandExt::exec(&mut command))
    }
    #[cfg(not(unix))]
    {
        command.spawn()?;
        std::process::exit(0);
    }
}

#[cfg(test)]
mod tests;
