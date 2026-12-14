//! Recovery for the standalone native kiosk. A heartbeat follows a rendered window frame through
//! surface acquisition and the return from presentation. An independent thread can still act if Winit or present stops.
use super::BevyZeroverseConfig;
use crate::scene::{
    procedural_indoor::{layout::IndoorManifest, IndoorGenerationStatus},
    ZeroverseSceneType,
};
use bevy::{
    prelude::*,
    render::{
        renderer::render_system, view::window::ExtractedWindow, Extract, ExtractSchedule, Render,
        RenderApp, RenderSystems,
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
        .filter(|(c, n)| automated(c) && (1..=MAX_RESTARTS).contains(n))
        .unwrap_or((cli, 0))
}

pub(super) fn open_window(config: BevyZeroverseConfig, failures: u8) -> App {
    if failures == 0 {
        return crate::app::viewer_app(None, Some(config));
    }
    // The compositor may still be resetting the connection which just stalled.
    // Reconstruct only in a fresh process: Winit event loops are process-global.
    std::thread::sleep(Duration::from_secs(1 << failures));
    match std::panic::catch_unwind(|| crate::app::viewer_app(None, Some(config.clone()))) {
        Ok(app) => app,
        Err(panic) => {
            if failures < MAX_RESTARTS {
                eprintln!("Kiosk: window initialization failed during recovery {failures}, retrying seed {:?}", config.indoor_seed);
                if let Err(error) = relaunch(&config, failures + 1) {
                    eprintln!("Kiosk: could not reopen the viewer: {error}");
                }
            }
            std::panic::resume_unwind(panic);
        }
    }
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

/// Follow one render extraction, even when the main world is already preparing
/// the next frame. Bevy keeps an unwritten drawable across updates. Only
/// `ExtractedWindow::present` consumes it during `render_system`.
#[derive(Resource, Default)]
struct Presentation {
    acquired: Option<Entity>,
    seed: Option<u64>,
    live: bool,
}
impl Presentation {
    fn completed(&self, window: Entity, retained: bool) -> bool {
        self.live && self.acquired == Some(window) && !retained
    }
}

fn extract_frame(
    mut frame: ResMut<Presentation>,
    manifest: Extract<Option<Res<IndoorManifest>>>,
    playback: Extract<Option<Res<super::KioskPlayback>>>,
) {
    frame.seed = manifest.as_ref().map(|m| m.seed);
    // A successful retry can re-present the same frozen texture. Require
    // a live update between misses before refreshing the watchdog.
    frame.live = playback.as_ref().is_none_or(|p| !p.paused() && !p.resumed);
}

fn acquired(
    windows: Query<(Entity, &ExtractedWindow), With<PrimaryWindow>>,
    mut frame: ResMut<Presentation>,
) {
    frame.acquired = windows
        .single()
        .ok()
        .and_then(|(id, w)| w.swap_chain_texture.as_ref().map(|_| id));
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

    pub(super) fn install(self, app: &mut App) {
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
        // A particular driver's queue callbacks may be delayed indefinitely. Observe
        // the same SDR/HDR surface Bevy actually acquired, then the return from present.
        let complete =
            move |frame: Res<Presentation>,
                  windows: Query<(Entity, &ExtractedWindow), With<PrimaryWindow>>| {
                let Ok((id, window)) = windows.single() else {
                    return;
                };
                if frame.completed(id, window.swap_chain_texture.is_some()) {
                    render_state
                        .lock()
                        .unwrap()
                        .presented(frame.seed, Instant::now());
                }
            };
        render
            .init_resource::<Presentation>()
            .add_systems(ExtractSchedule, extract_frame)
            .add_systems(
                Render,
                (
                    acquired.before(render_system),
                    complete.after(render_system),
                )
                    .in_set(RenderSystems::Render),
            );
        // The close handler marks the window one frame before it is removed.
        // Disarm recovery as soon as teardown starts, even if present is slow.
        app.insert_resource(self)
            .add_systems(Last, observe.after(ExitSystems));
    }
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
mod tests {
    use super::*;

    #[test]
    fn a_silent_visible_window_gets_one_wakeup_without_moving_its_render_deadline() {
        let start = Instant::now();
        let config = super::super::parse_cli(["viewer", "--kiosk"]).unwrap();
        let mut state = State::new(config, 0, start);
        state.wake = Some(Arc::new(|| {}));
        state.arm(true, start);
        assert!(state
            .pending_wake(start + WAKE_AFTER - Duration::from_millis(1))
            .is_none());
        assert!(state.pending_wake(start + WAKE_AFTER).is_some());
        assert!(state.pending_wake(start + WAKE_AFTER * 2).is_none());
        state.arm(true, start + WAKE_AFTER * 3);
        assert!(state.pending_wake(start + WAKE_AFTER * 4).is_some());
        assert!(state.expired(start + DEADLINE));
        state.arm(false, start + DEADLINE);
        assert!(state.pending_wake(start + DEADLINE * 2).is_none());
    }

    #[test]
    fn only_a_confirmed_occlusion_suspends_the_drawable_deadline() {
        use crate::app::{display::DrawableMiss, KioskPlayback};

        let config = super::super::parse_cli(["viewer", "--kiosk"]).unwrap();
        let state = Arc::new(Mutex::new(State::new(config.clone(), 0, Instant::now())));
        let mut app = App::new();
        app.add_plugins(crate::app::viewer_window_plugin(Some(Window::default())))
            .insert_resource(config)
            .init_resource::<KioskPlayback>()
            .insert_resource(Watch {
                state: state.clone(),
                _lifetime: mpsc::channel().0,
            })
            .add_systems(Last, observe);
        let start = state.lock().unwrap().last_completion;
        for reason in [DrawableMiss::Occluded, DrawableMiss::Timeout]
            .into_iter()
            .cycle()
            .take(65)
        {
            app.world_mut().resource_mut::<KioskPlayback>().retry = Some(reason);
            app.update();
            assert!(state.lock().unwrap().expired(start + DEADLINE));
        }
        let window = app
            .world_mut()
            .query_filtered::<Entity, With<PrimaryWindow>>()
            .single(app.world())
            .unwrap();
        app.world_mut().remove_resource::<KioskPlayback>();
        for occluded in [true, false] {
            app.world_mut()
                .write_message(WindowOccluded { window, occluded });
            app.update();
            assert_eq!(state.lock().unwrap().armed, !occluded);
        }
        // A recheck confirms that this primary is visible again even if
        // the OS never sends the matching WindowOccluded(false).
        app.world_mut().write_message(WindowOccluded {
            window,
            occluded: true,
        });
        app.update();
        assert!(!state.lock().unwrap().armed);
        app.init_resource::<KioskPlayback>();
        app.update();
        assert!(state.lock().unwrap().armed);
    }

    #[test]
    fn retained_drawables_and_representing_a_frozen_grid_do_not_count_as_progress() {
        let mut world = World::new();
        let window = world.spawn_empty().id();
        let other = world.spawn_empty().id();
        let mut frame = Presentation {
            acquired: None,
            seed: Some(70),
            live: true,
        };
        assert!(!frame.completed(window, false));
        frame.acquired = Some(window);
        assert!(!frame.completed(other, false));
        assert!(!frame.completed(window, true));
        frame.live = false;
        assert!(!frame.completed(window, false));
        frame.live = true;
        assert!(frame.completed(window, false));

        let now = Instant::now();
        let config = super::super::parse_cli(["viewer", "--kiosk"]).unwrap();
        let mut state = State::new(config, 1, now);
        for offset in [1, 3, 59] {
            state.presented(frame.seed, now + Duration::from_secs(offset));
        }
        assert!(!state.expired(now + DEADLINE));
        assert_eq!(state.rooms, 1);
        assert!(state.expired(now + DEADLINE * 2));
        assert_eq!(state.recovery(now + DEADLINE * 2).unwrap().1, 2);
        state.presented(Some(71), now + DEADLINE * 2);
        assert_eq!(state.rooms, 2);
        assert_eq!(state.recovery(now + DEADLINE * 2).unwrap().1, 1);
    }

    #[test]
    fn closing_only_the_primary_window_disarms_recovery_before_teardown() {
        use bevy::{app::SubApp, window::WindowCloseRequested};

        let config = super::super::parse_cli(["viewer", "--kiosk"]).unwrap();
        let state = Arc::new(Mutex::new(State::new(config.clone(), 0, Instant::now())));
        let mut app = App::new();
        app.add_plugins(crate::app::viewer_window_plugin(Some(Window::default())))
            .insert_resource(config)
            .insert_sub_app(RenderApp, SubApp::new());
        Watch {
            state: state.clone(),
            _lifetime: mpsc::channel().0,
        }
        .install(&mut app);
        let primary = app
            .world_mut()
            .query_filtered::<Entity, With<PrimaryWindow>>()
            .single(app.world())
            .unwrap();
        let auxiliary = app.world_mut().spawn(Window::default()).id();
        app.update();
        app.world_mut()
            .write_message(WindowCloseRequested { window: auxiliary });
        app.update();
        assert!(state.lock().unwrap().armed);

        app.world_mut()
            .write_message(WindowCloseRequested { window: primary });
        app.update();
        assert!(app.world().get::<ClosingWindow>(primary).is_some());
        assert!(!state.lock().unwrap().armed);
        assert!(app.should_exit().is_none());
        app.update();
        assert_eq!(app.should_exit(), Some(AppExit::Success));
        assert!(!state.lock().unwrap().armed);
    }

    #[test]
    fn suspended_display_and_clean_exit_disarm_recovery_and_resume_gets_a_full_deadline() {
        let now = Instant::now();
        let config = super::super::parse_cli(["viewer", "--kiosk"]).unwrap();
        let mut state = State::new(config, 0, now);
        assert!(!state.expired(now + DEADLINE - Duration::from_millis(1)));
        assert!(state.expired(now + DEADLINE));
        state.arm(false, now);
        let next_day = now + Duration::from_secs(86_400);
        assert!(!state.expired(next_day));
        state.arm(true, next_day);
        assert!(!state.expired(next_day));
        assert!(state.expired(next_day + DEADLINE));
    }

    #[test]
    fn recovery_skips_the_attempted_seed_and_caps_consecutive_restarts() {
        let now = Instant::now();
        let config = super::super::parse_cli(["viewer", "--kiosk", "--indoor-seed", "70"]).unwrap();
        let mut state = State::new(config, 1, now);
        state.attempted = Some(75);
        state.displayed = Some(72);
        let (next, failures) = state.recovery(now + DEADLINE).unwrap();
        assert_eq!((next.indoor_seed, failures), (Some(76), 2));
        assert_eq!(next.indoor_camera, state.config.indoor_camera);
        assert_eq!(next.regenerate_ms, state.config.regenerate_ms);
        assert!(next.hdr && next.fullscreen && next.kiosk);
        state.failures = MAX_RESTARTS;
        assert!(state.recovery(now + DEADLINE * 3).is_none());
        state.rooms = 2;
        assert_eq!(state.recovery(now + DEADLINE * 3).unwrap().1, 1);
    }
}
