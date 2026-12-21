use super::*;

#[test]
fn only_a_confirmed_device_loss_in_a_live_kiosk_can_reopen_after_exit() {
    for (kind, armed, closing, failures, restart) in [
        (ErrorType::DeviceLost, true, false, 0, true),
        (ErrorType::DeviceLost, false, false, 0, false),
        (ErrorType::DeviceLost, true, true, 0, false),
        (ErrorType::DeviceLost, true, false, MAX_RESTARTS, false),
        (ErrorType::Validation, true, false, 0, false),
        (ErrorType::OutOfMemory, true, false, 0, false),
        (ErrorType::Internal, true, false, 0, false),
    ] {
        let now = Instant::now();
        let state = Arc::new(Mutex::new(State::new(
            BevyZeroverseConfig::kiosk_preset(),
            failures,
            now,
        )));
        state.lock().unwrap().arm(armed, now);
        let mut app = App::new();
        app.insert_resource(Watch {
            state: state.clone(),
            _lifetime: mpsc::channel().0,
        });
        if closing {
            app.world_mut().write_message(AppExit::Success);
        }
        let policy = render_error(
            &RenderError {
                ty: kind,
                description: String::new(),
                source: None,
            },
            app.world_mut(),
            &mut World::new(),
        );
        assert!(matches!(policy, RenderErrorPolicy::StopRendering));
        let exit = app.should_exit().unwrap();
        assert!(exit.is_error());
        let state = state.lock().unwrap();
        assert_eq!(state.after_exit(&exit, now).is_some(), restart);
        assert!(state.after_exit(&AppExit::Success, now).is_none());
    }
}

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
    let mut frame = super::super::frame::Presentation {
        full_grid: true,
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

#[cfg(all(feature = "viewer", target_os = "linux"))]
#[test]
#[ignore = "requires its own X11 connection and wgpu adapter"]
fn losing_the_live_window_device_returns_an_error_and_requests_one_recovery() {
    use bevy::render::{renderer::RenderDevice, Render, RenderSystems};

    let mut config = super::super::parse_cli(["viewer", "--kiosk", "--indoor-seed", "70"]).unwrap();
    config.fullscreen = false;
    config.width = 320.;
    config.height = 200.;
    config.ssaa_factor = 1;
    config.indoor_quality = crate::scene::procedural_indoor::IndoorQuality::Portable;
    let start = Instant::now();
    let state = Arc::new(Mutex::new(State::new(config.clone(), 0, start)));
    let mut app = crate::app::viewer_app(None, Some(config));
    // Use the real handler, without a monitor thread or a process relaunch
    // inside the test harness. Destroy only the device owned by this viewer.
    Watch {
        state: state.clone(),
        _lifetime: mpsc::channel().0,
    }
    .install(&mut app);
    let probe = state.clone();
    app.sub_app_mut(RenderApp).add_systems(
        Render,
        (move |device: Res<RenderDevice>, mut done: Local<bool>| {
            if !*done && probe.lock().unwrap().displayed.is_some() {
                *done = true;
                device.wgpu_device().destroy();
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
            }
        })
        .in_set(RenderSystems::Cleanup),
    );
    app.add_systems(Update, move |mut exit: MessageWriter<AppExit>| {
        if start.elapsed() > DEADLINE {
            exit.write(AppExit::Success);
        }
    });
    let exit = app.run();
    assert!(exit.is_error());
    let state = state.lock().unwrap();
    assert!(state.device_lost);
    assert_eq!(state.displayed, Some(70));
    let (next, attempts) = state.after_exit(&exit, Instant::now()).unwrap();
    assert_eq!(attempts, 1);
    assert_eq!(
        next.indoor_seed,
        state.attempted.or(state.displayed).map(|s| s + 1)
    );
}
