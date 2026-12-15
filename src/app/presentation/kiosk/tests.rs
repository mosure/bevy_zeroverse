use super::*;

#[test]
#[ignore = "requires a wgpu adapter, including software Vulkan"]
fn submitted_views_and_the_last_small_batch_keep_their_command_order() {
    use bevy::{
        ecs::system::RunSystemOnce,
        tasks::{ComputeTaskPool, TaskPool},
    };
    use wgpu::{util::DeviceExt, BufferUsages as Usage};
    ComputeTaskPool::get_or_init(TaskPool::default);
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&default())).unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&default())).unwrap();
    let mut world = World::new();
    world.insert_resource(RenderQueue::new(queue));
    world.init_resource::<PendingCommandBuffers>();
    // Each finished view replaces the preceding result. The last short
    // batch reads it back like the grid sampling the completed lens.
    let values = (1..=VIEW_BATCH as u32).collect::<Vec<_>>();
    let source = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&values),
        usage: Usage::COPY_SRC,
    });
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage,
            mapped_at_creation: false,
        })
    };
    let result = buffer(Usage::COPY_SRC | Usage::COPY_DST);
    let read = buffer(Usage::MAP_READ | Usage::COPY_DST);
    for i in 0..=VIEW_BATCH {
        let mut encoder = device.create_command_encoder(&default());
        if i == VIEW_BATCH {
            encoder.copy_buffer_to_buffer(&result, 0, &read, 0, 4);
        } else {
            encoder.copy_buffer_to_buffer(&source, i as u64 * 4, &result, 0, 4);
        }
        world
            .resource_mut::<PendingCommandBuffers>()
            .push_encoder(encoder, "view");
        world.run_system_once(submit_previous_views).unwrap();
        assert_eq!(
            world.resource::<PendingCommandBuffers>().len(),
            (i + 1) % VIEW_BATCH
        );
    }
    let mut tail = world.remove_resource::<PendingCommandBuffers>().unwrap();
    world.resource::<RenderQueue>().submit(tail.finish());
    let (tx, rx) = std::sync::mpsc::channel();
    read.slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    assert_eq!(
        &*read.slice(..).get_mapped_range().unwrap(),
        &(VIEW_BATCH as u32).to_ne_bytes()
    );
}

#[test]
fn automated_handoff_skips_an_incomplete_room_even_if_a_late_receipt_arrives() {
    let mut world = World::new();
    let a = world.spawn_empty().id();
    let b = world.spawn_empty().id();
    let mut config = super::super::parse_cli(["viewer", "--kiosk"]).unwrap();
    let mut gate = Handoff::default();
    let now = Duration::from_secs(63);
    assert_eq!(gate.decide(None, None, now, &config), Decision::Show);
    assert_eq!(gate.decide(Some(a), None, now, &config), Decision::Hold);
    assert_eq!(
        gate.decide(Some(a), None, now + MAX_HOLD, &config),
        Decision::Hold
    );
    let now = now + MAX_HOLD;
    assert_eq!(gate.decide(Some(a), Some(a), now, &config), Decision::Show);
    // The same seed can be reissued. A late callback is for the old entity.
    assert_eq!(gate.decide(Some(b), Some(a), now, &config), Decision::Hold);
    let deadline = now + MAX_HOLD;
    assert_eq!(
        gate.decide(Some(b), None, deadline - Duration::from_millis(1), &config),
        Decision::Hold
    );
    assert_eq!(
        gate.decide(Some(b), None, deadline, &config),
        Decision::Replace
    );
    assert_eq!(
        gate.decide(Some(b), Some(b), deadline, &config),
        Decision::Replace
    );
    assert_eq!(gate.displayed, Some(a));
    let c = world.spawn_empty().id();
    assert_eq!(
        gate.decide(Some(c), Some(b), deadline, &config),
        Decision::Hold
    );
    assert_eq!(
        gate.decide(Some(c), Some(c), deadline, &config),
        Decision::Show
    );
    // Manual mode keeps the user-selected seed.
    config.regenerate_ms = 0;
    assert_eq!(
        gate.decide(Some(b), None, deadline, &config),
        Decision::Hold
    );
    assert_eq!(
        gate.decide(Some(b), None, deadline + MAX_HOLD, &config),
        Decision::Show
    );
}

#[test]
fn kiosk_and_explicit_texture_consumers_share_one_readiness_plugin() {
    let mut app = App::new();
    install(&mut app);
    app.add_plugins(capture_ready::SceneCaptureReadyPlugin);
    assert!(app.world().contains_resource::<SceneCaptureState>());
    app.finish();
}

#[test]
fn history_resets_while_cold_and_once_after_an_occluded_window_resumes() {
    use bevy::anti_alias::taa::TemporalAntiAliasing;
    let mut app = App::new();
    app.init_resource::<KioskPlayback>()
        .add_systems(Update, reset_history);
    let id = app
        .world_mut()
        .spawn((
            crate::camera::ZeroverseCamera::default(),
            TemporalAntiAliasing::default(),
        ))
        .id();
    let mut sample = |warming, hidden: bool| {
        let mut state = app.world_mut().resource_mut::<KioskPlayback>();
        state.resumed = state.hidden && !hidden;
        state.hidden = hidden;
        state.warming = warming;
        app.world_mut()
            .get_mut::<TemporalAntiAliasing>(id)
            .unwrap()
            .reset = false;
        app.update();
        app.world().get::<TemporalAntiAliasing>(id).unwrap().reset
    };
    for _ in 0..4 {
        assert!(sample(true, false));
    }
    assert!(!sample(false, false));
    assert!(!sample(false, true));
    assert!(!sample(false, true));
    assert!(sample(false, false));
    assert!(!sample(false, false));
}

fn tick(app: &mut App, seconds: u64) {
    app.world_mut()
        .resource_mut::<Time<Real>>()
        .advance_by(Duration::from_secs(seconds));
    app.update();
}

#[test]
fn occlusion_pauses_deadlines_and_restore_preserves_the_callers_window_policy() {
    let mut app = App::new();
    let mut settings = WinitSettings::desktop_app();
    settings.unfocused_mode = UpdateMode::reactive(Duration::from_secs(9));
    app.insert_resource(settings.clone())
        .init_resource::<Time<Real>>()
        .init_resource::<KioskPlayback>()
        .add_message::<WindowOccluded>()
        .add_message::<AppLifecycle>()
        .add_systems(First, (visibility, pace).chain());
    let primary = app
        .world_mut()
        .spawn((
            PrimaryWindow,
            Window {
                focused: false,
                ..default()
            },
        ))
        .id();
    let other = app.world_mut().spawn(Window::default()).id();
    let report = |app: &mut App, window, occluded| {
        app.world_mut()
            .write_message(WindowOccluded { window, occluded });
    };
    report(&mut app, other, true);
    tick(&mut app, 1);
    assert_ne!(
        app.world().resource::<WinitSettings>().focused_mode,
        settings.focused_mode
    );
    app.world_mut().spawn(ZeroverseSceneRoot);
    assert!(!app.world().resource::<KioskPlayback>().paused());
    report(&mut app, primary, true);
    tick(&mut app, 1);
    assert!(app.world().resource::<KioskPlayback>().hidden);
    assert_ne!(
        app.world().resource::<WinitSettings>().focused_mode,
        settings.focused_mode
    );
    app.world_mut().write_message(AppLifecycle::Suspended);
    tick(&mut app, 75);
    report(&mut app, primary, false);
    tick(&mut app, 2);
    assert!(app.world().resource::<KioskPlayback>().hidden);
    app.world_mut().write_message(AppLifecycle::Running);
    tick(&mut app, 5);
    let clock = app.world().resource::<KioskPlayback>();
    assert_eq!(clock.hidden_time, Duration::from_secs(82));
    assert!(!clock.paused());
    assert!(clock.resumed);
    let restored = app.world().resource::<WinitSettings>();
    assert_eq!(restored.focused_mode, settings.focused_mode);
    assert_eq!(restored.unfocused_mode, settings.unfocused_mode);
    tick(&mut app, 1);
    assert!(!app.world().resource::<KioskPlayback>().resumed);
    let mut time = bevy::ecs::system::SystemState::<crate::app::StudioTime>::new(app.world_mut());
    assert_eq!(
        time.get(app.world()).unwrap().elapsed(),
        Duration::from_secs(3)
    );
}

#[test]
fn opening_the_controls_while_waiting_immediately_restores_only_our_camera() {
    let mut app = App::new();
    let args = super::super::parse_cli(["viewer", "--kiosk"]).unwrap();
    app.insert_resource(EditorState::new(&args))
        .insert_resource(args)
        .insert_resource(RenderMode::Color)
        .init_resource::<Time<Real>>()
        .init_resource::<KioskPlayback>()
        .init_resource::<SceneCaptureState>()
        .add_systems(PostUpdate, present);
    let grid = app
        .world_mut()
        .spawn((Camera::default(), MaterialGridCameraMarker))
        .id();
    let optical = app.world_mut().spawn(Camera::default()).id();
    app.world_mut().spawn(ZeroverseSceneRoot);
    tick(&mut app, 1);
    assert!(!app.world().get::<Camera>(grid).unwrap().is_active);
    assert!(app.world().get::<Camera>(optical).unwrap().is_active);
    assert!(app.world().resource::<KioskPlayback>().paused());
    app.world_mut()
        .resource_mut::<EditorState>()
        .view
        .viewport_only = false;
    tick(&mut app, 1);
    assert!(app.world().get::<Camera>(grid).unwrap().is_active);
    assert!(!app.world().resource::<KioskPlayback>().paused());
    app.world_mut().get_mut::<Camera>(grid).unwrap().is_active = false;
    tick(&mut app, 1);
    assert!(!app.world().get::<Camera>(grid).unwrap().is_active);
}
