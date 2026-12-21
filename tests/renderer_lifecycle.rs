//! One process owns the channels and renderer across these operations.
#![cfg(not(target_arch = "wasm32"))]
use bevy_zeroverse::{
    app::BevyZeroverseConfig,
    headless,
    io::channels::{self, AppFrameRequest},
};
use std::time::Duration;

#[test]
fn invalid_render_settings_do_not_launch_a_renderer() {
    let config = BevyZeroverseConfig {
        ssaa_factor: 5,
        ..Default::default()
    };
    assert!(headless::try_create_app(None, config.clone(), false).is_err());
    let error = headless::start_background_app(Some(config), Duration::from_secs(1)).unwrap_err();
    assert!(error.to_string().contains("ssaa_factor"));
}

#[test]
#[ignore = "native GPU: verify renderer startup, request validation, shutdown and late requests"]
fn a_stopped_renderer_cannot_leave_capture_clients_waiting() {
    headless::setup_globals(Some(env!("CARGO_MANIFEST_DIR").into()));
    let config = BevyZeroverseConfig {
        headless: true,
        editor: false,
        image_copiers: true,
        width: 128.,
        height: 128.,
        num_cameras: 1,
        playback_steps: 1,
        scene_type: bevy_zeroverse::scene::ZeroverseSceneType::Object,
        render_modes: vec![bevy_zeroverse::render::RenderMode::Color],
        ..Default::default()
    };
    let timeout = Duration::from_secs(60);
    let invalid = BevyZeroverseConfig {
        playback_steps: 3,
        playback_step: 0.75,
        ..config.clone()
    };
    let error = headless::start_background_app(Some(invalid), timeout).unwrap_err();
    assert!(error.to_string().contains("playback_step"));
    let original = headless::BackgroundRenderer::start(Some(config.clone()), timeout).unwrap();
    assert!(headless::start_background_app(Some(config.clone()), timeout).is_err());
    let request = AppFrameRequest {
        indoor_seed: Some(70),
        ..Default::default()
    };
    let error = channels::request_sample(request, timeout).err().unwrap();
    assert!(error.to_string().contains("procedural_indoor"), "{error}");
    assert!(!headless::renderer_stopped());
    assert!(matches!(
        channels::request_sample(AppFrameRequest::default(), Duration::ZERO),
        Err(channels::RequestError::Timeout { .. })
    ));
    headless::shutdown_app().unwrap();
    assert!(headless::renderer_stopped());

    // The previous capture may have been queued, rendering or in readback.
    // No part of that session may leak into a new one with another resolution.
    let next = BevyZeroverseConfig {
        width: 96.,
        height: 64.,
        ..config
    };
    headless::start_background_app(Some(next), timeout).unwrap();
    // Closing a stale owner cannot stop the replacement thread.
    original.close().unwrap();
    let (sample, _) = channels::request_sample(AppFrameRequest::default(), timeout).unwrap();
    headless::shutdown_app().unwrap();
    assert_eq!(sample.views.len(), 1);
    assert_eq!(sample.views[0].color.len(), 96 * 64 * 16);
    let error = channels::request_sample(AppFrameRequest::default(), timeout)
        .err()
        .unwrap();
    assert!(error.to_string().contains("renderer stopped"), "{error}");
}

#[cfg(panic = "unwind")]
#[test]
fn native_builder_discards_the_partial_app_and_returns_plugin_diagnostics() {
    // Fail before adapter selection so this also exercises the error boundary
    // on CPU-only CI. Bevy rejects a second copy of a unique default plugin.
    let mut app = bevy::prelude::App::new();
    app.add_plugins(bevy::app::TaskPoolPlugin::default());
    let config = BevyZeroverseConfig {
        headless: true,
        ..Default::default()
    };
    let Err(error) = headless::try_create_app(Some(app), config, false) else {
        panic!("a duplicate plugin cannot initialize");
    };
    assert!(error.contains("Renderer initialization failed"), "{error}");
    assert!(error.contains("TaskPoolPlugin"), "{error}");
}
