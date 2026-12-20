use std::{
    env,
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::Duration,
};

use crate::{
    app::{viewer_app, BevyZeroverseConfig},
    io::channels,
    sample::{configure_sampler, SamplerState},
};
use bevy::prelude::*;

#[cfg(not(target_arch = "wasm32"))]
mod preflight;

static EXIT_REQUESTED: AtomicBool = AtomicBool::new(false);
mod runner;
pub use runner::{
    renderer_stopped, request_exit, run_app_on_current_thread, setup_and_run_app, shutdown_app,
    start_background_app, BackgroundRenderer, ForegroundRenderer,
};

fn signaled_runner(app: App, runner: runner::Runner) -> AppExit {
    // Locals drop in reverse declaration order, including on early return
    // and unwind. Retire both worlds and the final frame before the device
    // and instance, then let Runner publish STOPPED. Otherwise an arbitrary
    // ECS resource (e.g. a recycled copier) can own the last driver reference.
    let _graphics;
    let mut app = app;
    app.finish();
    _graphics = app.get_sub_app(bevy::render::RenderApp).map(|render| {
        use bevy::render::renderer::{RenderDevice, RenderInstance};
        let world = render.world();
        (
            world.get_resource::<RenderDevice>().cloned(),
            world.get_resource::<RenderInstance>().cloned(),
        )
    });
    app.cleanup();

    // Only advertise readiness after the schedules have actually run.
    for _ in 0..4 {
        if EXIT_REQUESTED.load(Ordering::Acquire) {
            return AppExit::Success;
        }
        app.update();
        if let Some(exit) = app.should_exit() {
            return exit;
        }
    }
    if EXIT_REQUESTED.load(Ordering::Acquire) {
        return AppExit::Success;
    }
    runner.ready();

    #[cfg(not(target_arch = "wasm32"))]
    let mut preflight = preflight::Preflight::default();
    let mut sequence = 0u64;

    loop {
        if EXIT_REQUESTED.load(Ordering::Acquire) {
            return AppExit::Success;
        }

        #[cfg(not(target_arch = "wasm32"))]
        let timeout = preflight.poll_interval();
        #[cfg(target_arch = "wasm32")]
        let timeout = Duration::from_millis(50);
        let recv_result = if let Some(receiver) = channels::app_frame_receiver() {
            let receiver = receiver.lock().unwrap();
            receiver.recv_timeout(timeout)
        } else {
            thread::sleep(Duration::from_millis(50));
            continue;
        };

        match recv_result {
            Ok(mut request) => {
                let config = app.world().resource::<BevyZeroverseConfig>();
                let key = request
                    .clip_key
                    .unwrap_or(bevy_zeroverse_capture::temporal::ClipKey {
                        dataset_seed: config.indoor_seed.unwrap_or_default(),
                        sequence,
                    });
                let mut state = match SamplerState::for_sample(
                    config,
                    request.rgb_artifact_eligible_cameras_by_timestep.take(),
                    key,
                ) {
                    Ok(s) => s,
                    Err(error) => {
                        channels::report_capture_failure(error);
                        continue;
                    }
                };
                if request.indoor_seed.is_some()
                    && config.scene_type != crate::scene::ZeroverseSceneType::ProceduralIndoor
                {
                    channels::report_capture_failure(
                        "an indexed indoor capture requires the procedural_indoor scene".into(),
                    );
                    continue;
                }
                if let Some(extents) = &request.camera_extents {
                    let expected = config.num_cameras;
                    if request.indoor_seed.is_none()
                        || extents.len() != expected
                        || extents.iter().any(|e| e.validate().is_err())
                    {
                        channels::report_capture_failure("camera_extents requires an indexed room and a valid extent for every camera".into());
                        continue;
                    }
                }
                // Reject an impossible indexed bank before replacing any
                // in-flight preflight, setting the sequence or allocating images.
                if let (Some(seed), Some(device)) = (
                    request.indoor_seed,
                    app.world()
                        .get_resource::<bevy::render::renderer::RenderDevice>(),
                ) {
                    if let Err(message) = config.validate_camera_targets(
                        seed,
                        request.camera_extents.as_deref(),
                        &device.limits(),
                    ) {
                        channels::report_capture_failure(message);
                        continue;
                    }
                }
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(error) = preflight.begin_request(request.indoor_seed.is_some()) {
                    channels::report_capture_failure(error);
                    continue;
                }
                {
                    let mut prefetch = app.world_mut().resource_mut::<crate::scene::procedural_indoor::preparation::IndoorPrefetch>();
                    prefetch.depth = request.prefetch_indoor;
                    prefetch.active_camera_extents =
                        request.indoor_seed.zip(request.camera_extents.take());
                    prefetch.planned_camera_extents =
                        std::mem::take(&mut request.planned_camera_extents);
                }
                channels::take_capture_telemetry();
                if let Some(seed) = request.indoor_seed {
                    // An indexed request explicitly replaces any startup scene.
                    // Ordinary requests must consume its failure: construction
                    // can finish during the initial app updates, before demand.
                    app.world_mut()
                        .resource_mut::<crate::sample::CaptureFailure>()
                        .0 = None;
                    app.world_mut()
                        .resource_mut::<crate::sample::failure::SceneCaptureError>()
                        .0 = None;
                    crate::scene::procedural_indoor::reset_indoor_sequence(app.world_mut(), seed);
                    app.world_mut()
                        .write_message(crate::scene::RegenerateSceneEvent);
                    // Apply regeneration while the sampler is disabled. A device
                    // failure can already be reported on this update.
                    app.update();
                    if let Some(exit) = app.should_exit() {
                        return exit;
                    }
                }
                state.regenerate_scene = request.indoor_seed.is_none();
                app.insert_resource(state);
                sequence = sequence.wrapping_add(1);

                let mut capture_failed = false;
                loop {
                    if EXIT_REQUESTED.load(Ordering::Acquire) {
                        return AppExit::Success;
                    }

                    update_capture(&mut app);
                    if let Some(exit) = app.should_exit() {
                        return exit;
                    }

                    if !app.world().resource::<SamplerState>().enabled {
                        if let Some(error) = app
                            .world_mut()
                            .resource_mut::<crate::sample::CaptureFailure>()
                            .0
                            .take()
                        {
                            capture_failed = true;
                            let mut error = app
                                .world_mut()
                                .resource_mut::<crate::sample::failure::SceneCaptureError>()
                                .take_for_diagnostic(error);
                            if request.recover_scene_rejections {
                                if let crate::sample::failure::CaptureError::Rejected {
                                    rejection,
                                    retired,
                                } = &mut error
                                {
                                    match crate::scene::procedural_indoor::retire_rejected_capture(
                                        app.world_mut(),
                                        rejection.seed,
                                    ) {
                                        Ok(()) => *retired = true,
                                        Err(reason) => {
                                            error =
                                                crate::sample::failure::CaptureError::Failed(reason)
                                        }
                                    }
                                }
                            }
                            channels::report_capture_error(error);
                        }
                        break;
                    }
                }
                #[cfg(not(target_arch = "wasm32"))]
                if !capture_failed {
                    preflight.arm(app.world(), request);
                }
                #[cfg(target_arch = "wasm32")]
                let _ = capture_failed;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                #[cfg(not(target_arch = "wasm32"))]
                preflight.step(&mut app);
                if let Some(exit) = app.should_exit() {
                    return exit;
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                if EXIT_REQUESTED.load(Ordering::Acquire) {
                    return AppExit::Success;
                }
                thread::sleep(Duration::from_millis(50));
            }
        }
    }
}

/// Advance a native headless capture, servicing registered readback callbacks
/// without repeatedly extracting/rendering while its exact packets are pending.
/// Returns whether an application update ran. Interactive/Web apps update normally.
/// Callers retain their ordinary exit, failure and wall-time timeout checks.
pub fn update_capture(app: &mut App) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        crate::sample::native_readback::update(app, || EXIT_REQUESTED.load(Ordering::Acquire))
    }
    #[cfg(target_arch = "wasm32")]
    {
        app.update();
        true
    }
}

/// Advance a manually driven capture, propagating renderer shutdown before
/// another frame can enqueue commands on a failed device.
pub fn try_update_capture(app: &mut App) -> anyhow::Result<bool> {
    if let Some(exit) = app.should_exit() {
        anyhow::bail!("renderer exited: {exit:?}");
    }
    let updated = update_capture(app);
    if let Some(exit) = app.should_exit() {
        anyhow::bail!("renderer exited: {exit:?}");
    }
    Ok(updated)
}

/// Group direct point and spot shadow work in the built-in native indoor
/// capture pipeline. Embedders that install their own Core3d passes on
/// auxiliary views can remove this resource to keep per-view scheduling.
#[derive(Resource, Default)]
pub struct BatchLocalShadows;

pub fn create_app(
    app: Option<App>,
    override_args: Option<BevyZeroverseConfig>,
    set_runner: bool,
) -> App {
    install_capture(viewer_app(app, override_args), set_runner)
}

/// Build an app for manual updates or a managed foreground runner using
/// explicit settings. Invalid settings do not initialize a renderer.
pub fn try_create_app(
    app: Option<App>,
    config: BevyZeroverseConfig,
    set_runner: bool,
) -> Result<App, String> {
    if set_runner {
        config.validate_readback_config()?;
    }
    let app = crate::app::try_viewer_app(app, config)?;
    Ok(install_capture(app, set_runner))
}

fn install_capture(mut app: App, set_runner: bool) -> App {
    let args = app.world().resource::<BevyZeroverseConfig>();
    let render_modes = args.render_modes.clone();
    if cfg!(not(target_arch = "wasm32"))
        && args.headless
        && !args.editor
        && args.image_copiers
        && args.scene_type == crate::scene::ZeroverseSceneType::ProceduralIndoor
    {
        app.init_resource::<BatchLocalShadows>();
    }
    configure_sampler(
        &mut app,
        SamplerState {
            enabled: false,
            render_modes,
            ..Default::default()
        },
    );

    if set_runner {
        app.set_runner(|app| match runner::Runner::foreground(None) {
            Ok(runner) => signaled_runner(app, runner),
            Err(failure) => {
                bevy::log::error!("could not start the capture renderer: {failure}");
                AppExit::error()
            }
        });
    }

    app
}

pub fn setup_globals(asset_root: Option<String>) {
    if channels::channels_initialized() {
        return;
    }

    if let Some(asset_root) = asset_root {
        env::set_var("BEVY_ASSET_ROOT", asset_root);
    } else {
        env::set_var("BEVY_ASSET_ROOT", env::current_dir().unwrap());
    }

    channels::init_channels();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manual_capture_stops_on_the_first_fatal_frame() {
        #[derive(Resource, Default)]
        struct Frames(u32);
        let mut app = App::new();
        app.init_resource::<Frames>().add_systems(
            Update,
            |mut frames: ResMut<Frames>, mut exits: MessageWriter<AppExit>| {
                frames.0 += 1;
                exits.write(AppExit::error());
            },
        );
        assert!(try_update_capture(&mut app).is_err());
        assert!(try_update_capture(&mut app).is_err());
        assert_eq!(app.world().resource::<Frames>().0, 1);
    }
}
