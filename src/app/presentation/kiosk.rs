//! Hold the last complete room during warmup. The last displayed tiles
//! stay available even in fullscreen so F1 can immediately redraw Studio
//! while the new cameras render into separate targets.
use super::KioskPlayback;
use crate::{
    app::{
        camera_grid::GridImage, display::DisplayStatus, editor::model::EditorState,
        BevyZeroverseConfig, EditorCameraSetup, MaterialGridCameraMarker,
    },
    render::RenderMode,
    scene::{
        capture_ready::{self, SceneCaptureState},
        ZeroverseSceneRoot, ZeroverseSceneType,
    },
};
#[cfg(not(target_arch = "wasm32"))]
use bevy::{
    core_pipeline::{
        blit::{BlitPipeline, BlitPipelineKey},
        schedule::{Core3d, Core3dSystems},
    },
    render::renderer::{PendingCommandBuffers, RenderQueue},
    winit::{UpdateMode, WinitSettings},
};
use bevy::{
    prelude::*,
    render::{
        render_resource::{PipelineCache, SpecializedRenderPipelines, TextureFormat},
        Extract, ExtractSchedule, RenderApp,
    },
    ui_render::{
        ui_material::UiMaterialKey, UiAntiAlias, UiMaterialPipeline, UiPipeline, UiPipelineKey,
    },
    window::{AppLifecycle, ClosingWindow, PrimaryWindow, WindowOccluded},
};
use std::time::Duration;

mod draw;
mod shadows;
#[cfg(all(
    feature = "multi_threaded",
    not(any(target_arch = "wasm32", target_os = "macos"))
))]
mod warmup;

pub use draw::{KioskDrawOutcome, KioskFirstDraw};

use draw::{Decision, Handoff};

pub(crate) fn install(app: &mut App) {
    capture_ready::install_kiosk(app);
    crate::scene::procedural_indoor::motion::install_kiosk_tangents(app);
    shadows::install(app);
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        render.add_systems(ExtractSchedule, warm_grid);
        #[cfg(all(
            feature = "multi_threaded",
            not(any(target_arch = "wasm32", target_os = "macos"))
        ))]
        warmup::install(render);
        #[cfg(not(target_arch = "wasm32"))]
        render
            .add_systems(
                ExtractSchedule,
                warm_blits.run_if(bevy::ecs::schedule::common_conditions::run_once),
            )
            .add_systems(Core3d, submit_previous_views.before(Core3dSystems::Prepass));
    }
    // Browser redraws are paced by requestAnimationFrame. A second reactive
    // timer there can queue redraws while the tab or GPU is suspended.
    #[cfg(not(target_arch = "wasm32"))]
    app.add_systems(First, pace.after(visibility));
    let track = visibility.after(bevy::time::TimeSystems);
    #[cfg(target_arch = "wasm32")]
    let track = track.after(super::browser::update);
    app.init_resource::<KioskPlayback>()
        .add_systems(First, track)
        .add_systems(
            PostUpdate,
            (
                present.before(crate::app::camera_grid::GridSetup),
                reset_history.after(crate::render::anti_alias::ConfigurePreviewAa),
            )
                .chain()
                .after(EditorCameraSetup)
                .before(crate::camera::gate_interactive_views)
                .before(bevy::camera::CameraUpdateSystems),
        );
}

// Bevy's upscaler blocks on the first blit for a new camera target. Queue
// both lens face and linear capture formats before a lens change can make
// that wait compete with compiling the new room's material pipelines.
#[cfg(not(target_arch = "wasm32"))]
fn warm_blits(
    cache: Res<PipelineCache>,
    pipeline: Res<BlitPipeline>,
    mut blits: ResMut<SpecializedRenderPipelines<BlitPipeline>>,
) {
    for target_format in [TextureFormat::Rgba16Float, TextureFormat::Rgba32Float] {
        blits.specialize(
            &cache,
            &pipeline,
            BlitPipelineKey {
                target_format,
                blend_state: None,
                samples: 1,
                source_space: None,
            },
        );
    }
}

// An inactive UI camera doesn't queue its materials. Compile the two grid
// pipelines while the room is loading so the first optical frame can be
// presented without an empty background or an extra warmup draw.
#[allow(clippy::type_complexity)]
fn warm_grid(
    playback: Extract<Res<KioskPlayback>>,
    grid: Extract<
        Query<(Has<bevy::camera::Hdr>, Option<&UiAntiAlias>), With<MaterialGridCameraMarker>>,
    >,
    cache: Res<PipelineCache>,
    background: Res<UiPipeline>,
    material: Res<UiMaterialPipeline<GridImage>>,
    mut backgrounds: ResMut<SpecializedRenderPipelines<UiPipeline>>,
    mut images: ResMut<SpecializedRenderPipelines<UiMaterialPipeline<GridImage>>>,
) {
    if !playback.warming {
        return;
    }
    let Ok((hdr, aa)) = grid.single() else { return };
    // The grid uses the default linear compositor. Bevy normalizes both
    // BGRA and RGBA sRGB window targets to RGBA for its main pass.
    let target_format = if hdr {
        TextureFormat::Rgba16Float
    } else {
        TextureFormat::Rgba8UnormSrgb
    };
    backgrounds.specialize(
        &cache,
        &background,
        UiPipelineKey {
            target_format,
            anti_alias: !matches!(aa, Some(UiAntiAlias::Off)),
        },
    );
    images.specialize(
        &cache,
        &material,
        UiMaterialKey {
            target_format,
            bind_group_data: (),
        },
    );
}

// Each local shadow and lens face gets a separate Core3d schedule. Keeping
// all their encoders until the end of a dense frame permanently grows wgpu's
// pool. Submit finished schedules in order on the same queue, without waiting
// for a fence. A small frame still uses Bevy's ordinary end-of-graph submit.
#[cfg(not(target_arch = "wasm32"))]
const VIEW_BATCH: usize = 32;

#[cfg(not(target_arch = "wasm32"))]
fn submit_previous_views(mut pending: ResMut<PendingCommandBuffers>, queue: Res<RenderQueue>) {
    if pending.len() >= VIEW_BATCH {
        queue.submit(pending.finish());
    }
}

// Bevy consumes reset at extraction, even when the driver cannot draw yet.
// Also discard history after an occluded view has returned its textures.
fn reset_history(
    playback: Res<KioskPlayback>,
    mut views: Query<
        &mut bevy::anti_alias::taa::TemporalAntiAliasing,
        With<crate::camera::ZeroverseCamera>,
    >,
) {
    if playback.warming || playback.resumed || playback.display_only {
        for mut view in &mut views {
            view.reset = true;
        }
    }
}

#[derive(Default)]
struct Activity {
    occluded: Option<Entity>,
    suspended: bool,
}

type OpenPrimary = (With<PrimaryWindow>, Without<ClosingWindow>);

// Winit reports occlusion changes as events. A lost restore event would
// otherwise leave both the camera and the watchdog off indefinitely. Read
// the state Winit and Metal use, only while covered or after a missed frame.
#[cfg(target_os = "macos")]
fn appkit_occluded(handle: &bevy::window::RawHandleWrapper) -> Option<bool> {
    use objc2_app_kit::{NSApplication, NSWindowOcclusionState};
    use objc2_foundation::MainThreadMarker;

    let wgpu::rwh::RawWindowHandle::AppKit(raw) = handle.get_window_handle() else {
        return None;
    };
    let app = NSApplication::sharedApplication(MainThreadMarker::new()?);
    // Winit exports the window's content view. Compare identities without
    // dereferencing the raw pointer or assuming the primary has focus.
    for window in &*app.windows() {
        if window.contentView().is_some_and(|view| {
            std::ptr::from_ref(&*view).cast() == raw.ns_view.as_ptr().cast_const()
        }) {
            return Some(
                !window
                    .occlusionState()
                    .contains(NSWindowOcclusionState::Visible),
            );
        }
    }
    None
}

#[cfg_attr(
    any(target_os = "macos", target_arch = "wasm32"),
    allow(clippy::too_many_arguments)
)]
fn visibility(
    windows: Query<(Entity, &Window), OpenPrimary>,
    display: Option<Res<DisplayStatus>>,
    mut occlusion: MessageReader<WindowOccluded>,
    mut lifecycle: MessageReader<AppLifecycle>,
    mut activity: Local<Activity>,
    mut playback: ResMut<KioskPlayback>,
    time: Res<Time<Real>>,
    #[cfg(target_arch = "wasm32")] tab: Res<super::browser::Visibility>,
    #[cfg(target_os = "macos")] _main: bevy::ecs::system::NonSendMarker,
    #[cfg(target_os = "macos")] handles: Query<&bevy::window::RawHandleWrapper, OpenPrimary>,
) {
    let primary = windows.single().ok();
    for event in occlusion.read() {
        if primary.is_some_and(|(e, _)| event.window == e) {
            activity.occluded = event.occluded.then_some(event.window);
        }
    }
    if let Some(event) = lifecycle.read().last() {
        activity.suspended = matches!(event, AppLifecycle::WillSuspend | AppLifecycle::Suspended);
    }
    let was_hidden = playback.hidden || playback.retry.is_some();
    playback.retry = display.and_then(|s| s.take_miss());
    #[cfg(target_os = "macos")]
    if !activity.suspended && (activity.occluded.is_some() || playback.retry.is_some()) {
        if let Some((id, _)) = primary {
            if let Some(covered) = handles.get(id).ok().and_then(appkit_occluded) {
                activity.occluded = covered.then_some(id);
            }
        }
    }
    // Only an OS-hidden window suspends deadlines. Failed acquisitions
    // and retries can alternate forever on a visible window.
    let hidden_delta = if playback.hidden {
        time.delta()
    } else {
        Duration::ZERO
    };
    // A whole background interval can pass between two visible updates.
    // The DOM clock also accounts for partial frames on either edge.
    #[cfg(target_arch = "wasm32")]
    let (hidden_delta, was_hidden) = {
        activity.occluded = primary.and_then(|(id, _)| tab.hidden.then_some(id));
        let delta = if tab.was_hidden {
            tab.delta
        } else {
            hidden_delta.max(tab.delta)
        };
        (delta, was_hidden || !tab.delta.is_zero())
    };
    playback.hidden_time += hidden_delta;
    playback.hidden = activity.suspended
        || primary.is_some_and(|(entity, window)| {
            !window.visible
                || window.physical_width() == 0
                || window.physical_height() == 0
                || activity.occluded == Some(entity)
        });
    playback.resumed = was_hidden && !playback.hidden && playback.retry.is_none();
}

#[cfg(not(target_arch = "wasm32"))]
fn pace(
    roots: Query<(), With<ZeroverseSceneRoot>>,
    playback: Res<KioskPlayback>,
    settings: Option<ResMut<WinitSettings>>,
    mut previous: Local<Option<WinitSettings>>,
) {
    if let Some(mut settings) = settings {
        // Losing keyboard focus alone does not make a display invisible.
        let wait = if playback.hidden || playback.retry.is_some() {
            Some(Duration::from_secs(1))
        } else if playback.warming || roots.is_empty() {
            // No swapchain backpressure while the offscreen rig warms up.
            // Leave CPU time for material and shader compilation.
            Some(Duration::from_millis(32))
        } else {
            None
        };
        if let Some(wait) = wait {
            previous.get_or_insert_with(|| settings.clone());
            let mode = UpdateMode::reactive_low_power(wait);
            if settings.focused_mode != mode || settings.unfocused_mode != mode {
                settings.focused_mode = mode;
                settings.unfocused_mode = mode;
            }
        } else if let Some(previous) = previous.take() {
            *settings = previous;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn present(
    args: Res<BevyZeroverseConfig>,
    mode: Res<RenderMode>,
    state: Res<EditorState>,
    roots: Query<Entity, With<ZeroverseSceneRoot>>,
    ready: Res<SceneCaptureState>,
    manifest: Option<Res<crate::scene::procedural_indoor::layout::IndoorManifest>>,
    time: Res<Time<Real>>,
    mut grid: Query<(Entity, &mut Camera), With<MaterialGridCameraMarker>>,
    mut playback: ResMut<KioskPlayback>,
    mut handoff: Local<Handoff>,
) {
    let now = time.elapsed().saturating_sub(playback.hidden_time);
    let root = roots.single().ok();
    let submitted = ready.submitted_grid();
    let optical = args.camera_grid
        && !args.room_schematic
        && args.num_cameras != 0
        && args.scene_type == ZeroverseSceneType::ProceduralIndoor
        && *mode == RenderMode::Color;
    playback.full_grid = optical;
    playback.fade_light_switches = state.view.fade_light_switches;
    let was_warming = playback.warming;
    // Readiness is from the previous update. A terminal failure is useful
    // only for this exact, as yet undisplayed root. A failed manual request
    // can leave a perfectly good old root on screen.
    let failed = root.is_some_and(|entity| ready.failed_grid(entity));
    let decision = if optical {
        let complete = submitted
            .filter(|(_, n)| *n == args.num_cameras)
            .map(|(entity, _)| entity);
        let (decision, event) = handoff.observe(root, complete, failed, now, &args);
        if let (Some(event), Some(room)) = (event, &manifest) {
            let draw = event.record(room.seed, &ready);
            debug!(target: "bevy_zeroverse::studio_progress", "Kiosk RGB {}",
                serde_json::to_string(&draw).unwrap_or_default());
            playback.last_draw = Some(draw);
        }
        decision
    } else {
        Decision::Show
    };
    if decision == Decision::Replace && !playback.skip_unready {
        warn!(
            seed = manifest.as_ref().map(|m| m.seed),
            ?root,
            stage = ?ready.stage(),
            checks = handoff.checks(),
            failed,
            "Kiosk first RGB draw failed or missed its deadline, skipping room"
        );
    }
    playback.skip_unready = decision == Decision::Replace;
    playback.warming = decision != Decision::Show;
    if !playback.warming {
        playback.studio_seed = manifest
            .as_ref()
            .filter(|_| optical && root.is_some())
            .map(|m| m.seed);
    }
    playback.display_only = false;
    if let Ok((entity, mut camera)) = grid.single_mut() {
        if playback.hidden || (playback.warming && state.view.viewport_only) {
            if camera.is_active {
                camera.is_active = false;
                handoff.withheld = Some(entity);
            }
        } else if handoff.withheld.take() == Some(entity) {
            camera.is_active = true;
            // The timeline is still at the pose just drawn. Sample the
            // persistent color targets once without redrawing all lens
            // faces. Opening Studio, a timeout or a changed rig always draws.
            playback.display_only = was_warming
                && !playback.warming
                && optical
                && !playback.resumed
                && !args.is_changed()
                && submitted
                    .is_some_and(|(entity, n)| Some(entity) == root && n == args.num_cameras);
        } else if playback.retry.is_some()
            && optical
            && !playback.warming
            && camera.is_active
            && !args.is_changed()
        {
            // A drawable can be unavailable before Winit reports occlusion.
            // Let the grid retry the surface using the last RGB textures.
            // Deactivating it here would suppress the retry itself.
            playback.display_only = root.is_some();
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
