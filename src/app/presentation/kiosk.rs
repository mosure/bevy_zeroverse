//! Keep the last window present while the next room warms up. Offscreen
//! cameras can reuse their attachments without exposing incomplete textures.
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
use bevy::{
    core_pipeline::schedule::{Core3d, Core3dSystems},
    prelude::*,
    render::{
        render_resource::{PipelineCache, SpecializedRenderPipelines, TextureFormat},
        renderer::{PendingCommandBuffers, RenderQueue},
        Extract, ExtractSchedule, RenderApp,
    },
    ui_render::{
        ui_material::UiMaterialKey, UiAntiAlias, UiMaterialPipeline, UiPipeline, UiPipelineKey,
    },
    window::{AppLifecycle, ClosingWindow, PrimaryWindow, WindowOccluded},
    winit::{UpdateMode, WinitSettings},
};
use std::time::Duration;

mod shadows;

// The first submitted optical draw has its own deadline after room installation.
const MAX_HOLD: Duration = Duration::from_secs(18);
// At cold start CPU lighting may still be running for an installed root.
// Later rooms normally finish their lighting in the background.
const COLD_HOLD: Duration = Duration::from_secs(45);

pub(crate) fn install(app: &mut App) {
    capture_ready::install_kiosk(app);
    shadows::install(app);
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        render.add_systems(ExtractSchedule, warm_grid);
        render.add_systems(Core3d, submit_previous_views.before(Core3dSystems::Prepass));
    }
    app.init_resource::<KioskPlayback>()
        .add_systems(
            First,
            (visibility, pace).chain().after(bevy::time::TimeSystems),
        )
        .add_systems(
            PostUpdate,
            (present, reset_history)
                .chain()
                .after(EditorCameraSetup)
                .after(crate::render::anti_alias::ConfigurePreviewAa)
                .before(crate::camera::gate_interactive_views)
                .before(bevy::camera::CameraUpdateSystems),
        );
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
const VIEW_BATCH: usize = 32;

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

#[cfg_attr(target_os = "macos", allow(clippy::too_many_arguments))]
fn visibility(
    windows: Query<(Entity, &Window), OpenPrimary>,
    display: Option<Res<DisplayStatus>>,
    mut occlusion: MessageReader<WindowOccluded>,
    mut lifecycle: MessageReader<AppLifecycle>,
    mut activity: Local<Activity>,
    mut playback: ResMut<KioskPlayback>,
    time: Res<Time<Real>>,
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
    if playback.hidden {
        // Suspend room deadlines only for an OS-hidden window. A failed
        // acquisition and its retry can alternate forever on a visible
        // window. Charging both to hidden time would stop the Studio clock.
        playback.hidden_time += time.delta();
    }
    playback.hidden = activity.suspended
        || primary.is_some_and(|(entity, window)| {
            !window.visible
                || window.physical_width() == 0
                || window.physical_height() == 0
                || activity.occluded == Some(entity)
        });
    playback.resumed = was_hidden && !playback.hidden && playback.retry.is_none();
}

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

#[derive(Default)]
struct Handoff {
    room: Option<(Entity, Duration)>,
    displayed: Option<Entity>,
    skipped: Option<Entity>,
    withheld: Option<Entity>,
}

#[derive(Debug, PartialEq, Eq)]
enum Decision {
    Hold,
    Show,
    Replace,
}

impl Handoff {
    fn decide(
        &mut self,
        root: Option<Entity>,
        ready: Option<Entity>,
        now: Duration,
        args: &BevyZeroverseConfig,
    ) -> Decision {
        let automatic = args.regenerate_ms != 0;
        let Some(root) = root else {
            self.room = None;
            return Decision::Show;
        };
        if self.displayed == Some(root) {
            return Decision::Show;
        }
        // A late draw must not briefly flash a room already being replaced.
        if automatic && self.skipped == Some(root) {
            return Decision::Replace;
        }
        if self.room.is_none_or(|(r, _)| r != root) {
            self.room = Some((root, now));
        }
        if ready != Some(root) {
            let limit = if automatic
                && args.indoor_quality.diffuse_gi()
                && self.displayed.is_none()
                && self.skipped.is_none()
            {
                COLD_HOLD
            } else {
                MAX_HOLD
            };
            if self
                .room
                .is_some_and(|(_, t)| now.saturating_sub(t) < limit)
            {
                return Decision::Hold;
            }
            if automatic {
                self.skipped = Some(root);
                return Decision::Replace;
            }
            warn!(
                ?root,
                "Kiosk RGB readiness timed out, resuming live presentation"
            );
        }
        self.displayed = Some(root);
        Decision::Show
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
        && args.scene_type == ZeroverseSceneType::ProceduralIndoor
        && *mode == RenderMode::Color
        && state.view.viewport_only;
    let was_warming = playback.warming;
    let decision = if optical {
        let complete = submitted.filter(|(_, n)| *n == args.num_cameras);
        handoff.decide(root, complete.map(|(entity, _)| entity), now, &args)
    } else {
        Decision::Show
    };
    if decision == Decision::Replace && !playback.skip_unready {
        warn!(seed = manifest.as_ref().map(|m| m.seed), ?root, stage = ?ready.stage(), "Kiosk first RGB draw missed its deadline, skipping room");
    }
    playback.skip_unready = decision == Decision::Replace;
    playback.warming = decision != Decision::Show;
    playback.display_only = false;
    if let Ok((entity, mut camera)) = grid.single_mut() {
        if playback.hidden || playback.warming {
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
                && optical
                && !playback.resumed
                && !args.is_changed()
                && submitted
                    .is_some_and(|(entity, n)| Some(entity) == root && n == args.num_cameras);
        } else if playback.retry.is_some() && optical && camera.is_active && !args.is_changed() {
            // A drawable can be unavailable before Winit reports occlusion.
            // Let the grid retry the surface using the last RGB textures.
            // Deactivating it here would suppress the retry itself.
            playback.display_only = root.is_some();
        }
    }
}

#[cfg(test)]
mod tests;
