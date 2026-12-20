//! Shared window presentation receipt for browser startup and the native watchdog.
use crate::scene::procedural_indoor::layout::IndoorManifest;
use bevy::{
    prelude::*,
    render::{
        renderer::render_system, view::window::ExtractedWindow, Extract, ExtractSchedule, Render,
        RenderSystems,
    },
    window::PrimaryWindow,
};

/// Follow one render extraction, even when the main world is already preparing
/// the next frame. Bevy keeps an unwritten drawable across updates. Only
/// `ExtractedWindow::present` consumes it during `render_system`.
#[derive(Resource, Default)]
pub(super) struct Presentation {
    pub(super) acquired: Option<Entity>,
    pub(super) seed: Option<u64>,
    pub(super) full_grid: bool,
    pub(super) live: bool,
}
impl Presentation {
    pub(super) fn completed(&self, window: Entity, retained: bool) -> bool {
        self.live && self.acquired == Some(window) && !retained
    }
}

fn extract_frame(
    mut frame: ResMut<Presentation>,
    manifest: Extract<Option<Res<IndoorManifest>>>,
    playback: Extract<Option<Res<super::KioskPlayback>>>,
) {
    frame.seed = manifest.as_ref().map(|m| m.seed);
    frame.full_grid = playback.as_ref().is_some_and(|p| p.full_grid);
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

pub(super) fn install(
    render: &mut SubApp,
    mut presented: impl FnMut(&Presentation) + Send + Sync + 'static,
) {
    // A particular driver's queue callbacks may be delayed indefinitely. Observe
    // the same SDR/HDR surface Bevy actually acquired, then the return from present.
    let complete =
        move |frame: Res<Presentation>,
              windows: Query<(Entity, &ExtractedWindow), With<PrimaryWindow>>| {
            let Ok((id, window)) = windows.single() else {
                return;
            };
            if frame.completed(id, window.swap_chain_texture.is_some()) {
                presented(&frame);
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
}
