//! Account for a suspended tab once per frame, on the same clock as Studio.
use bevy::{
    prelude::*,
    render::{
        error_handler::{ErrorType, RenderErrorHandler},
        RenderApp,
    },
};
use std::time::Duration;
use wasm_bindgen::prelude::*;

#[wasm_bindgen(module = "/src/app/presentation/visibility.js")]
extern "C" {
    #[wasm_bindgen(js_name = takeHiddenMillis)]
    fn take_hidden_millis() -> f64;
}

#[derive(Resource, Default)]
pub(super) struct Visibility {
    pub(super) hidden: bool,
    pub(super) was_hidden: bool,
    pub(super) delta: Duration,
    pub(super) total: Duration,
}

pub(in crate::app) fn install(app: &mut App) {
    app.init_resource::<Visibility>()
        .add_systems(First, update.after(bevy::time::TimeSystems));
}

fn notify(name: &str) {
    if let (Some(window), Ok(event)) = (web_sys::window(), web_sys::Event::new(name)) {
        let _ = window.dispatch_event(&event);
    }
}

/// Only the standalone launcher owns the page's error and retry controls.
/// Keep Bevy's terminal handling: the last successful image is stale and
/// submitting more frames on the failed device is unsafe.
pub(in crate::app) fn report_render_errors(app: &mut App) {
    app.insert_resource(RenderErrorHandler(|error, main, render| {
        notify(match error.ty {
            ErrorType::DeviceLost => "zeroverse:device-lost",
            ErrorType::OutOfMemory => "zeroverse:out-of-memory",
            _ => "zeroverse:render-error",
        });
        (RenderErrorHandler::default().0)(error, main, render)
    }));
}

/// Leave the launcher visible through the first room's CPU work and cold
/// shader compilation. Opening the editor still reveals its controls.
pub(in crate::app) fn signal_first_frame(app: &mut App, initialize_scene: bool) {
    let Some(render) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    let mut shown = false;
    super::frame::install(render, move |frame| {
        if shown || (initialize_scene && frame.full_grid && frame.seed.is_none()) {
            return;
        }
        shown = true;
        notify("zeroverse:first-frame");
    });
}

pub(super) fn update(mut tab: ResMut<Visibility>, time: Res<Time<Real>>) {
    tab.was_hidden = tab.hidden;
    tab.hidden = web_sys::window()
        .and_then(|w| w.document())
        .is_some_and(|doc| doc.hidden());
    // The DOM timestamp and Bevy's frame start can differ slightly. Never
    // charge the frame more than its duration or move Studio time backwards.
    let delta = Duration::from_secs_f64(take_hidden_millis() * 0.001).min(time.delta());
    tab.delta = delta;
    tab.total += delta;
}
