//! Interactive launch defaults. A kiosk is a starting configuration, so normal Studio
//! edits, explicit CLI flags and shared URL overrides continue to work after launch.
use super::{view_state::ViewState, BevyZeroverseConfig, PlaybackMode};
use crate::{
    camera::lens::LensSampling,
    render::anti_alias::PreviewAa,
    scene::procedural_indoor::cameras::{CameraSettings, RollDistribution},
};
#[cfg(not(target_arch = "wasm32"))]
use bevy::{
    prelude::{Camera, Local, MessageReader, Query, Window, With},
    window::{PrimaryWindow, WindowCloseRequested},
};

#[cfg(not(target_arch = "wasm32"))]
mod watchdog;

mod frame;

#[cfg(target_arch = "wasm32")]
pub(super) mod browser;

#[cfg(feature = "viewer")]
pub(super) mod kiosk;

/// Only installed in a presentation window. An occluded window has
/// no display clock. A visible room that is warming up still needs GPU work.
#[derive(bevy::prelude::Resource, Default)]
pub(crate) struct KioskPlayback {
    pub(crate) hidden: bool,
    pub(crate) warming: bool,
    /// The compositor samples every logical view, even if an independent
    /// texture consumer has requested a receipt for only a subset.
    pub(crate) full_grid: bool,
    pub(crate) fade_light_switches: bool,
    /// Seed of the last complete grid. The controls can reopen during
    /// warmup, even when the previous picture was shown in fullscreen.
    #[cfg(feature = "viewer")]
    pub(crate) studio_seed: Option<u64>,
    #[cfg(feature = "viewer")]
    last_draw: Option<kiosk::KioskFirstDraw>,
    /// An automated RGB handoff missed its first-draw deadline. Keep the
    /// last window image while Studio prepares a replacement.
    pub(crate) skip_unready: bool,
    pub(crate) resumed: bool,
    pub(crate) display_only: bool,
    retry: Option<super::display::DrawableMiss>,
    hidden_time: std::time::Duration,
}

impl KioskPlayback {
    pub(crate) fn paused(&self) -> bool {
        self.hidden || self.warming || self.retry.is_some()
    }
}

/// Scene deadlines use real time, excluding periods when the presentation
/// or browser tab was suspended. Dataset clocks are unchanged.
#[derive(bevy::ecs::system::SystemParam)]
pub(crate) struct StudioTime<'w> {
    real: bevy::prelude::Res<'w, bevy::prelude::Time<bevy::prelude::Real>>,
    playback: Option<bevy::prelude::Res<'w, KioskPlayback>>,
    #[cfg(target_arch = "wasm32")]
    tab: Option<bevy::prelude::Res<'w, browser::Visibility>>,
}
impl StudioTime<'_> {
    pub(crate) fn elapsed(&self) -> std::time::Duration {
        #[cfg(target_arch = "wasm32")]
        if self.playback.is_none() {
            if let Some(tab) = &self.tab {
                return self.real.elapsed().saturating_sub(tab.total);
            }
        }
        self.real.elapsed().saturating_sub(
            self.playback
                .as_ref()
                .map_or(std::time::Duration::ZERO, |p| p.hidden_time),
        )
    }
    pub(crate) fn delta(&self) -> std::time::Duration {
        self.real.delta()
    }
    pub(crate) fn defer_preparation(&self, recovering: bool) -> bool {
        #[cfg(target_arch = "wasm32")]
        if self.tab.as_ref().is_some_and(|tab| tab.hidden) {
            return true;
        }
        // The first grid-only redraw can itself be expensive. Let it
        // reach the window before spending the next room's time budget.
        self.playback
            .as_ref()
            .is_some_and(|p| p.hidden || (!recovering && (p.paused() || p.display_only)))
    }
    pub(crate) fn needs_replacement(&self) -> bool {
        self.playback
            .as_ref()
            .is_some_and(|p| p.skip_unready && !p.hidden)
    }
}

/// Standalone native viewer. Embedded apps retain ownership of their process.
#[cfg(not(target_arch = "wasm32"))]
pub fn run_native_viewer() -> bevy::app::AppExit {
    let cli = BevyZeroverseConfig::try_from_viewer_args(std::env::args_os())
        .unwrap_or_else(|error| error.exit());
    let start = if cli.kiosk && !cli.headless {
        let (config, failures) = watchdog::launch_config(cli);
        let watch = watchdog::Watch::start(config.clone(), failures);
        watchdog::open_window(config, failures).map(|app| watch.run(app))
    } else {
        super::try_viewer_app(None, cli).map(|mut app| app.run())
    };
    start.unwrap_or_else(|message| {
        eprintln!("{message}");
        bevy::app::AppExit::error()
    })
}

/// The primary close is terminal for the native kiosk. Withdraw its window
/// before renderer teardown, and stop offscreen grid views from drawing more
/// frames while Bevy releases the surface and finishes already submitted work.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn finish_closing_window(
    mut requests: MessageReader<WindowCloseRequested>,
    mut primary: Query<&mut Window, With<PrimaryWindow>>,
    mut cameras: Query<&mut Camera>,
    mut closing: Local<bool>,
) {
    for request in requests.read() {
        if let Ok(mut window) = primary.get_mut(request.window) {
            window.visible = false;
            *closing = true;
        }
    }
    if *closing {
        for mut camera in &mut cameras {
            camera.is_active = false;
        }
    }
}

const SCENE_SECONDS: u32 = 30;
pub(super) fn kiosk_people_density(dynamic: bool) -> f32 {
    if dynamic {
        super::dynamics::KIOSK_DYNAMIC_PEOPLE_DENSITY
    } else {
        super::default_indoor_human_density()
    }
}

pub(super) fn kiosk_playback_speed(dynamic_scene: bool) -> f32 {
    // The default human clip has 160 frames at 20 Hz. Furniture and cameras
    // follow the same eased leg, independently of the room transition timer.
    if dynamic_scene {
        1. / 8.
    } else {
        1. / SCENE_SECONDS as f32
    }
}

pub(super) fn dynamic_playback_mode(kiosk: bool) -> PlaybackMode {
    if kiosk {
        PlaybackMode::Smoothstep
    } else {
        PlaybackMode::PingPong
    }
}

/// A viewer traverses one physical room timeline per leg at its default speed.
/// Capture seeks the shared clock directly and never uses this wall-clock rate.
pub(super) fn viewer_playback_speed(config: &BevyZeroverseConfig, mode: PlaybackMode) -> f32 {
    if !config.dynamic_scene {
        return if config.kiosk {
            kiosk_playback_speed(false)
        } else {
            0.2
        };
    }
    let seconds = config
        .indoor_camera
        .as_deref()
        .and_then(|s| CameraSettings::parse(s).ok())
        .and_then(|c| c.duration_seconds)
        .or_else(|| {
            let motion = super::dynamics::human(true, config.human_motion.as_deref()).ok()??;
            // The default 160-pose take spans 7.95 s. Keep the familiar 8 s tour.
            (motion.frames != 160)
                .then(|| (motion.frames - 1) as f32 / crate::human_motion::POSE_HZ)
        })
        .unwrap_or(8.);
    1. / (seconds * if mode == PlaybackMode::Sin { 2. } else { 1. })
}

pub(super) fn apply_dynamic_playback(
    config: &mut BevyZeroverseConfig,
    inherit_mode: bool,
    inherit_speed: bool,
) {
    if config.dynamic_scene
        && !config.headless
        && config.scene_type == crate::scene::ZeroverseSceneType::ProceduralIndoor
    {
        if inherit_mode {
            config.playback_mode = dynamic_playback_mode(config.kiosk);
        }
        if inherit_speed {
            config.playback_speed = viewer_playback_speed(config, config.playback_mode);
        }
    }
}

pub(super) fn default_view(kiosk: bool) -> ViewState {
    ViewState {
        viewport_only: kiosk,
        fade_light_switches: kiosk,
        ..Default::default()
    }
}

fn kiosk_camera() -> CameraSettings {
    CameraSettings {
        path_length_min: 2.,
        long_path_fraction: 1.,
        roll: RollDistribution {
            max_degrees: 10.,
            spread: 1.,
            wide_probability: 0.,
        },
        lenses: Some(LensSampling {
            circular_probability: 0.,
            ..Default::default()
        }),
        ..Default::default()
    }
}

pub(super) fn kiosk_defaults(
    mut config: BevyZeroverseConfig,
    is_default: impl Fn(&str) -> bool,
) -> BevyZeroverseConfig {
    macro_rules! set {
        ($field:ident, $value:expr) => {
            if is_default(stringify!($field)) {
                config.$field = $value;
            }
        };
    }
    config.kiosk = true;
    set!(
        dynamic_scene,
        config.scene_type == crate::scene::ZeroverseSceneType::ProceduralIndoor
    );
    set!(num_cameras, 1);
    set!(
        indoor_human_density,
        kiosk_people_density(config.dynamic_scene)
    );
    set!(camera_grid, true);
    set!(hdr, true);
    set!(preview_aa, PreviewAa::Taa);
    set!(fullscreen, true);
    set!(regenerate_ms, SCENE_SECONDS * 1000);
    set!(playback_mode, PlaybackMode::Smoothstep);
    set!(playback_speed, kiosk_playback_speed(config.dynamic_scene));
    set!(
        viewer_state,
        Some(serde_json::to_string(&default_view(true)).expect("serializable kiosk view"))
    );
    set!(
        indoor_camera,
        Some(serde_json::to_string(&kiosk_camera()).expect("serializable kiosk camera policy"))
    );
    config
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn parse_cli<I, T>(args: I) -> Result<BevyZeroverseConfig, clap::Error>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    use clap::{parser::ValueSource, CommandFactory, FromArgMatches};
    let matches = BevyZeroverseConfig::command().try_get_matches_from(args)?;
    let mut config = BevyZeroverseConfig::from_arg_matches(&matches)?;
    // A windowless indoor run has no editor camera. Give it one capture view by default.
    if config.headless
        && config.scene_type == crate::scene::ZeroverseSceneType::ProceduralIndoor
        && matches.value_source("num_cameras") == Some(ValueSource::DefaultValue)
    {
        config.num_cameras = 1;
    }
    let mut config = if config.kiosk {
        kiosk_defaults(config, |key| {
            matches.value_source(key) != Some(ValueSource::CommandLine)
        })
    } else {
        super::studio_lens_defaults(config)
    };
    apply_dynamic_playback(
        &mut config,
        matches.value_source("playback_mode") != Some(ValueSource::CommandLine),
        matches.value_source("playback_speed") != Some(ValueSource::CommandLine),
    );
    Ok(config)
}

#[cfg(test)]
mod tests;
