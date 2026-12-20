//! Shared native/WebGPU scene controller built with retained Bevy Feathers widgets.
mod delta;
mod distribution_preview;
mod fields;
pub mod model;
mod navigation;
pub mod schematic;
mod search;
mod share;
pub(super) mod shell;
#[cfg(test)]
mod tests;
mod widgets;
use super::*;
use bevy::{
    feathers::{dark_theme::create_dark_theme, theme::UiTheme, FeathersPlugins},
    input_focus::InputFocus,
    text::EditableText,
};
use model::{EditorState, Page};
use serde_json::{json, Value};

const PANEL: f32 = 380.;
const INK: Color = Color::srgb(0.91, 0.94, 0.97);
const MUTED: Color = Color::srgb(0.56, 0.64, 0.71);
const ACCENT: Color = Color::srgb(0.28, 0.85, 0.74);
#[derive(Clone)]
pub enum Action {
    Set(String, Value),
    Input(String, String, bool),
    Page(Page),
    Apply,
    Next,
    Reset,
    Collapse,
    Section(String),
    /// Open a Studio group and bring its header into view.
    JumpToSection(String),
    Search(String),
    FindSetting(Page, String, String),
    /// Toggle all groups on the current page without recreating controls.
    ExpandSections,
    Play,
    Rewind,
    Debug,
    ModelSpeed,
    Loaded(u64),
}
#[derive(Resource, Default)]
pub struct Actions(pub Vec<Action>);
#[derive(Resource, Default)]
pub(super) struct EditorInputCapture {
    pub keyboard: bool,
}
pub struct EditorPlugin;
impl Plugin for EditorPlugin {
    fn build(&self, app: &mut App) {
        schematic::install(app);
        let state = EditorState::new(app.world().resource::<BevyZeroverseConfig>());
        app.insert_resource(state)
            .init_resource::<Actions>()
            .init_resource::<EditorInputCapture>()
            .add_plugins(FeathersPlugins)
            .insert_resource(studio_theme())
            .add_systems(
                Update,
                (
                    presentation_shortcut,
                    scene_loaded,
                    update.before(crate::camera::update_camera_trajectory),
                )
                    .chain(),
            )
            .add_systems(
                PostUpdate,
                shell::viewport
                    .after(crate::render::lighting::SelectPreviewLighting)
                    .after(EditorCameraSetup)
                    .after(camera_grid::GridSetup)
                    .before(crate::render::anti_alias::ConfigurePreviewAa),
            )
            .add_systems(
                PostUpdate,
                (
                    shell::fit_labels.before(bevy::ui::UiSystems::Layout),
                    // The grid decides whether to hold or publish this frame
                    // in PostUpdate. A label derived in Update can name the
                    // previous room on the first picture of the successor.
                    update_status
                        .after(camera_grid::GridSetup)
                        .before(bevy::ui::UiSystems::Content)
                        .run_if(|state: Res<EditorState>| !state.view.viewport_only),
                ),
            )
            .add_systems(PostUpdate, widgets::show_active_aa)
            .add_systems(
                PostUpdate,
                navigation::scroll_to_group.after(bevy::ui::UiSystems::Layout),
            )
            .add_systems(Last, share::synchronize)
            .init_resource::<schematic::Preview>()
            .init_resource::<schematic::Predictions>()
            .add_systems(
                PostUpdate,
                schematic::update
                    .in_set(crate::annotation::schematic::gpu::SchematicCaptureSystems),
            );
    }
}
fn presentation_shortcut(
    keys: Res<ButtonInput<KeyCode>>,
    config: Res<BevyZeroverseConfig>,
    mut state: ResMut<EditorState>,
    mut focus: ResMut<InputFocus>,
) {
    if config.keybinds && keys.just_pressed(KeyCode::F1) {
        state.view.viewport_only = !state.view.viewport_only;
        if state.view.viewport_only {
            focus.clear();
        }
    }
}
fn studio_theme() -> UiTheme {
    use bevy::feathers::tokens;
    let mut theme = create_dark_theme();
    for token in [
        tokens::BUTTON_PRIMARY_BG,
        tokens::SLIDER_BAR,
        tokens::CHECKBOX_BG_CHECKED,
        tokens::SCROLLBAR_THUMB,
    ] {
        if let Some(semantic) = theme.token_assignments.get(&token).cloned() {
            theme
                .semantic_base
                .insert(semantic, Color::srgb(0.12, 0.39, 0.36));
        }
    }
    for token in [
        tokens::BUTTON_PRIMARY_BG_HOVER,
        tokens::SLIDER_BAR_HOVER,
        tokens::CHECKBOX_BG_CHECKED_HOVER,
        tokens::SCROLLBAR_THUMB_HOVER,
    ] {
        if let Some(semantic) = theme.token_assignments.get(&token).cloned() {
            theme
                .semantic_base
                .insert(semantic, Color::srgb(0.16, 0.49, 0.44));
        }
    }
    if let Some(semantic) = theme.token_assignments.get(&tokens::FOCUS_RING).cloned() {
        theme.semantic_base.insert(semantic, ACCENT.with_alpha(0.7));
    }
    UiTheme(theme)
}
fn scene_loaded(
    mut events: MessageReader<SceneLoadedEvent>,
    manifest: Option<Res<crate::scene::procedural_indoor::layout::IndoorManifest>>,
    config: Res<BevyZeroverseConfig>,
    mut actions: ResMut<Actions>,
) {
    if !events.is_empty() {
        events.clear();
        if config.scene_type == ZeroverseSceneType::ProceduralIndoor {
            if let Some(m) = manifest {
                // A click can already be queued when the previous request
                // finishes. Apply that completion before this frame's edits
                // so it cannot overwrite the seed chosen by Next.
                actions.0.insert(0, Action::Loaded(m.seed));
            }
        }
    }
}
pub fn value(state: &EditorState, path: &str) -> Value {
    match path {
        "@custom_sensor_size" => json!(state.draft["indoor_appearance"]["sensor"]
            ["depth_of_field"]["sensor_short_edge_mm"]
            .is_array()),
        "@ceiling_mount" => json!(!state.draft["indoor_camera"]["ceiling_mount"].is_null()),
        "@capacity_receipt" => json!(state.capacity_receipt),
        "@config" => state.draft.clone(),
        "@overlap_graph" => state.draft["indoor_camera"]["multiview"]
            .get("graph")
            .cloned()
            .unwrap_or(json!("reference")),
        "@lens_x" | "@lens_y" => state.draft["indoor_camera"]["principal_point_jitter"]
            .get(usize::from(path == "@lens_y"))
            .cloned()
            .unwrap_or(json!(0.)),
        "@viewport" => json!(if state.draft["room_schematic"] == true {
            "schematic"
        } else if state.draft["camera_grid"] == true {
            "grid"
        } else {
            "editor"
        }),
        "@baseline" => serde_json::from_value::<
            crate::scene::procedural_indoor::cameras::multiview::MultiViewSettings,
        >(state.draft["indoor_camera"]["multiview"].clone())
        .ok()
        .map(|m| {
            json!(m
                .baseline()
                .unwrap_or(((m.min_reference_baseline - 0.06) / 2.30).clamp(0., 1.)))
        })
        .unwrap_or(json!(0.5)),
        "@camera_motion_percent" => json!(
            100. * state.draft["indoor_camera"]["motion_fraction"]
                .as_f64()
                .unwrap_or(1.)
        ),
        "@fisheye_probability" => model::optics(&state.draft)["lenses"]["probability"]
            .as_f64()
            .map_or(json!(0.), |x| json!(x)),
        "@lens_bias" => model::optics(&state.draft)["intrinsics"]["bias"].clone(),
        "@lens_spread" => model::optics(&state.draft)["intrinsics"]["spread"].clone(),
        "@multiview" => json!(!state.draft["indoor_camera"]["multiview"].is_null()),
        "@mixture" => json!(!state.draft["indoor_camera"]["overlap_mixture"].is_null()),
        "@handheld" => json!(!state.draft["indoor_camera"]["handheld"].is_null()),
        "@motion" => json!(state.draft["human_motion"].is_object()),
        "@indoor_motion" => json!(state.draft["indoor_motion"].is_object()),
        "@path_preset" => {
            let c = &state.draft["indoor_camera"];
            let min = c["path_length_min"].as_f64().unwrap_or(-1.);
            let max = c["path_length_max"].as_f64().unwrap_or(-1.);
            json!(if !c["handheld"].is_null() {
                "handheld"
            } else if (min - 0.5).abs() < 1e-5 && (max - 8.).abs() < 1e-5 {
                "explore"
            } else {
                "custom"
            })
        }
        "@progress" => json!(PlaybackMode::deserialize(&state.applied["playback_mode"])
            .unwrap_or_default()
            .map_progress(state.view.progress)),
        "@editor_fov" => json!(state
            .view
            .camera
            .as_ref()
            .map_or(45., |c| c.fov.to_degrees())),
        "@flow_interval" => json!(state.view.flow_interval),
        "@flow_scale" => json!(state.view.flow_scale),
        "@fade_light_switches" => json!(state.view.fade_light_switches),
        _ if path.starts_with("/indoor_camera/lenses/")
            && state.draft["indoor_camera"]["lenses"].is_null() =>
        {
            json!(crate::camera::lens::LensSampling::default())
                .pointer(path.trim_start_matches("/indoor_camera/lenses"))
                .cloned()
                .unwrap_or(Value::Null)
        }
        _ => state.draft.pointer(path).cloned().unwrap_or(Value::Null),
    }
}
fn edit(state: &mut EditorState, path: &str, mut v: Value) -> Result<bool, String> {
    use crate::scene::procedural_indoor::cameras::{
        handheld::HandheldSettings, mixture::OverlapMixture, multiview::MultiViewSettings,
    };
    let mut rebuild = false;
    state.error = None;
    let before_clock = matches!(
        path,
        "/dynamic_scene"
            | "/indoor_camera/duration_seconds"
            | "/human_motion/frames"
            | "/playback_mode"
    )
    .then(|| state.config().ok())
    .flatten();
    match path {
        "@custom_sensor_size" => {
            let enabled = v.as_bool().ok_or("Expected a checkbox value")?;
            let size = &mut state.draft["indoor_appearance"]["sensor"]["depth_of_field"]
                ["sensor_short_edge_mm"];
            if enabled != size.is_array() {
                *size = if enabled {
                    json!([24., 24.])
                } else {
                    Value::Null
                };
                rebuild = true;
            }
        }
        "@capacity_receipt" => {
            let receipt: Option<bevy_zeroverse_capture::capacity::CapacityReceipt> =
                serde_json::from_value(v).map_err(|e| e.to_string())?;
            if let Some(receipt) = &receipt {
                bevy_zeroverse_capture::capacity::validate_receipt(&receipt.plan, receipt)?;
            }
            state.capacity_receipt = receipt;
            return Ok(true);
        }
        "@viewport" => {
            let mode = v.as_str().ok_or("Expected a viewport")?;
            if !["editor", "grid", "schematic"].contains(&mode) {
                return Err("Unknown viewport".into());
            }
            state.draft["room_schematic"] = json!(mode == "schematic");
            state.draft["camera_grid"] = json!(mode == "grid");
            rebuild = true;
        }
        "@config" => {
            let config = model::validate(&v)?;
            state.draft = model::expand(&config);
            return Ok(true);
        }
        "@camera_motion_percent" => {
            let percent = v.as_f64().ok_or("Expected a percentage")?;
            if !(0.0..=100.0).contains(&percent) {
                return Err("Moving cameras must be in [0,100]%".into());
            }
            state.draft["indoor_camera"]["motion_fraction"] = json!(percent / 100.);
        }
        "@ceiling_mount" => {
            let enabled = v.as_bool().ok_or("Expected a checkbox value")?;
            state.draft["indoor_camera"]["ceiling_mount"] = if enabled {
                json!(
                    crate::scene::procedural_indoor::cameras::ceiling::CeilingCameraSettings {
                        probability: 0.5,
                        ..default()
                    }
                )
            } else {
                Value::Null
            };
            rebuild = true;
        }
        "@fisheye_probability" => {
            let probability = v.as_f64().ok_or("Expected a probability")?;
            if !(0.0..=1.0).contains(&probability) {
                return Err("Fisheye probability must be in [0,1]".into());
            }
            // Disabling the lens program preserves its advanced parameters.
            // A zero probability still takes the exact pinhole generation path.
            let optics = model::optics_mut(&mut state.draft);
            if optics["lenses"].is_null() {
                optics["lenses"] = json!(crate::camera::lens::LensSampling::default());
            }
            optics["lenses"]["probability"] = v;
        }
        "@lens_bias" | "@lens_spread" => {
            let lens = &mut model::optics_mut(&mut state.draft)["intrinsics"];
            lens[if path == "@lens_bias" {
                "bias"
            } else {
                "spread"
            }] = v;
            if let Some(object) = lens.as_object_mut() {
                object.remove("ultra_wide_probability");
            }
        }
        "@baseline" => {
            state.draft["indoor_camera"]["multiview"] = json!(MultiViewSettings::from_baseline(
                v.as_f64().ok_or("Expected a number")? as f32
            )?);
        }
        "@overlap_graph" => {
            let graph: crate::scene::procedural_indoor::cameras::multiview::OverlapGraph =
                serde_json::from_value(v).map_err(|e| e.to_string())?;
            state.draft["indoor_camera"]["multiview"]["graph"] = json!(graph);
        }
        "@lens_x" | "@lens_y" => {
            let mut values = state.draft["indoor_camera"]["principal_point_jitter"]
                .as_array()
                .cloned()
                .unwrap_or(vec![json!(0.), json!(0.)]);
            values[usize::from(path == "@lens_y")] = v;
            state.draft["indoor_camera"]["principal_point_jitter"] = json!(values);
        }
        "/dynamic_scene" => {
            let enabled = v.as_bool().ok_or("Expected true or false")?;
            if state.draft["dynamic_scene"] != v {
                if state.draft["kiosk"] == true
                    && state.draft["indoor_human_density"]
                        == json!(presentation::kiosk_people_density(!enabled))
                {
                    state.draft["indoor_human_density"] =
                        json!(presentation::kiosk_people_density(enabled));
                }
                // Switching presets changes these groups together. Preserve independent
                // appearance controls and explicit engines when enabling the dynamic preset.
                let mut appearance = state.draft["indoor_appearance"].clone();
                if enabled {
                    if appearance["sensor"]["probability"].as_f64() == Some(0.) {
                        appearance["sensor"]
                            .as_object_mut()
                            .unwrap()
                            .remove("probability");
                    }
                } else {
                    appearance["sensor"]["probability"] = json!(0.);
                }
                let config = BevyZeroverseConfig {
                    dynamic_scene: enabled,
                    indoor_appearance: Some(appearance.to_string()),
                    human_motion: (enabled && state.draft["human_motion"].is_object())
                        .then(|| state.draft["human_motion"].to_string()),
                    indoor_motion: (enabled && state.draft["indoor_motion"].is_object())
                        .then(|| state.draft["indoor_motion"].to_string()),
                    ..default()
                };
                state.draft["dynamic_scene"] = v;
                state.draft["human_motion"] = json!(config.effective_human_motion()?);
                state.draft["indoor_motion"] = json!(config.effective_indoor_motion()?);
                state.draft["indoor_appearance"] = json!(config.effective_indoor_appearance()?);
            }
            rebuild = true;
        }
        "@multiview" | "@mixture" | "@handheld" | "@motion" | "@indoor_motion" => {
            let enabled = v.as_bool().ok_or("Expected true or false")?;
            let (key, default) = match path {
                "@multiview" => ("multiview", json!(MultiViewSettings::default())),
                "@mixture" => ("overlap_mixture", json!(OverlapMixture::default())),
                "@handheld" => ("handheld", json!(HandheldSettings::default())),
                "@indoor_motion" => (
                    "indoor_motion",
                    json!(crate::app::dynamics::objects(
                        state.draft["dynamic_scene"] == true,
                        Some("{}"),
                        None
                    )?),
                ),
                _ => (
                    "human_motion",
                    json!(crate::app::dynamics::human(
                        state.draft["dynamic_scene"] == true,
                        Some(r#"{"engine":"procedural"}"#)
                    )?),
                ),
            };
            let motion_group = matches!(path, "@motion" | "@indoor_motion");
            let off = if motion_group && state.draft["dynamic_scene"] == true {
                Value::Bool(false)
            } else {
                Value::Null
            };
            let target = if motion_group {
                &mut state.draft
            } else {
                &mut state.draft["indoor_camera"]
            };
            target[key] = if enabled { default } else { off };
            if path == "@multiview" && !enabled {
                target["overlap_mixture"] = Value::Null;
            }
            rebuild = true;
        }
        "@path_preset" => {
            let camera = &mut state.draft["indoor_camera"];
            match v.as_str().unwrap_or("") {
                "handheld" => {
                    camera["path_length_min"] = json!(0.01);
                    camera["path_length_max"] = json!(0.6);
                    camera["long_path_fraction"] = json!(0.);
                    camera["handheld"] = json!(HandheldSettings::default());
                }
                "explore" => {
                    camera["path_length_min"] = json!(0.5);
                    camera["path_length_max"] = json!(8.);
                    camera["long_path_fraction"] = json!(0.8);
                    camera["handheld"] = Value::Null;
                }
                _ => {}
            }
            rebuild = true;
        }
        "@progress" => {
            state.view.progress =
                v.as_f64()
                    .filter(|t| (0.0..=1.0).contains(t))
                    .ok_or("Trajectory position must be between 0 and 1")? as f32;
            state.draft["playback_mode"] = json!("Still");
        }
        "@editor_fov" => {
            if let Some(camera) = &mut state.view.camera {
                camera.fov =
                    v.as_f64().ok_or("Expected degrees")? as f32 * std::f32::consts::PI / 180.;
            }
        }
        "@flow_interval" => {
            state.view.flow_interval = v.as_f64().ok_or("Expected interval")? as f32;
        }
        "@flow_scale" => {
            state.view.flow_scale = v.as_f64().ok_or("Expected scale")? as f32;
        }
        "@fade_light_switches" => {
            state.view.fade_light_switches = v.as_bool().ok_or("Expected a toggle")?;
        }
        _ => {
            if path.starts_with("/indoor_camera/lenses/")
                && state.draft["indoor_camera"]["lenses"].is_null()
            {
                state.draft["indoor_camera"]["lenses"] = json!(crate::camera::lens::LensSampling {
                    probability: 0.,
                    ..default()
                });
            }
            // Sliders emit f32; preserve integer types in the public config contract.
            if state
                .draft
                .pointer(path)
                .is_some_and(|old| old.is_u64() || old.is_i64())
                && v.is_f64()
            {
                if let Some(n) = v.as_f64() {
                    v = json!(n.round() as i64);
                }
            }
            state.set(path, v)?;
            if path == "/human_motion/frames" {
                state.draft["human_motion"]["fit_room_duration"] = json!(false);
            }
            if matches!(
                path,
                "/indoor_camera/ceiling_mount/intrinsics/bias"
                    | "/indoor_camera/ceiling_mount/intrinsics/spread"
            ) {
                if let Some(lens) =
                    state.draft["indoor_camera"]["ceiling_mount"]["intrinsics"].as_object_mut()
                {
                    lens.remove("ultra_wide_probability");
                }
            }
            rebuild |= path == "/scene_type";
            if path == "/scene_type"
                && state.draft["scene_type"] == "ProceduralIndoor"
                && state.draft["num_cameras"] == 0
            {
                state.draft["num_cameras"] = json!(4);
            }
        }
    }
    if let Some((before, after)) = before_clock.and_then(|before| {
        let after = state.config().ok()?;
        (before.dynamic_scene || after.dynamic_scene).then_some((before, after))
    }) {
        let default_mode = |c: &BevyZeroverseConfig| {
            if c.dynamic_scene || c.kiosk {
                presentation::dynamic_playback_mode(c.kiosk)
            } else {
                PlaybackMode::Sin
            }
        };
        let mode = if path == "/dynamic_scene" && before.playback_mode == default_mode(&before) {
            let mode = default_mode(&after);
            state.draft["playback_mode"] = json!(mode);
            mode
        } else {
            after.playback_mode
        };
        if before.playback_speed
            == presentation::viewer_playback_speed(&before, before.playback_mode)
        {
            state.draft["playback_speed"] =
                json!(presentation::viewer_playback_speed(&after, mode));
        }
    }
    Ok(rebuild)
}
fn apply(world: &mut World, state: &mut EditorState, next: bool) -> Result<(), String> {
    if !state.input_errors.is_empty() {
        return Err("Fix invalid text fields before applying".into());
    }
    let mut config = state.config()?;
    for key in [
        "editor",
        "headless",
        "image_copiers",
        "initialize_scene",
        "press_esc_close",
    ] {
        if state.draft[key] != state.applied[key] {
            return Err(format!(
                "{key} is a startup option. Set it in the launch command or URL and restart."
            ));
        }
    }
    if let Some(policy) = config.effective_human_motion()? {
        policy.check_runtime()?;
    }
    let seed = if config.scene_type == ZeroverseSceneType::ProceduralIndoor {
        let seed = if next {
            // The visible seed may trail the last explicit request while
            // the worker prepares a room. Repeated Next presses advance the
            // requested sequence without resubmitting the same build.
            state.applied["indoor_seed"]
                .as_u64()
                .or(state.active_seed)
                .or(config.indoor_seed)
                .map(|s| s.wrapping_add(1))
                .unwrap_or_else(rand::random)
        } else {
            config
                .indoor_seed
                .or(state.active_seed)
                .unwrap_or_else(rand::random)
        };
        config.indoor_seed = Some(seed);
        Some(seed)
    } else {
        None
    };
    if let Some(device) = world.get_resource::<bevy::render::renderer::RenderDevice>() {
        config.validate_camera_targets(seed.unwrap_or_default(), None, &device.limits())?;
    }
    config.viewer_state = Some(serde_json::to_string(&state.view).unwrap());
    world.insert_resource(crate::camera::DefaultZeroverseCamera {
        resolution: UVec2::new(config.width as u32, config.height as u32).into(),
    });
    if let Some(mut gi) =
        world.get_resource_mut::<crate::scene::procedural_indoor::gi::IndoorGiSettings>()
    {
        gi.bake.rays_per_probe = config.indoor_gi_rays;
    }
    world.insert_resource(config.clone());
    if let Some(seed) = seed {
        crate::scene::procedural_indoor::reset_indoor_sequence(world, seed);
    }
    state.draft = model::expand(&config);
    state.applied = state.draft.clone();
    state.error = None;
    world.write_message(RegenerateSceneEvent);
    Ok(())
}
fn live_update(world: &mut World, state: &mut EditorState, path: &str) -> Result<(), String> {
    if path == "/preview_lighting"
        && state.draft["preview_lighting"] != "raster"
        && !world
            .get_resource::<crate::render::lighting::SolariPreviewStatus>()
            .is_some_and(|s| s.supported)
    {
        state.set("/preview_lighting", json!("raster"))?;
        return Err(
            "Solari needs a native ray-query device with bindless textures. Raster PBR is active."
                .into(),
        );
    }
    if path == "@viewport" {
        let mut config = world.resource_mut::<BevyZeroverseConfig>();
        config.camera_grid = state.draft["camera_grid"] == true;
        config.room_schematic = state.draft["room_schematic"] == true;
        for key in ["camera_grid", "room_schematic"] {
            state.applied[key] = state.draft[key].clone();
        }
    }
    if model::live(path) || path == "@progress" {
        let mut config = serde_json::to_value(world.resource::<BevyZeroverseConfig>()).unwrap();
        let field = if path == "@progress" {
            "/playback_mode"
        } else {
            path
        };
        let value = state
            .draft
            .pointer(field)
            .ok_or_else(|| format!("Unknown live field {field}"))?
            .clone();
        *config
            .pointer_mut(field)
            .ok_or_else(|| format!("Missing active field {field}"))? = value.clone();
        let config: BevyZeroverseConfig =
            serde_json::from_value(config).map_err(|e| e.to_string())?;
        *state
            .applied
            .pointer_mut(field)
            .ok_or_else(|| format!("Missing applied field {field}"))? = value;
        world.insert_resource(config);
    }
    if matches!(path, "@progress" | "/playback_mode") {
        let mode = world.resource::<BevyZeroverseConfig>().playback_mode;
        let mut playback = world.resource_mut::<Playback>();
        if mode != PlaybackMode::Still {
            state.view.paused_curve = None;
        } else if playback.mode != PlaybackMode::Still {
            state.view.paused_curve =
                (playback.mode != PlaybackMode::Loop).then_some(playback.mode);
        }
        playback.set_mode(mode);
        if path == "@progress" {
            playback.progress = state.view.progress;
        }
        state.view.progress = playback.progress;
        state.view.direction = playback.direction;
    }
    if path == "@editor_fov" {
        if let Some(camera) = &state.view.camera {
            for mut projection in world
                .query_filtered::<&mut Projection, With<EditorCameraMarker>>()
                .iter_mut(world)
            {
                if let Projection::Perspective(p) = &mut *projection {
                    p.fov = camera.fov;
                }
            }
        }
    }
    if path.starts_with("@flow_") {
        if let Some(mut f) =
            world.get_resource_mut::<crate::render::optical_flow::FlowPreviewSettings>()
        {
            f.interval_seconds = state.view.flow_interval;
            f.full_scale_pixels = state.view.flow_scale;
        }
    }
    Ok(())
}
pub(super) fn update(world: &mut World) {
    if !world.contains_resource::<AssetServer>() {
        return;
    }
    let mut state = world.remove_resource::<EditorState>().unwrap();
    let fullscreen = world.resource::<BevyZeroverseConfig>().fullscreen;
    if state.applied["fullscreen"] != fullscreen {
        state.applied["fullscreen"] = json!(fullscreen);
        state.draft["fullscreen"] = json!(fullscreen);
    }
    let focus = world.get_resource::<InputFocus>().and_then(InputFocus::get);
    let typing = focus.is_some_and(|e| world.get::<EditableText>(e).is_some());
    world.resource_mut::<EditorInputCapture>().keyboard = typing;
    let mut actions = std::mem::take(&mut world.resource_mut::<Actions>().0);
    if world.resource::<BevyZeroverseConfig>().keybinds
        && focus.is_none()
        && !typing
        && world
            .resource::<ButtonInput<KeyCode>>()
            .just_pressed(KeyCode::Space)
    {
        actions.push(Action::Play);
    }
    let dirty = !actions.is_empty();
    let mut rebuild = false;
    for action in actions {
        let result: Result<(), String> = (|| {
            match action {
                Action::Set(path, v) => {
                    rebuild |= edit(&mut state, &path, v)?;
                    live_update(world, &mut state, &path)?;
                }
                Action::Input(path, input, is_json) => {
                    let parsed = if input.trim().is_empty() {
                        Ok(Value::Null)
                    } else {
                        serde_json::from_str::<Value>(&input).or_else(|e| {
                            if !is_json && state.draft.pointer(&path).is_some_and(Value::is_string)
                            {
                                Ok(json!(input))
                            } else {
                                Err(e)
                            }
                        })
                    };
                    match parsed {
                        Ok(v) => {
                            state.input_errors.remove(&path);
                            state.invalid_text.remove(&path);
                            if value(&state, &path) != v {
                                // JSON remains editable across keystrokes; rebuilding here loses focus.
                                if let Err(error) = edit(&mut state, &path, v) {
                                    state.invalid_text.insert(path.clone(), input.clone());
                                    state.input_errors.insert(path, error);
                                }
                            }
                        }
                        Err(e) => {
                            state.invalid_text.insert(path.clone(), input.clone());
                            state.input_errors.insert(path, e.to_string());
                        }
                    }
                }
                Action::Search(query) => search::update(world, &state, query),
                Action::FindSetting(page, section, path) => {
                    state.view.page = page;
                    if navigation::open(&mut state, &section) {
                        search::clear(world);
                        world.init_resource::<navigation::Navigation>();
                        world.resource_mut::<navigation::Navigation>().jump = Some(path);
                        rebuild = true;
                    }
                }
                Action::Page(page) => {
                    if state.view.page != page {
                        state.view.page = page;
                        rebuild = true;
                    }
                }
                Action::Section(section) => {
                    navigation::toggle(&mut state, &section);
                }
                Action::JumpToSection(section) => {
                    if navigation::open(&mut state, &section) {
                        world.init_resource::<navigation::Navigation>();
                        world.resource_mut::<navigation::Navigation>().jump = Some(section);
                    }
                }
                Action::ExpandSections => {
                    navigation::toggle_all(&mut state);
                }
                Action::Collapse => {
                    state.view.collapsed = !state.view.collapsed;
                    rebuild = true;
                }
                Action::Apply | Action::Next => {
                    // Rebuilding all Feathers widgets on a seed-only change
                    // loses focus and briefly shows the default slider values.
                    let pending = state.pending();
                    apply(world, &mut state, matches!(action, Action::Next))?;
                    rebuild |= pending;
                }
                Action::Reset => {
                    state.draft = state.applied.clone();
                    state.error = None;
                    state.input_errors.clear();
                    state.invalid_text.clear();
                    rebuild = true;
                }
                Action::Debug => {
                    state.debug = !state.debug;
                }
                Action::Play => toggle_playback(world, &mut state)?,
                Action::Rewind => {
                    world.resource_mut::<Playback>().rewind();
                    state.view.progress = 0.;
                }
                Action::ModelSpeed => {
                    let frames = world
                        .get_resource::<crate::human_motion::HumanMotionReport>()
                        .and_then(|r| {
                            r.procedural_frames
                                .or_else(|| r.accepted.first().map(|p| p.request.frames))
                        })
                        .unwrap_or(160);
                    state.draft["playback_mode"] = json!("Once");
                    state.draft["playback_speed"] =
                        json!(20. / frames.saturating_sub(1).max(1) as f32);
                    live_update(world, &mut state, "/playback_mode")?;
                    live_update(world, &mut state, "/playback_speed")?;
                    world.resource_mut::<Playback>().rewind();
                }
                Action::Loaded(seed) => {
                    state.active_seed = Some(seed);
                    if state.draft["indoor_seed"] == state.applied["indoor_seed"] {
                        state.draft["indoor_seed"] = json!(seed);
                    }
                    state.applied["indoor_seed"] = json!(seed);
                }
            }
            Ok(())
        })();
        if let Err(e) = result {
            state.error = Some(e);
        }
    }
    if let Some(p) = world.get_resource::<Playback>() {
        state.view.progress = p.progress;
        state.view.direction = p.direction;
    }
    if !world.contains_resource::<shell::Shell>() || rebuild {
        rebuild = true;
        shell::build(world, &state);
        state.revision += 1;
    }
    if dirty || rebuild {
        navigation::synchronize(world, &state);
    }
    if dirty || rebuild || state.view.page == Page::View {
        widgets::synchronize(world, &state);
        distribution_preview::synchronize(world, &state);
        shell::synchronize_evidence(world, &state);
    }
    if dirty && state.error.is_none() {
        state.error = state.config().err();
    }
    shell::show_chrome(world, &state);
    world.insert_resource(state);
}

fn update_status(world: &mut World) {
    world.resource_scope(|world, state: Mut<EditorState>| shell::status(world, &state));
}

fn toggle_playback(world: &mut World, state: &mut EditorState) -> Result<(), String> {
    let mode = if world.resource::<Playback>().mode == PlaybackMode::Still {
        state.view.paused_curve.unwrap_or(PlaybackMode::Loop)
    } else {
        PlaybackMode::Still
    };
    state.draft["playback_mode"] = json!(mode);
    live_update(world, state, "/playback_mode")
}
