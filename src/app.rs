use crate::camera::gizmo::scale as gizmo_scale;
use bevy::{
    app::AppExit,
    prelude::*,
    render::{
        // render_resource::{
        //     Extent3d,
        //     TextureDescriptor,
        //     TextureDimension,
        //     TextureUsages,
        // },
        // renderer::RenderDevice,
        settings::{RenderCreation, WgpuFeatures, WgpuSettings},
        // texture::{
        //     ImageLoaderSettings,
        //     ImageSampler,
        // },
        RenderPlugin,
    },
    time::Stopwatch,
    winit::WinitPlugin,
};
use bevy_args::{Deserialize, Parser, Serialize, ValueEnum};

#[cfg(feature = "viewer")]
mod camera_grid;
pub(crate) mod display;
pub(crate) mod dynamics;
#[cfg(feature = "viewer")]
pub mod editor;
#[cfg(feature = "viewer")]
mod inspector;
mod presentation;
#[cfg(feature = "viewer")]
pub use presentation::kiosk::{KioskDrawOutcome, KioskFirstDraw};
#[cfg(not(target_arch = "wasm32"))]
pub use presentation::run_native_viewer;
pub(crate) use presentation::{KioskPlayback, StudioTime};
mod settings;
#[cfg(not(any(target_arch = "wasm32", target_os = "macos")))]
mod shutdown;
#[cfg(feature = "viewer")]
mod studio_shadows;
#[cfg(feature = "viewer")]
pub use studio_shadows::cascades::KioskSunShadows;
mod validation;
#[cfg(feature = "viewer")]
use bevy::camera_controller::pan_orbit_camera::{
    controller::MinimalPanOrbitCameraPlugin, prelude::PanOrbitCamera,
};
#[cfg(feature = "viewer")]
pub(crate) mod orbit;

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[derive(Copy, Clone, Debug, Serialize, Deserialize, PartialEq, Eq, ValueEnum, Reflect)]
#[cfg_attr(feature = "python", pyclass(eq, eq_int))]
pub enum OvoxelMode {
    Disabled,
    CpuAsync,
    GpuCompute,
}

use crate::{
    camera::{DefaultZeroverseCamera, Playback, PlaybackMode},
    io,
    material::ShuffleMaterialsEvent,
    mesh::ShuffleMeshesEvent,
    // plucker::ZeroversePluckerSettings,
    ovoxel::GPU_DEFAULT_MAX_OUTPUT_VOXELS,
    render::{depth::DepthFormat, RenderMode},
    scene::{
        procedural_indoor::layout::IndoorLayout, semantic_room::ZeroverseSemanticRoomSettings,
        RegenerateSceneEvent, ZeroverseSceneRoot, ZeroverseSceneSettings, ZeroverseSceneType,
    },
    BevyZeroversePlugin,
};

#[cfg(feature = "viewer")]
use crate::{
    camera::{EditorCameraMarker, ZeroverseCamera},
    material::{MaterialsLoadedEvent, ZeroverseMaterials},
    primitive::ScaleSampler,
    scene::{room::ZeroverseRoomSettings, SceneLoadedEvent},
};
#[cfg(feature = "viewer")]
use bevy::camera::RenderTarget;

fn default_indoor_gpu_materials() -> bool {
    true
}

fn default_ssaa_factor() -> u32 {
    0
}

/// Apply sparse settings recursively. Arrays and explicit nulls replace the entire field.
fn merge_config_fields(target: &mut serde_json::Value, patch: &serde_json::Value) {
    if let (Some(target), Some(patch)) = (target.as_object_mut(), patch.as_object()) {
        for (key, value) in patch {
            merge_config_fields(
                target.entry(key.clone()).or_insert(serde_json::Value::Null),
                value,
            );
        }
    } else {
        *target = patch.clone();
    }
}

fn deserialize_motion_policy<'de, D: serde::Deserializer<'de>, T>(
    deserializer: D,
    name: &str,
    parse: impl Fn(&str) -> Result<T, String>,
) -> Result<Option<String>, D::Error> {
    Option::<serde_json::Value>::deserialize(deserializer)?
        .map(|value| {
            let json = match value {
                serde_json::Value::String(s) => s,
                serde_json::Value::Bool(false) => return Ok("false".into()),
                value if value.is_object() => value.to_string(),
                _ => {
                    return Err(serde::de::Error::custom(format!(
                        "{name} must be a JSON policy or false"
                    )))
                }
            };
            if json.trim() != "false" {
                parse(&json).map_err(serde::de::Error::custom)?;
            }
            Ok(json)
        })
        .transpose()
}

fn deserialize_human_motion<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    deserialize_motion_policy(
        deserializer,
        "human_motion",
        crate::human_motion::HumanMotionConfig::parse,
    )
}

fn deserialize_indoor_motion<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    deserialize_motion_policy(
        deserializer,
        "indoor_motion",
        crate::scene::procedural_indoor::motion::IndoorMotionConfig::parse,
    )
}

fn deserialize_indoor_camera<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    let value = Option::<serde_json::Value>::deserialize(deserializer)?;
    value
        .map(|value| {
            let json = if let serde_json::Value::String(s) = value {
                s
            } else if value.is_object() {
                value.to_string()
            } else {
                return Err(serde::de::Error::custom(
                    "indoor_camera must be a JSON object or JSON string",
                ));
            };
            crate::scene::procedural_indoor::cameras::CameraSettings::parse(&json)
                .map_err(serde::de::Error::custom)?;
            Ok(json)
        })
        .transpose()
}

fn default_indoor_human_density() -> f32 {
    0.25
}

fn deserialize_indoor_appearance<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    Option::<serde_json::Value>::deserialize(deserializer)?
        .map(|value| {
            let json = match value {
                serde_json::Value::String(s) => s,
                value => value.to_string(),
            };
            crate::scene::procedural_indoor::appearance::AppearanceSettings::parse(&json)
                .map_err(serde::de::Error::custom)?;
            Ok(json)
        })
        .transpose()
}

fn deserialize_indoor_clutter<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    Option::<serde_json::Value>::deserialize(deserializer)?
        .map(|value| {
            let json = match value {
                serde_json::Value::String(s) => s,
                value => value.to_string(),
            };
            crate::scene::procedural_indoor::items::distribution::ClutterSettings::parse(&json)
                .map_err(serde::de::Error::custom)?;
            Ok(json)
        })
        .transpose()
}

fn default_indoor_gi_rays() -> u32 {
    256
}

fn deserialize_indoor_gi_rays<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<u32, D::Error> {
    let rays = <u32 as serde::Deserialize>::deserialize(deserializer)?;
    if (64..=16384).contains(&rays) {
        Ok(rays)
    } else {
        Err(serde::de::Error::custom(
            "indoor_gi_rays must be between 64 and 16384",
        ))
    }
}

fn default_indoor_density() -> f32 {
    0.65
}

#[cfg(test)]
mod config_tests {
    use super::*;

    #[test]
    fn indoor_gi_budget_has_bounded_cli_and_json_configuration() {
        assert_eq!(BevyZeroverseConfig::default().indoor_gi_rays, 256);
        let mut json = serde_json::to_value(BevyZeroverseConfig::default()).unwrap();
        json.as_object_mut().unwrap().remove("indoor_gi_rays");
        assert_eq!(
            serde_json::from_value::<BevyZeroverseConfig>(json.clone())
                .unwrap()
                .indoor_gi_rays,
            256
        );
        for rays in [64, 256, 1024, 16384] {
            json["indoor_gi_rays"] = serde_json::json!(rays);
            assert_eq!(
                serde_json::from_value::<BevyZeroverseConfig>(json.clone())
                    .unwrap()
                    .indoor_gi_rays,
                rays
            );
            assert_eq!(
                BevyZeroverseConfig::try_parse_from([
                    "bevy_zeroverse",
                    "--indoor-gi-rays",
                    &rays.to_string(),
                ])
                .unwrap()
                .indoor_gi_rays,
                rays
            );
        }
        for rays in [0, 63, 16385, u32::MAX] {
            json["indoor_gi_rays"] = serde_json::json!(rays);
            assert!(serde_json::from_value::<BevyZeroverseConfig>(json.clone()).is_err());
            assert!(BevyZeroverseConfig::try_parse_from([
                "bevy_zeroverse",
                "--indoor-gi-rays",
                &rays.to_string(),
            ])
            .is_err());
        }
    }
}

fn deserialize_viewer_state<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    let value = Option::<serde_json::Value>::deserialize(deserializer)?;
    match value {
        None => Ok(None),
        Some(serde_json::Value::String(s)) => Ok(Some(s)),
        Some(value @ serde_json::Value::Object(_)) => Ok(Some(value.to_string())),
        _ => Err(serde::de::Error::custom(
            "viewer_state must be a JSON object or string",
        )),
    }
}

// TODO: add meta-derive macro to populate get/set methods
#[cfg(feature = "python")]
#[derive(Clone, Debug, Resource, Serialize, Deserialize, Parser, Reflect)]
#[pyclass]
#[command(about = "bevy_zeroverse viewer", version, long_about = None)]
#[reflect(Resource)]
pub struct BevyZeroverseConfig {
    /// Present automated indoor rooms fullscreen with one moving RGB view and hidden controls.
    #[pyo3(get, set)]
    #[arg(long, action=clap::ArgAction::Set, num_args=0..=1, default_missing_value="true", default_value_t=false)]
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub kiosk: bool,

    /// enable the Scene Studio controller
    #[pyo3(get, set)]
    #[arg(long, action = clap::ArgAction::Set, default_value = "true")]
    pub editor: bool,

    /// Versioned viewer state (panel, timeline and editor camera) as JSON.
    #[arg(long)]
    #[serde(default, deserialize_with = "deserialize_viewer_state")]
    #[pyo3(get, set)]
    pub viewer_state: Option<String>,

    /// draw capture-camera frusta and trajectories in the editor
    #[pyo3(get, set)]
    #[arg(long, action = clap::ArgAction::Set, default_value = "true")]
    pub gizmos: bool,

    /// alpha value for gizmos
    #[pyo3(get, set)]
    #[arg(long, default_value = "1.0")]
    pub gizmos_alpha: f32,

    /// Editor camera glyph size multiplier (0.1..=4); does not change capture optics.
    #[pyo3(get, set)]
    #[arg(long, default_value = "4", value_parser = gizmo_scale::parse)]
    #[serde(
        default = "gizmo_scale::editor_default",
        deserialize_with = "gizmo_scale::deserialize"
    )]
    pub camera_gizmo_scale: f32,

    /// Schematic camera glyph size multiplier (0.1..=4); paths remain metric.
    #[pyo3(get, set)]
    #[arg(long, default_value = "1", value_parser = gizmo_scale::parse)]
    #[serde(
        default = "gizmo_scale::default",
        deserialize_with = "gizmo_scale::deserialize"
    )]
    pub schematic_camera_gizmo_scale: f32,

    /// draw oriented bounding box gizmos
    #[pyo3(get, set)]
    #[arg(long, action = clap::ArgAction::Set, default_value = "false")]
    pub draw_obb_gizmo: bool,

    /// draw burn_human pose gizmos
    #[pyo3(get, set)]
    #[arg(long, action = clap::ArgAction::Set, default_value = "false")]
    pub draw_pose_gizmos: bool,

    /// Debug drawings in the RGB output of calibrated capture cameras.
    #[serde(default)]
    #[command(flatten)]
    #[pyo3(get, set)]
    pub rgb_gizmos: crate::camera::gizmo::RgbGizmos,

    /// no window will be shown
    #[pyo3(get, set)]
    #[arg(long, default_value = "false")]
    pub headless: bool,

    /// whether or not zeroverse cameras receive image copiers
    #[pyo3(get, set)]
    #[arg(long, default_value = "false")]
    pub image_copiers: bool,

    /// view available material basecolor textures in a grid
    #[pyo3(get, set)]
    #[arg(long, default_value = "false")]
    pub material_grid: bool,

    /// view plücker embeddings
    #[pyo3(get, set)]
    #[arg(long, default_value = "false")]
    pub plucker_visualization: bool,

    /// enable closing the window with the escape key (doesn't work in web)
    #[pyo3(get, set)]
    #[arg(long, action = clap::ArgAction::Set, default_value = "true")]
    pub press_esc_close: bool,

    #[pyo3(get, set)]
    #[arg(long, default_value = "1920.0")]
    pub width: f32,

    #[pyo3(get, set)]
    #[arg(long, default_value = "1080.0")]
    pub height: f32,

    /// Capture-camera SSAA: 0 auto (2× below 720p, up to 4× for fine blinds), 1 off, or fixed 2/3/4×.
    #[pyo3(get, set)]
    #[serde(default = "default_ssaa_factor")]
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u32).range(0..=4))]
    pub ssaa_factor: u32,

    #[pyo3(get, set)]
    #[arg(long, default_value = "0")]
    pub num_cameras: usize,

    /// display a grid of Zeroverse cameras
    #[pyo3(get, set)]
    #[arg(long, action=clap::ArgAction::Set, num_args=0..=1, default_missing_value="true", default_value_t=false)]
    pub camera_grid: bool,

    /// Display the primary room metric top-down schematic (takes precedence over camera_grid).
    #[pyo3(get, set)]
    #[arg(long, default_value = "false")]
    pub room_schematic: bool,

    /// window title
    #[pyo3(get, set)]
    #[arg(long, default_value = "bevy_zeroverse")]
    pub name: String,

    /// move to the next scene after `regenerate_ms` milliseconds
    #[pyo3(get, set)]
    #[arg(long, default_value = "0")]
    pub regenerate_ms: u32,

    /// afer this many scene regenerations, shuffle the materials
    #[pyo3(get, set)]
    #[arg(long, default_value = "0")]
    pub regenerate_scene_material_shuffle_period: u32,

    /// afer this many scene regenerations, shuffle the meshes
    #[pyo3(get, set)]
    #[arg(long, default_value = "0")]
    pub regenerate_scene_mesh_shuffle_period: u32,

    /// automatically rotate the root scene object in the y axis
    #[pyo3(get, set)]
    #[arg(long, default_value = "0.0")]
    pub yaw_speed: f32,

    #[pyo3(get, set)]
    #[arg(long, value_enum, default_value_t = RenderMode::Color)]
    pub render_mode: RenderMode,

    /// RGB tone curve for the editor and calibrated capture cameras.
    #[serde(default)]
    #[arg(long, value_enum, default_value = "auto")]
    #[pyo3(get, set)]
    pub tonemapping: crate::render::color::RgbTonemapping,

    /// Anti-aliasing for interactive RGB views. Dataset captures use their own SSAA policy.
    #[serde(default)]
    #[arg(long, value_enum, default_value_t = crate::render::anti_alias::PreviewAa::Auto)]
    #[pyo3(get, set)]
    pub preview_aa: crate::render::anti_alias::PreviewAa,

    /// Lighting for interactive indoor RGB views. Solari requires a native build with the solari feature.
    #[serde(default)]
    #[arg(long, value_enum, default_value_t = crate::render::lighting::PreviewLighting::Raster)]
    #[pyo3(get, set)]
    pub preview_lighting: crate::render::lighting::PreviewLighting,

    /// Request extended dynamic range for RGB captures and the Studio display.
    #[serde(default)]
    #[arg(long, action=clap::ArgAction::Set, num_args=0..=1, default_missing_value="true", default_value_t=false)]
    #[pyo3(get, set)]
    pub hdr: bool,

    /// Start the viewer fullscreen on its current monitor.
    #[serde(default)]
    #[arg(long, action=clap::ArgAction::Set, num_args=0..=1, default_missing_value="true", default_value_t=false)]
    #[pyo3(get, set)]
    pub fullscreen: bool,

    #[pyo3(get, set)]
    pub render_modes: Vec<RenderMode>,

    /// Geometric annotations hit glass surfaces, or follow straight rays through them.
    #[arg(long, value_enum, default_value = "surface")]
    #[serde(default)]
    #[pyo3(get, set)]
    pub annotation_glass: crate::render::glass::AnnotationGlass,

    #[pyo3(get, set)]
    #[arg(long, value_enum, default_value_t = ZeroverseSceneType::ProceduralIndoor)]
    pub scene_type: ZeroverseSceneType,

    /// Base seed for procedural_indoor; successive scenes use seed + scene index.
    #[pyo3(get, set)]
    #[arg(long)]
    #[serde(default)]
    pub indoor_seed: Option<u64>,

    /// Choose an indoor room program. Mixed (alias all) samples every program
    /// with a preference for open offices, conference rooms and coworking spaces.
    #[pyo3(get, set)]
    #[arg(long, value_enum, default_value_t = IndoorLayout::Mixed)]
    #[serde(default)]
    pub indoor_layout: IndoorLayout,

    /// Probability of secondary props and vegetation (0 through 1).
    #[pyo3(get, set)]
    #[arg(long, default_value = "0.65")]
    #[serde(default = "default_indoor_density")]
    pub indoor_density: f32,

    /// Mean attendance in gathering rooms. Seeds range from empty to busy. 0 disables people. 1 requests every offered place in a gathering.
    #[pyo3(get, set)]
    #[arg(long, default_value = "0.25")]
    #[serde(default = "default_indoor_human_density")]
    pub indoor_human_density: f32,

    /// Enable fast people, moving furnishings, changing screens/lights and per-camera RGB artifacts.
    #[pyo3(get, set)]
    #[arg(long, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true", default_value_t = false)]
    #[serde(default)]
    pub dynamic_scene: bool,

    /// Camera policy JSON for native sensor formats, lens intrinsics, baseline, roll, motion_fraction, path length and multi-view constraints.
    #[pyo3(get, set)]
    #[arg(long)]
    #[serde(default, deserialize_with = "deserialize_indoor_camera")]
    pub indoor_camera: Option<String>,

    /// Independent material, illumination and exposure factors as JSON.
    #[pyo3(get, set)]
    #[arg(long)]
    #[serde(default, deserialize_with = "deserialize_indoor_appearance")]
    pub indoor_appearance: Option<String>,

    /// Table clutter mixture: probability, minimum, maximum, bias and spread as JSON.
    #[pyo3(get, set)]
    #[arg(long)]
    #[serde(default, deserialize_with = "deserialize_indoor_clutter")]
    pub indoor_clutter: Option<String>,

    /// Opt-in human motion JSON. Use engine "procedural" for CPU animation or "ardy" for the optional model.
    #[pyo3(get, set)]
    #[arg(long)]
    #[serde(default, deserialize_with = "deserialize_human_motion")]
    pub human_motion: Option<String>,

    /// Optional articulated furnishings/doors/coverings; no model required.
    #[pyo3(get, set)]
    #[arg(long)]
    #[serde(default, deserialize_with = "deserialize_indoor_motion")]
    pub indoor_motion: Option<String>,

    /// Auto enables platform-supported effects; portable reduces GPU requirements.
    #[pyo3(get, set)]
    #[arg(long, value_enum, default_value_t = crate::scene::procedural_indoor::IndoorQuality::Auto)]
    #[serde(default)]
    pub indoor_quality: crate::scene::procedural_indoor::IndoorQuality,

    /// Bake qualified material programs once on the rendering device. CPU fallback preserves other programs.
    #[pyo3(get, set)]
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    #[serde(default = "default_indoor_gpu_materials")]
    pub indoor_gpu_materials: bool,

    /// Native diffuse-GI rays per probe; 1024 reduces noise at higher generation cost.
    #[pyo3(get, set)]
    #[arg(long, default_value = "256", value_parser = clap::value_parser!(u32).range(64..=16384))]
    #[serde(
        default = "default_indoor_gi_rays",
        deserialize_with = "deserialize_indoor_gi_rays"
    )]
    pub indoor_gi_rays: u32,

    #[pyo3(get, set)]
    #[arg(long, default_value = "false")]
    pub rotation_augmentation: bool,

    #[pyo3(get, set)]
    #[arg(long, default_value = "0.0")]
    pub max_camera_radius: f32,

    #[pyo3(get, set)]
    #[arg(long, value_enum, default_value_t = PlaybackMode::Still)]
    pub playback_mode: PlaybackMode,

    #[pyo3(get, set)]
    #[arg(long, default_value = "0.2")]
    pub playback_speed: f32,

    #[pyo3(get, set)]
    #[arg(long, default_value = "0.05")]
    pub playback_step: f32,

    #[pyo3(get, set)]
    #[arg(long, default_value = "5")]
    pub playback_steps: u32,

    /// Seeded metric clip schedule for dataset captures (JSON).
    #[arg(long, value_parser = parse_temporal_clip)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[reflect(ignore)]
    pub temporal_clip: Option<bevy_zeroverse_capture::temporal::TemporalClip>,

    /// enable animation for animated scene elements (e.g. base room humans)
    #[pyo3(get, set)]
    #[arg(long, default_value = "false")]
    pub animated: bool,

    #[pyo3(get, set)]
    #[arg(long, action = clap::ArgAction::Set, default_value = "true")]
    pub keybinds: bool,

    #[pyo3(get, set)]
    #[arg(long, action = clap::ArgAction::Set, default_value = "true")]
    pub initialize_scene: bool,

    #[pyo3(get, set)]
    #[arg(long, default_value = "0.8")]
    pub orbit_smoothness: f32,

    #[pyo3(get, set)]
    #[arg(long, default_value = "0.6")]
    pub pan_smoothness: f32,

    #[pyo3(get, set)]
    #[arg(long, default_value = "0.8")]
    pub zoom_smoothness: f32,

    #[pyo3(get, set)]
    #[arg(long, value_enum, default_value_t = DepthFormat::Normalized)]
    pub depth_format: DepthFormat,

    /// use z-depth instead of ray depth
    #[pyo3(get, set)]
    #[arg(long, action = clap::ArgAction::Set, default_value = "true")]
    pub z_depth: bool,

    /// semantic_room no interior objects
    #[pyo3(get, set)]
    #[arg(long, default_value = "false")]
    pub cuboid_only: bool,

    /// override O-Voxel export resolution (0 = default)
    #[pyo3(get, set)]
    #[arg(long, default_value = "128")]
    pub ovoxel_resolution: u32,

    /// Maximum number of voxels retained from the GPU path (upper bound on buffer size)
    #[pyo3(get, set)]
    #[arg(long, default_value_t = GPU_DEFAULT_MAX_OUTPUT_VOXELS)]
    pub ovoxel_max_output_voxels: u32,

    /// O-Voxel generation mode
    #[pyo3(get, set)]
    #[arg(long, value_enum, default_value_t = OvoxelMode::Disabled)]
    pub ovoxel_mode: OvoxelMode,
}

#[cfg(feature = "python")]
#[pymethods]
impl BevyZeroverseConfig {
    #[new]
    pub fn new() -> Self {
        Default::default()
    }

    /// Check these settings without claiming the process renderer.
    #[pyo3(name = "validate_readback_config")]
    fn py_validate_readback_config(&self) -> PyResult<()> {
        self.validate_readback_config()
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    fn __str__(&self) -> PyResult<String> {
        Ok(format!("{self:?}"))
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(format!("{self:?}"))
    }
}

#[cfg(not(feature = "python"))]
#[derive(Clone, Debug, Resource, Serialize, Deserialize, Parser, Reflect)]
#[command(about = "bevy_zeroverse viewer", version, long_about = None)]
#[reflect(Resource)]
pub struct BevyZeroverseConfig {
    /// Present automated indoor rooms fullscreen with one moving RGB view and hidden controls.
    #[arg(long, action=clap::ArgAction::Set, num_args=0..=1, default_missing_value="true", default_value_t=false)]
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub kiosk: bool,

    /// enable the Scene Studio controller
    #[arg(long, action = clap::ArgAction::Set, default_value = "true")]
    pub editor: bool,

    /// Versioned viewer state (panel, timeline and editor camera) as JSON.
    #[arg(long)]
    #[serde(default, deserialize_with = "deserialize_viewer_state")]
    pub viewer_state: Option<String>,

    /// draw capture-camera frusta and trajectories in the editor
    #[arg(long, action = clap::ArgAction::Set, default_value = "true")]
    pub gizmos: bool,

    /// alpha value for gizmos
    #[arg(long, default_value = "1.0")]
    pub gizmos_alpha: f32,

    /// Editor camera glyph size multiplier (0.1..=4); does not change capture optics.
    #[arg(long, default_value = "4", value_parser = gizmo_scale::parse)]
    #[serde(
        default = "gizmo_scale::editor_default",
        deserialize_with = "gizmo_scale::deserialize"
    )]
    pub camera_gizmo_scale: f32,

    /// Schematic camera glyph size multiplier (0.1..=4); paths remain metric.
    #[arg(long, default_value = "1", value_parser = gizmo_scale::parse)]
    #[serde(
        default = "gizmo_scale::default",
        deserialize_with = "gizmo_scale::deserialize"
    )]
    pub schematic_camera_gizmo_scale: f32,

    /// draw oriented bounding box gizmos
    #[arg(long, action = clap::ArgAction::Set, default_value = "false")]
    pub draw_obb_gizmo: bool,

    /// draw burn_human pose gizmos
    #[arg(long, action = clap::ArgAction::Set, default_value = "false")]
    pub draw_pose_gizmos: bool,

    /// Debug drawings in the RGB output of calibrated capture cameras.
    #[serde(default)]
    #[command(flatten)]
    pub rgb_gizmos: crate::camera::gizmo::RgbGizmos,

    /// no window will be shown
    #[arg(long, default_value = "false")]
    pub headless: bool,

    /// whether or not zeroverse cameras receive image copiers
    #[arg(long, default_value = "false")]
    pub image_copiers: bool,

    /// view available material basecolor textures in a grid
    #[arg(long, default_value = "false")]
    pub material_grid: bool,

    /// view plücker embeddings
    #[arg(long, default_value = "false")]
    pub plucker_visualization: bool,

    /// enable closing the window with the escape key (doesn't work in web)
    #[arg(long, action = clap::ArgAction::Set, default_value = "true")]
    pub press_esc_close: bool,

    #[arg(long, default_value = "1920.0")]
    pub width: f32,

    #[arg(long, default_value = "1080.0")]
    pub height: f32,

    /// Capture-camera SSAA: 0 auto (2× below 720p, up to 4× for fine blinds), 1 off, or fixed 2/3/4×.
    #[serde(default = "default_ssaa_factor")]
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u32).range(0..=4))]
    pub ssaa_factor: u32,

    #[arg(long, default_value = "0")]
    pub num_cameras: usize,

    /// display a grid of Zeroverse cameras
    #[arg(long, action=clap::ArgAction::Set, num_args=0..=1, default_missing_value="true", default_value_t=false)]
    pub camera_grid: bool,

    /// Display the primary room metric top-down schematic.
    #[arg(long, default_value = "false")]
    pub room_schematic: bool,

    /// window title
    #[arg(long, default_value = "bevy_zeroverse")]
    pub name: String,

    /// move to the next scene after `regenerate_ms` milliseconds
    #[arg(long, default_value = "0")]
    pub regenerate_ms: u32,

    /// afer this many scene regenerations, shuffle the materials
    #[arg(long, default_value = "0")]
    pub regenerate_scene_material_shuffle_period: u32,

    /// afer this many scene regenerations, shuffle the materials
    #[arg(long, default_value = "0")]
    pub regenerate_scene_mesh_shuffle_period: u32,

    /// automatically rotate the root scene object in the y axis
    #[arg(long, default_value = "0.0")]
    pub yaw_speed: f32,

    #[arg(long, value_enum, default_value_t = RenderMode::Color)]
    pub render_mode: RenderMode,

    /// RGB tone curve for the editor and calibrated capture cameras.
    #[serde(default)]
    #[arg(long, value_enum, default_value = "auto")]
    pub tonemapping: crate::render::color::RgbTonemapping,

    /// Anti-aliasing for interactive RGB views. Dataset captures use their own SSAA policy.
    #[serde(default)]
    #[arg(long, value_enum, default_value_t = crate::render::anti_alias::PreviewAa::Auto)]
    pub preview_aa: crate::render::anti_alias::PreviewAa,

    /// Lighting for interactive indoor RGB views. Solari requires a native build with the solari feature.
    #[serde(default)]
    #[arg(long, value_enum, default_value_t = crate::render::lighting::PreviewLighting::Raster)]
    pub preview_lighting: crate::render::lighting::PreviewLighting,

    /// Request extended dynamic range for RGB captures and the Studio display.
    #[serde(default)]
    #[arg(long, action=clap::ArgAction::Set, num_args=0..=1, default_missing_value="true", default_value_t=false)]
    pub hdr: bool,

    /// Start the viewer fullscreen on its current monitor.
    #[serde(default)]
    #[arg(long, action=clap::ArgAction::Set, num_args=0..=1, default_missing_value="true", default_value_t=false)]
    pub fullscreen: bool,

    pub render_modes: Vec<RenderMode>,

    /// Geometric annotations hit glass surfaces, or follow straight rays through them.
    #[arg(long, value_enum, default_value = "surface")]
    #[serde(default)]
    pub annotation_glass: crate::render::glass::AnnotationGlass,

    #[arg(long, value_enum, default_value_t = ZeroverseSceneType::ProceduralIndoor)]
    pub scene_type: ZeroverseSceneType,

    /// Base seed for procedural_indoor; successive scenes use seed + scene index.
    #[arg(long)]
    #[serde(default)]
    pub indoor_seed: Option<u64>,

    /// Choose an indoor room program. Mixed (alias all) samples every program
    /// with a preference for open offices, conference rooms and coworking spaces.
    #[arg(long, value_enum, default_value_t = IndoorLayout::Mixed)]
    #[serde(default)]
    pub indoor_layout: IndoorLayout,

    /// Probability of secondary props and vegetation (0 through 1).
    #[arg(long, default_value = "0.65")]
    #[serde(default = "default_indoor_density")]
    pub indoor_density: f32,

    /// Mean attendance in gathering rooms. Seeds range from empty to busy. 0 disables people. 1 requests every offered place in a gathering.
    #[arg(long, default_value = "0.25")]
    #[serde(default = "default_indoor_human_density")]
    pub indoor_human_density: f32,

    /// Enable fast people, moving furnishings, changing screens/lights and per-camera RGB artifacts.
    #[arg(long, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true", default_value_t = false)]
    #[serde(default)]
    pub dynamic_scene: bool,

    /// Camera policy JSON for native sensor formats, lens intrinsics, baseline, roll, motion_fraction, path length and multi-view constraints.
    #[arg(long)]
    #[serde(default, deserialize_with = "deserialize_indoor_camera")]
    pub indoor_camera: Option<String>,

    /// Independent material, illumination and exposure factors as JSON.
    #[arg(long)]
    #[serde(default, deserialize_with = "deserialize_indoor_appearance")]
    pub indoor_appearance: Option<String>,

    /// Table clutter mixture: probability, minimum, maximum, bias and spread as JSON.
    #[arg(long)]
    #[serde(default, deserialize_with = "deserialize_indoor_clutter")]
    pub indoor_clutter: Option<String>,

    /// Opt-in human motion JSON. Use engine "procedural" for CPU animation or "ardy" for the optional model.
    #[arg(long)]
    #[serde(default, deserialize_with = "deserialize_human_motion")]
    pub human_motion: Option<String>,

    /// Optional articulated furnishings/doors/coverings; no model required.
    #[arg(long)]
    #[serde(default, deserialize_with = "deserialize_indoor_motion")]
    pub indoor_motion: Option<String>,

    /// Auto enables platform-supported effects; portable reduces GPU requirements.
    #[arg(long, value_enum, default_value_t = crate::scene::procedural_indoor::IndoorQuality::Auto)]
    #[serde(default)]
    pub indoor_quality: crate::scene::procedural_indoor::IndoorQuality,

    /// Bake qualified material programs once on the rendering device. CPU fallback preserves other programs.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    #[serde(default = "default_indoor_gpu_materials")]
    pub indoor_gpu_materials: bool,

    /// Native diffuse-GI rays per probe; 1024 reduces noise at higher generation cost.
    #[arg(long, default_value = "256", value_parser = clap::value_parser!(u32).range(64..=16384))]
    #[serde(
        default = "default_indoor_gi_rays",
        deserialize_with = "deserialize_indoor_gi_rays"
    )]
    pub indoor_gi_rays: u32,

    #[arg(long, default_value = "false")]
    pub rotation_augmentation: bool,

    #[arg(long, default_value = "0.0")]
    pub max_camera_radius: f32,

    #[arg(long, value_enum, default_value_t = PlaybackMode::Sin)]
    pub playback_mode: PlaybackMode,

    #[arg(long, default_value = "0.2")]
    pub playback_speed: f32,

    #[arg(long, default_value = "0.05")]
    pub playback_step: f32,

    #[arg(long, default_value = "5")]
    pub playback_steps: u32,

    /// Seeded metric clip schedule for dataset captures (JSON).
    #[arg(long, value_parser = parse_temporal_clip)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[reflect(ignore)]
    pub temporal_clip: Option<bevy_zeroverse_capture::temporal::TemporalClip>,

    /// enable animation for animated scene elements (e.g. base room humans)
    #[arg(long, default_value = "false")]
    pub animated: bool,

    #[arg(long, action = clap::ArgAction::Set, default_value = "true")]
    pub keybinds: bool,

    #[arg(long, action = clap::ArgAction::Set, default_value = "true")]
    pub initialize_scene: bool,

    #[arg(long, default_value = "0.8")]
    pub orbit_smoothness: f32,

    #[arg(long, default_value = "0.6")]
    pub pan_smoothness: f32,

    #[arg(long, default_value = "0.8")]
    pub zoom_smoothness: f32,

    #[arg(long, value_enum, default_value_t = DepthFormat::Normalized)]
    pub depth_format: DepthFormat,

    /// use z-depth instead of ray depth
    #[arg(long, action = clap::ArgAction::Set, default_value = "true")]
    pub z_depth: bool,

    /// semantic_room no interior objects
    #[arg(long, default_value = "false")]
    pub cuboid_only: bool,

    /// override O-Voxel export resolution (0 = default)
    #[arg(long, default_value = "128")]
    pub ovoxel_resolution: u32,

    /// Maximum number of voxels retained from the GPU path (upper bound on buffer size)
    #[arg(long, default_value_t = GPU_DEFAULT_MAX_OUTPUT_VOXELS)]
    pub ovoxel_max_output_voxels: u32,

    /// O-Voxel generation mode
    #[arg(long, value_enum, default_value_t = OvoxelMode::Disabled)]
    pub ovoxel_mode: OvoxelMode,
}

pub fn parse_temporal_clip(
    json: &str,
) -> Result<bevy_zeroverse_capture::temporal::TemporalClip, String> {
    serde_json::from_str(json).map_err(|error| format!("temporal_clip: {error}"))
}

impl BevyZeroverseConfig {
    /// The standalone `--kiosk` preset, including the moving indoor rig, lighting,
    /// display and playback settings. Apply any explicit overrides to the result.
    pub fn kiosk_preset() -> Self {
        let defaults = Self::try_parse_from(["bevy_zeroverse"]).expect("valid viewer defaults");
        let mut config = presentation::kiosk_defaults(defaults, |_| true);
        presentation::apply_dynamic_playback(&mut config, true, true);
        config
    }

    /// Parse viewer options with the same presets and precedence as the native
    /// executable. Help and malformed options are returned to the caller.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn try_from_viewer_args<I, T>(args: I) -> Result<Self, clap::Error>
    where
        I: IntoIterator<Item = T>,
        T: Into<std::ffi::OsString> + Clone,
    {
        let config = presentation::parse_cli(args)?;
        config.validate_render_config().map_err(|message| {
            clap::Error::raw(clap::error::ErrorKind::ValueValidation, message)
        })?;
        Ok(config)
    }
}

impl Default for BevyZeroverseConfig {
    fn default() -> BevyZeroverseConfig {
        BevyZeroverseConfig {
            kiosk: false,
            editor: true,
            viewer_state: None,
            gizmos: true,
            gizmos_alpha: 1.0,
            camera_gizmo_scale: gizmo_scale::editor_default(),
            schematic_camera_gizmo_scale: gizmo_scale::default(),
            draw_obb_gizmo: false,
            draw_pose_gizmos: false,
            rgb_gizmos: default(),
            headless: false,
            image_copiers: false,
            material_grid: false,
            plucker_visualization: false,
            press_esc_close: true,
            width: 1920.0,
            height: 1080.0,
            ssaa_factor: 0,
            num_cameras: 0,
            camera_grid: false,
            room_schematic: false,
            name: "bevy_zeroverse".to_string(),
            regenerate_ms: 0,
            regenerate_scene_material_shuffle_period: 0,
            regenerate_scene_mesh_shuffle_period: 0,
            yaw_speed: 0.0,
            render_mode: Default::default(),
            tonemapping: Default::default(),
            preview_aa: Default::default(),
            preview_lighting: Default::default(),
            hdr: false,
            fullscreen: false,
            render_modes: vec![],
            annotation_glass: Default::default(),
            scene_type: Default::default(),
            indoor_seed: None,
            indoor_layout: IndoorLayout::Mixed,
            indoor_density: 0.65,
            indoor_human_density: 0.25,
            dynamic_scene: false,
            indoor_camera: None,
            indoor_appearance: None,
            indoor_clutter: None,
            human_motion: None,
            indoor_motion: None,
            indoor_quality: crate::scene::procedural_indoor::IndoorQuality::Auto,
            indoor_gpu_materials: true,
            indoor_gi_rays: 256,
            rotation_augmentation: false,
            max_camera_radius: 0.0,
            playback_mode: PlaybackMode::Sin,
            playback_speed: 0.2,
            playback_step: 0.05,
            playback_steps: 5,
            temporal_clip: None,
            animated: false,
            keybinds: true,
            initialize_scene: true,
            orbit_smoothness: 0.8,
            pan_smoothness: 0.6,
            zoom_smoothness: 0.8,
            depth_format: DepthFormat::Normalized,
            z_depth: true,
            cuboid_only: false,
            ovoxel_resolution: 128,
            ovoxel_max_output_voxels: GPU_DEFAULT_MAX_OUTPUT_VOXELS,
            ovoxel_mode: OvoxelMode::Disabled,
        }
    }
}

pub mod query;
pub mod view_state;
#[cfg(any(target_arch = "wasm32", test))]
fn config_with_query(
    defaults: BevyZeroverseConfig,
    pairs: impl IntoIterator<Item = (String, String)>,
) -> Result<BevyZeroverseConfig, String> {
    query::parse(defaults, pairs)
}

// Presentation defaults belong to the browser entry point, not the library or
// CLI config: dataset consumers must retain their existing scalar depth format.
fn web_viewer_defaults() -> BevyZeroverseConfig {
    studio_lens_defaults(BevyZeroverseConfig {
        depth_format: DepthFormat::Turbo,
        width: 768.,
        height: 768.,
        ..BevyZeroverseConfig::parse_from(["bevy_zeroverse"])
    })
}

// Only interactive entry points select a mixed-lens preset. Explicit camera
// policies, library overrides and headless/dataset generation remain unchanged.
fn studio_lens_defaults(mut config: BevyZeroverseConfig) -> BevyZeroverseConfig {
    if config.editor && !config.headless && config.indoor_camera.is_none() {
        config.indoor_camera = Some(
            serde_json::json!({
                "lenses": crate::camera::lens::LensSampling::default()
            })
            .to_string(),
        );
    }
    config
}

#[cfg(target_arch = "wasm32")]
fn parse_web_config() -> Result<BevyZeroverseConfig, String> {
    use web_sys::js_sys;
    let defaults = web_viewer_defaults();
    let search = web_sys::window()
        .ok_or("browser window is unavailable")?
        .location()
        .search()
        .map_err(|e| format!("URL search: {e:?}"))?;
    let params =
        web_sys::UrlSearchParams::new_with_str(&search).map_err(|e| format!("URL query: {e:?}"))?;
    let pairs = js_sys::try_iter(params.as_ref())
        .map_err(|e| format!("URL entries: {e:?}"))?
        .ok_or("URL entries are not iterable")?
        .map(|entry| {
            let pair = js_sys::Array::from(&entry.map_err(|e| format!("URL entry: {e:?}"))?);
            Ok((
                pair.get(0).as_string().ok_or("invalid query key")?,
                pair.get(1).as_string().ok_or("invalid query value")?,
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;
    config_with_query(defaults, pairs)
}

#[cfg(test)]
mod web_config_tests {
    use super::*;

    #[test]
    fn studio_mixed_lens_preset_does_not_change_explicit_or_dataset_policies() {
        use crate::scene::procedural_indoor::cameras::CameraSettings;
        assert!(BevyZeroverseConfig::default().indoor_camera.is_none());
        assert!(CameraSettings::default().lenses.is_none());
        assert!(BevyZeroverseConfig::parse_from(["viewer"])
            .indoor_camera
            .is_none());
        for config in [
            web_viewer_defaults(),
            studio_lens_defaults(BevyZeroverseConfig::default()),
        ] {
            assert_eq!(
                CameraSettings::parse(config.indoor_camera.as_deref().unwrap())
                    .unwrap()
                    .lenses
                    .unwrap()
                    .probability,
                0.5
            );
        }
        for args in [
            vec!["viewer", "--headless"],
            vec!["viewer", "--editor", "false"],
        ] {
            assert!(
                studio_lens_defaults(BevyZeroverseConfig::try_parse_from(args).unwrap())
                    .indoor_camera
                    .is_none()
            );
        }
        for policy in ["{}", r#"{"lenses":{"probability":0.1}}"#] {
            let config = studio_lens_defaults(BevyZeroverseConfig {
                indoor_camera: Some(policy.into()),
                ..default()
            });
            assert_eq!(config.indoor_camera.as_deref(), Some(policy));
        }
        let explicit_pinhole = config_with_query(
            web_viewer_defaults(),
            [("indoor_camera".into(), "{}".into())],
        )
        .unwrap();
        assert!(
            CameraSettings::parse(explicit_pinhole.indoor_camera.as_deref().unwrap())
                .unwrap()
                .lenses
                .is_none()
        );
    }

    #[test]
    fn browser_resolution_is_square_and_explicit_urls_preserve_resolution() {
        let browser = web_viewer_defaults();
        assert_eq!((browser.width, browser.height), (768., 768.));
        let native = BevyZeroverseConfig::parse_from(["viewer"]);
        assert_eq!((native.width, native.height), (1920., 1080.));
        let encoded = query::encode(&browser, &Default::default());
        assert!(!encoded.contains("width="));
        assert!(!encoded.contains("height="));
        for (width, height) in [(512., 512.), (960., 540.), (768., 768.)] {
            let config = config_with_query(
                web_viewer_defaults(),
                [
                    ("width".into(), width.to_string()),
                    ("height".into(), height.to_string()),
                ],
            )
            .unwrap();
            assert_eq!((config.width, config.height), (width, height));
        }
    }

    #[test]
    fn turbo_is_only_the_web_presentation_default_and_urls_override_it() {
        assert_eq!(
            BevyZeroverseConfig::default().depth_format,
            DepthFormat::Normalized
        );
        assert_eq!(
            BevyZeroverseConfig::parse_from(["viewer"]).depth_format,
            DepthFormat::Normalized
        );
        assert_eq!(web_viewer_defaults().depth_format, DepthFormat::Turbo);
        assert_eq!(
            config_with_query(web_viewer_defaults(), [])
                .unwrap()
                .depth_format,
            DepthFormat::Turbo
        );
        for (name, format) in [
            ("Normalized", DepthFormat::Normalized),
            ("Linear", DepthFormat::Linear),
            ("Colorized", DepthFormat::Colorized),
            ("Turbo", DepthFormat::Turbo),
        ] {
            let parsed = config_with_query(
                web_viewer_defaults(),
                [("depth_format".into(), name.into())],
            )
            .unwrap();
            assert_eq!(parsed.depth_format, format);
        }
    }

    #[test]
    fn gpu_material_defaults_and_explicit_cpu_override_roundtrip() {
        assert!(BevyZeroverseConfig::default().indoor_gpu_materials);
        assert!(
            BevyZeroverseConfig::try_parse_from(["viewer"])
                .unwrap()
                .indoor_gpu_materials
        );
        assert!(
            !BevyZeroverseConfig::try_parse_from(["viewer", "--indoor-gpu-materials", "false"])
                .unwrap()
                .indoor_gpu_materials
        );
        let config = config_with_query(
            BevyZeroverseConfig::default(),
            [("indoor_gpu_materials".into(), "false".into())],
        )
        .unwrap();
        assert!(!config.indoor_gpu_materials);
        assert_eq!(
            serde_json::to_value(&config).unwrap()["indoor_gpu_materials"],
            false
        );
    }

    #[test]
    fn all_room_url_alias_resolves_to_mixed() {
        for value in ["all", "All", "ALL", "mixed", "Mixed"] {
            let config = config_with_query(
                BevyZeroverseConfig::default(),
                [("indoor_layout".into(), value.into())],
            )
            .unwrap();
            assert_eq!(config.indoor_layout, IndoorLayout::Mixed);
        }
    }

    #[test]
    fn typed_url_seed_and_cli_scene_names_are_supported() {
        let config = config_with_query(
            BevyZeroverseConfig::default(),
            [
                ("scene-type".into(), "procedural-indoor".into()),
                ("indoor_seed".into(), u64::MAX.to_string()),
                ("indoor_layout".into(), "open-office".into()),
                ("editor".into(), "false".into()),
                ("width".into(), "641".into()),
                (
                    "human_motion".into(),
                    r#"{"fraction":0.25,"frames":120}"#.into(),
                ),
            ],
        )
        .unwrap();
        assert_eq!(config.scene_type, ZeroverseSceneType::ProceduralIndoor);
        assert_eq!(config.indoor_seed, Some(u64::MAX));
        assert_eq!(config.indoor_layout, IndoorLayout::OpenOffice);
        assert!(!config.editor);
        assert_eq!(config.width, 641.0);
        assert_eq!(
            crate::human_motion::HumanMotionConfig::parse(config.human_motion.as_ref().unwrap())
                .unwrap()
                .fraction,
            0.25
        );
        assert!(config_with_query(config, [("indoor_seed".into(), "invalid".into())]).is_err());
    }
}

#[cfg(target_os = "linux")]
fn disabled_ray_features(
    solari_preview: bool,
    visible_devices: Option<&str>,
) -> Option<WgpuFeatures> {
    // NVIDIA's Vulkan driver initializes CUDA for either experimental ray
    // feature during vkCreateDevice. A capture worker or raster-only Studio
    // never invokes them. Keep Solari available for live preview switching,
    // except when the host has explicitly hidden CUDA.
    let masked = matches!(visible_devices.map(str::trim), Some("" | "-1"));
    (!solari_preview || masked).then_some(
        WgpuFeatures::EXPERIMENTAL_RAY_QUERY | WgpuFeatures::EXPERIMENTAL_RAY_TRACING_PIPELINES,
    )
}

/// Convenience entry point for the standalone viewer. Embedders can use
/// [`try_viewer_app`] to supply settings without consulting process arguments.
pub fn viewer_app(app: Option<App>, override_args: Option<BevyZeroverseConfig>) -> App {
    let config = override_args.unwrap_or_else(|| {
        #[cfg(not(target_arch = "wasm32"))]
        {
            BevyZeroverseConfig::try_from_viewer_args(std::env::args_os())
                .unwrap_or_else(|error| error.exit())
        }
        #[cfg(target_arch = "wasm32")]
        {
            parse_web_config().unwrap_or_else(|error| panic!("Invalid viewer URL: {error}"))
        }
    });
    build_viewer_app(app, config).unwrap_or_else(|error| panic!("{error}"))
}

/// Starts the browser Studio and lets its HTML launcher display configuration errors.
#[cfg(target_arch = "wasm32")]
pub fn run_web_viewer() -> Result<(), String> {
    let config = parse_web_config().map_err(|error| format!("Invalid viewer URL: {error}"))?;
    let mut app = try_viewer_app(None, config)?;
    presentation::browser::report_render_errors(&mut app);
    app.run();
    Ok(())
}

/// Build Studio with explicit settings. Configuration errors are returned
/// before initializing a device or window. On native unwind builds, a failed
/// plugin or adapter initialization discards the partially built app and
/// returns the original diagnostic. Later updates and aborts are outside this
/// boundary. The host's panic hook still runs.
pub fn try_viewer_app(app: Option<App>, args: BevyZeroverseConfig) -> Result<App, String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        // Bevy currently unwraps request_device failures inside RenderPlugin.
        // The app is moved into this closure and never reused on failure.
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            build_viewer_app(app, args)
        }))
        .map_err(startup_failure)?
    }
    #[cfg(target_arch = "wasm32")]
    build_viewer_app(app, args)
}

pub(crate) fn startup_failure(payload: Box<dyn std::any::Any + Send>) -> String {
    let detail = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("unknown panic payload");
    let requested = wgpu::Backends::from_env();
    let backend = requested.map_or_else(String::new, |b| format!(" (WGPU_BACKEND={b:?})"));
    let hint = if requested == Some(wgpu::Backends::GL) {
        " Check support for compute shaders and storage buffers, or unset WGPU_BACKEND to use the platform default."
    } else {
        ""
    };
    format!("Renderer initialization failed{backend}. {detail}{hint}")
}

fn build_viewer_app(app: Option<App>, args: BevyZeroverseConfig) -> Result<App, String> {
    args.validate_render_config()?;
    #[cfg(all(target_arch = "wasm32", feature = "human_motion"))]
    burn_human_inference::initialize_browser_runtime();

    let mut app = if let Some(original_app) = app {
        original_app
    } else {
        App::new()
    };

    info!("args: {:?}", args);
    app.insert_resource(args.clone());

    #[cfg(target_arch = "wasm32")]
    let primary_window = Some(Window {
        fit_canvas_to_parent: true,
        canvas: Some("#bevy".to_string()),
        resolution: bevy::window::WindowResolution::new(
            args.width.round() as u32,
            args.height.round() as u32,
        ),
        mode: bevy::window::WindowMode::Windowed,
        prevent_default_event_handling: true,
        title: args.name.clone(),

        #[cfg(feature = "perftest")]
        present_mode: bevy::window::PresentMode::AutoNoVsync,
        #[cfg(not(feature = "perftest"))]
        present_mode: bevy::window::PresentMode::AutoVsync,

        ..default()
    });

    #[cfg(not(target_arch = "wasm32"))]
    let primary_window = (!args.headless).then(|| Window {
        // Apply startup fullscreen before the first rendered frame. Creating the
        // window at its requested size first gives winit a windowed size to restore.
        mode: bevy::window::WindowMode::Windowed,
        prevent_default_event_handling: false,
        resolution: bevy::window::WindowResolution::new(
            if args.editor {
                args.width.max(1200.).round() as u32
            } else {
                args.width.round() as u32
            },
            if args.editor {
                args.height.max(800.).round() as u32
            } else {
                args.height.round() as u32
            },
        ),
        title: args.name.clone(),
        #[cfg(feature = "perftest")]
        present_mode: bevy::window::PresentMode::AutoNoVsync,
        #[cfg(not(feature = "perftest"))]
        present_mode: bevy::window::PresentMode::AutoVsync,

        ..default()
    });

    app.insert_resource(ClearColor(Color::srgba(0.0, 0.0, 0.0, 0.0)));
    // Bound native interactive uploads. Capture workers wait for complete assets.
    // On Bevy 0.19.1/WebGPU, throttled uploads left entire material groups missing
    // even after pipeline compilation settled. Keep Bevy's default upload policy
    // on Wasm; paired RGB/semantic browser fixtures cover this regression.
    if !args.image_copiers && !cfg!(target_arch = "wasm32") {
        app.insert_resource(bevy::render::render_asset::RenderAssetBytesPerFrame::new(
            32 * 1024 * 1024,
        ));
    }

    let winit_plugin = WinitPlugin {
        run_on_any_thread: true,
    };

    let default_plugins = DefaultPlugins
        .set(AssetPlugin {
            meta_check: bevy::asset::AssetMetaCheck::Never,
            unapproved_path_mode: bevy::asset::UnapprovedPathMode::Allow,
            ..default()
        })
        .set(ImagePlugin::default_nearest())
        .set(RenderPlugin {
            // Offscreen applications can exit immediately after their last frame.
            // Finish compilation on the render thread so asynchronous compiler
            // tasks cannot retain Vulkan devices beyond application teardown.
            synchronous_pipeline_compilation: !cfg!(target_arch = "wasm32")
                && (args.image_copiers || args.headless),
            render_creation: RenderCreation::Automatic(Box::new(WgpuSettings {
                #[cfg(target_os = "linux")]
                disabled_features: disabled_ray_features(
                    cfg!(feature = "solari") && !args.headless && !args.image_copiers,
                    std::env::var("CUDA_VISIBLE_DEVICES").ok().as_deref(),
                ),
                memory_hints: if args.image_copiers {
                    wgpu::MemoryHints::MemoryUsage
                } else {
                    wgpu::MemoryHints::Performance
                },
                features: if cfg!(target_arch = "wasm32") {
                    WgpuFeatures::empty()
                } else {
                    WgpuFeatures::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
                },
                ..Default::default()
            })),
            ..Default::default()
        })
        .set(winit_plugin);

    let default_plugins = default_plugins.set(viewer_window_plugin(primary_window));

    // Offscreen capture uses image targets and does not need a hidden window or
    // winit's process-global event loop. This also permits sequential capture
    // apps and workers without a display server.
    #[cfg(not(target_arch = "wasm32"))]
    let default_plugins = if args.headless {
        default_plugins.disable::<WinitPlugin>()
    } else {
        default_plugins
    };

    let default_plugins = if bevy::log::tracing::dispatcher::has_been_set() {
        default_plugins.disable::<bevy::log::LogPlugin>()
    } else {
        default_plugins
    };
    app.add_plugins(default_plugins);
    #[cfg(not(any(target_arch = "wasm32", target_os = "macos")))]
    if !args.image_copiers && !args.headless {
        shutdown::install(&mut app);
    }
    #[cfg(target_arch = "wasm32")]
    if args.editor && !args.headless {
        // WebGPU runs on the same thread. Bevy's previous render timestamp
        // can predate a long browser pause or cold shader compilation. Use
        // TimePlugin's current update clock so that interval cannot expire
        // a worker job started only after the browser returned.
        app.world_mut()
            .remove_resource::<bevy::time::TimeReceiver>();
        presentation::browser::install(&mut app);
    }
    crate::render::lighting::install_preview(&mut app, &args);
    if !args.headless {
        app.add_plugins(display::DisplayPlugin);
        #[cfg(target_arch = "wasm32")]
        presentation::browser::signal_first_frame(&mut app, args.initialize_scene);
        #[cfg(not(target_arch = "wasm32"))]
        if args.kiosk {
            app.add_systems(
                PostUpdate,
                presentation::finish_closing_window.after(bevy::camera::CameraUpdateSystems),
            );
        }
    }

    if args.image_copiers
        && args.scene_type == ZeroverseSceneType::ProceduralIndoor
        && args.indoor_quality == crate::scene::procedural_indoor::IndoorQuality::Portable
    {
        warn!(
            "Portable indoor capture explicitly disables shadows, GI, SSAO, bloom and refraction; use the default Auto quality for full-quality datasets"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    if args.headless {
        // Preserve App::run() for the standalone headless viewer. Dataset
        // workers replace this runner with their request-driven runner.
        app.add_plugins(bevy::app::ScheduleRunnerPlugin::run_loop(
            std::time::Duration::from_millis(1),
        ));
    }

    if args.image_copiers {
        app.add_plugins(io::image_copy::ImageCopyPlugin);
        app.add_plugins(io::prepass_copy::PrepassCopyPlugin);
    }

    #[cfg(feature = "viewer")]
    app.add_plugins(MinimalPanOrbitCameraPlugin);
    #[cfg(feature = "viewer")]
    app.add_systems(
        PreUpdate,
        orbit::input
            .after(bevy::input::InputSystems)
            .before(PanOrbitCamera::update_camera_positions),
    );

    #[cfg(feature = "viewer")]
    if args.editor && !args.headless {
        // Register config and the enum fields exposed by Scene Studio
        // when the config definition changes.
        app.register_type::<BevyZeroverseConfig>();
        app.register_type::<DepthFormat>();
        app.register_type::<PlaybackMode>();
        app.register_type::<RenderMode>();
        app.register_type::<ZeroverseSceneType>();
        app.register_type::<IndoorLayout>();
        app.register_type::<crate::scene::procedural_indoor::IndoorQuality>();

        app.add_plugins(editor::EditorPlugin);
        app.init_resource::<inspector::State>()
            .add_systems(Update, inspector::panel.after(editor::update));
    }

    if args.press_esc_close {
        app.add_systems(Update, press_esc_close);
    }

    app.add_plugins(BevyZeroversePlugin);

    app.insert_resource(args.render_mode);

    app.insert_resource(DefaultZeroverseCamera {
        resolution: UVec2::new(args.width as u32, args.height as u32).into(),
    });

    app.add_systems(PostStartup, (settings::synchronize, setup_scene).chain());
    app.add_systems(
        First,
        settings::synchronize.before(crate::asset::AssetDemandSet),
    );

    if args.keybinds {
        app.add_systems(
            PreUpdate,
            press_m_shuffle_materials_and_meshes.after(bevy::input::InputSystems),
        );
    }

    #[cfg(feature = "viewer")]
    {
        app.add_systems(PreUpdate, setup_material_grid);
        app.add_systems(
            PostUpdate,
            setup_camera
                .in_set(EditorCameraSetup)
                .before(bevy::camera::CameraUpdateSystems),
        );
        if !args.headless {
            camera_grid::install(&mut app);
            studio_shadows::install(&mut app);
            if args.kiosk && args.editor && !args.image_copiers {
                studio_shadows::cascades::install(&mut app);
                presentation::kiosk::install(&mut app);
            }
        }
    }

    app.add_systems(Update, rotate_scene);

    app.add_systems(PostUpdate, regenerate_scene_system);

    Ok(app)
}

fn viewer_window_plugin(primary_window: Option<Window>) -> WindowPlugin {
    WindowPlugin {
        // Capture workers have no window; interactive viewers should exit when
        // their primary window closes, including through the window manager.
        exit_condition: if primary_window.is_some() {
            bevy::window::ExitCondition::OnPrimaryClosed
        } else {
            bevy::window::ExitCondition::DontExit
        },
        primary_window,
        primary_cursor_options: None,
        close_when_requested: true,
    }
}

#[cfg(test)]
mod window_lifecycle_tests {
    use super::*;
    use bevy::window::{PrimaryWindow, WindowCloseRequested};

    #[test]
    fn primary_window_close_exits_even_with_an_auxiliary_window() {
        let mut app = App::new();
        app.add_plugins(viewer_window_plugin(Some(Window::default())));
        let primary = app
            .world_mut()
            .query_filtered::<Entity, With<PrimaryWindow>>()
            .single(app.world())
            .unwrap();
        let auxiliary = app.world_mut().spawn(Window::default()).id();
        app.update();
        assert!(app.should_exit().is_none());

        app.world_mut()
            .write_message(WindowCloseRequested { window: primary });
        app.update();
        // Bevy marks the window as closing, then despawns it on the next frame.
        app.update();

        assert!(app.world().get_entity(primary).is_err());
        assert!(app.world().get::<Window>(auxiliary).is_some());
        assert_eq!(app.should_exit(), Some(AppExit::Success));
    }

    #[cfg(all(feature = "viewer", not(target_arch = "wasm32")))]
    mod native_escape {
        use super::*;
        use bevy::input_focus::{FocusCause, InputFocus, InputFocusPlugin};
        use bevy::window::ClosingWindow;

        fn viewer(config: BevyZeroverseConfig) -> (App, Entity) {
            let mut app = App::new();
            if config.kiosk {
                app.add_systems(PostUpdate, presentation::finish_closing_window);
            }
            app.add_plugins((
                viewer_window_plugin(Some(Window::default())),
                InputFocusPlugin,
            ))
            .insert_resource(config)
            .init_resource::<ButtonInput<KeyCode>>()
            .add_systems(Update, press_esc_close);
            let primary = app
                .world_mut()
                .query_filtered::<Entity, With<PrimaryWindow>>()
                .single(app.world())
                .unwrap();
            app.update();
            assert_eq!(app.world().resource::<InputFocus>().get(), Some(primary));
            (app, primary)
        }

        fn escape(app: &mut App) {
            let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            keys.reset(KeyCode::Escape);
            keys.press(KeyCode::Escape);
            app.update();
        }

        #[test]
        fn one_press_closes_the_kiosk_via_the_window_lifecycle() {
            for fullscreen in [true, false] {
                let mut config = presentation::parse_cli(["viewer", "--kiosk"]).unwrap();
                config.fullscreen = fullscreen;
                let (mut app, primary) = viewer(config);
                let other = app.world_mut().spawn(Window::default()).id();
                let camera = app.world_mut().spawn(Camera::default()).id();
                let popup = app.world_mut().spawn(Window::default()).id();
                app.world_mut()
                    .write_message(WindowCloseRequested { window: popup });
                app.update();
                assert!(app.world().get::<Window>(primary).unwrap().visible);
                assert!(app.world().get::<Camera>(camera).unwrap().is_active);
                if !fullscreen {
                    let widget = app.world_mut().spawn_empty().id();
                    app.world_mut()
                        .resource_mut::<InputFocus>()
                        .set(widget, FocusCause::Navigated);
                }
                escape(&mut app);
                assert!(app.world().get::<ClosingWindow>(primary).is_some());
                assert!(!app.world().get::<Window>(primary).unwrap().visible);
                assert!(!app.world().get::<Camera>(camera).unwrap().is_active);
                assert!(app.world().get::<ClosingWindow>(other).is_none());
                assert_eq!(
                    app.world().resource::<BevyZeroverseConfig>().fullscreen,
                    fullscreen
                );
                assert!(app.should_exit().is_none());

                app.world_mut()
                    .resource_mut::<ButtonInput<KeyCode>>()
                    .clear();
                let late_camera = app.world_mut().spawn(Camera::default()).id();
                app.update();
                assert!(app.world().get_entity(primary).is_err());
                assert!(!app.world().get::<Camera>(late_camera).unwrap().is_active);
                assert!(app.world().get::<Window>(other).is_some());
                assert_eq!(app.should_exit(), Some(AppExit::Success));
            }
        }

        #[test]
        fn ordinary_studio_keeps_widget_and_fullscreen_escape_before_closing() {
            let (mut app, primary) =
                viewer(presentation::parse_cli(["viewer", "--fullscreen"]).unwrap());
            let widget = app.world_mut().spawn_empty().id();
            app.world_mut()
                .resource_mut::<InputFocus>()
                .set(widget, FocusCause::Navigated);
            escape(&mut app);
            assert!(app.world().resource::<BevyZeroverseConfig>().fullscreen);
            assert!(app.world().get::<ClosingWindow>(primary).is_none());

            app.world_mut()
                .resource_mut::<InputFocus>()
                .set(primary, FocusCause::Navigated);
            escape(&mut app);
            assert!(!app.world().resource::<BevyZeroverseConfig>().fullscreen);
            assert!(app.world().get::<ClosingWindow>(primary).is_none());
            escape(&mut app);
            assert!(app.world().get::<ClosingWindow>(primary).is_some());
        }
    }

    #[test]
    fn headless_app_stays_alive_without_windows() {
        let mut app = App::new();
        app.add_plugins(viewer_window_plugin(None));
        for _ in 0..3 {
            app.update();
            assert!(app.should_exit().is_none());
        }
    }
}

#[cfg(feature = "viewer")]
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct EditorCameraSetup;

#[derive(Component, Debug, Reflect)]
struct MaterialGridCameraMarker;

#[cfg(feature = "viewer")]
#[derive(Clone, PartialEq)]
struct CameraSettingsSnapshot {
    camera_grid: bool,
    room_schematic: bool,
    scene_type: ZeroverseSceneType,
    orbit_smoothness: f32,
    pan_smoothness: f32,
    zoom_smoothness: f32,
}

#[cfg(feature = "viewer")]
fn setup_camera(
    args: Res<BevyZeroverseConfig>,
    mut commands: Commands,
    windows: Query<(), With<Window>>,
    mut material_grid_cameras: Query<
        &mut Camera,
        (With<MaterialGridCameraMarker>, Without<EditorCameraMarker>),
    >,
    mut editor_cameras: Query<
        (Entity, &mut PanOrbitCamera, Option<&mut Camera>),
        With<EditorCameraMarker>,
    >,
    room_settings: Res<ZeroverseRoomSettings>,
    mut previous_settings: Local<Option<CameraSettingsSnapshot>>,
) {
    // A windowless capture app can inspect interactive scheduling without a
    // primary surface. Do not create an editor view targeting a missing window.
    if args.headless || windows.is_empty() {
        return;
    }

    let current_settings = CameraSettingsSnapshot {
        camera_grid: args.camera_grid,
        room_schematic: args.room_schematic,
        scene_type: args.scene_type.clone(),
        orbit_smoothness: args.orbit_smoothness,
        pan_smoothness: args.pan_smoothness,
        zoom_smoothness: args.zoom_smoothness,
    };

    if previous_settings.as_ref() == Some(&current_settings) {
        return;
    }
    *previous_settings = Some(current_settings);

    // A dedicated UI view keeps controls and capture images alive while the costly
    // editor scene view is disabled. Grid letterboxing has an opaque backdrop.
    let clear = if args.camera_grid || args.room_schematic {
        ClearColorConfig::Custom(Color::srgb(0.025, 0.028, 0.032))
    } else {
        // The UI camera has an LDR intermediate, while the editor uses HDR.
        // Loading the UI intermediate cannot preserve the editor's separate
        // buffer. Clear transparently and blend into the final window instead.
        ClearColorConfig::Custom(Color::NONE)
    };
    if let Ok(mut ui_camera) = material_grid_cameras.single_mut() {
        ui_camera.clear_color = clear;
    } else {
        commands.spawn((
            Camera2d,
            Camera {
                // Keep UI above the editor and its optional pose overlay.
                order: 2,
                clear_color: clear,
                output_mode: bevy::camera::CameraOutputMode::Write {
                    blend_state: Some(bevy::render::render_resource::BlendState::ALPHA_BLENDING),
                    clear_color: ClearColorConfig::None,
                },
                ..default()
            },
            bevy::render::view::Msaa::Off,
            // UI nodes target this camera independently of world render layers.
            // A window-sized orthographic view otherwise sees the whole room.
            bevy::camera::visibility::RenderLayers::none(),
            studio_shadows::Studio2dCamera,
            MaterialGridCameraMarker,
            bevy::ui::IsDefaultUiCamera,
            Name::new("viewer_ui_camera"),
        ));
    }

    if args.camera_grid || args.room_schematic {
        if let Ok((_entity, _pan, Some(mut camera))) = editor_cameras.single_mut() {
            camera.is_active = false;
        }
        return;
    }

    if let Ok((_, mut pan, Some(mut camera))) = editor_cameras.single_mut() {
        camera.is_active = true;

        orbit::smoothing(&mut pan, &args);
    } else {
        let radius = match args.scene_type {
            ZeroverseSceneType::Room | ZeroverseSceneType::SemanticRoom => {
                (match room_settings.room_size {
                    ScaleSampler::Bounded(_min, max) => max.max_element(),
                    ScaleSampler::Exact(size) => size.max_element(),
                }) * 2.0
            }
            _ => 3.5,
        };

        let yaw = match args.scene_type {
            ZeroverseSceneType::Room | ZeroverseSceneType::SemanticRoom => 0.8,
            _ => 0.0,
        };

        let pitch = match args.scene_type {
            ZeroverseSceneType::Room | ZeroverseSceneType::SemanticRoom => 0.8,
            _ => 0.0,
        };

        commands.spawn((
            EditorCameraMarker {
                transform: Some(orbit::transform(Vec3::ZERO, yaw, pitch, radius)),
            },
            orbit::controller(radius, &args),
            orbit::transform(Vec3::ZERO, yaw, pitch, radius),
        ));
    }
}

#[derive(Component)]
pub struct CameraGrid;

#[derive(Component)]
pub struct CameraGridMarker;

#[cfg(feature = "viewer")]
#[derive(Component)]
pub(crate) struct CameraGridSource(pub(crate) Entity);

#[derive(Component)]
pub struct MaterialGrid;

#[cfg(feature = "viewer")]
fn setup_material_grid(
    mut commands: Commands,
    args: Res<BevyZeroverseConfig>,
    standard_materials: Res<Assets<StandardMaterial>>,
    zeroverse_materials: Res<ZeroverseMaterials>,
    material_grids: Query<Entity, With<MaterialGrid>>,
    mut materials_loaded: MessageReader<MaterialsLoadedEvent>,
) {
    if materials_loaded.is_empty() {
        return;
    }
    materials_loaded.clear();

    if !material_grids.is_empty() {
        commands.entity(material_grids.single().unwrap()).despawn();
    }

    if args.material_grid {
        let material_count = zeroverse_materials.materials.len();
        let rows = (material_count as f32).sqrt().ceil() as u16;
        let cols = (material_count as f32 / rows as f32).ceil() as u16;

        commands
            .spawn((
                MaterialGrid,
                Name::new("material_grid"),
                Node {
                    display: Display::Grid,
                    width: Val::Percent(100.0),
                    height: Val::Percent(100.0),
                    grid_template_columns: RepeatedGridTrack::flex(cols, 1.0),
                    grid_template_rows: RepeatedGridTrack::flex(rows, 1.0),
                    ..default()
                },
            ))
            .with_children(|builder| {
                for material in &zeroverse_materials.materials {
                    let base_color_texture = standard_materials
                        .get(material)
                        .unwrap()
                        .base_color_texture
                        .clone()
                        .unwrap_or_default();

                    builder.spawn(ImageNode {
                        image: base_color_texture,
                        ..default()
                    });
                }
            });
    }
}

fn setup_scene(
    args: Res<BevyZeroverseConfig>,
    mut regenerate_event: MessageWriter<RegenerateSceneEvent>,
) {
    if args.initialize_scene {
        regenerate_event.write(RegenerateSceneEvent);
    } else {
        info!("skipping scene initialization.");
    }
}

#[allow(clippy::too_many_arguments)]
fn regenerate_scene_system(
    args: Res<BevyZeroverseConfig>,
    sampler: Option<Res<crate::sample::SamplerState>>,
    indoor: Option<Res<crate::scene::procedural_indoor::IndoorGenerationStatus>>,
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mut regenerate_stopwatch: Local<Stopwatch>,
    #[cfg(feature = "viewer")] mut editor_actions: Option<ResMut<editor::Actions>>,
    #[cfg(feature = "viewer")] input_capture: Option<Res<editor::EditorInputCapture>>,
    mut regenerate_event: MessageWriter<RegenerateSceneEvent>,
) {
    if sampler.is_some_and(|state| state.enabled) {
        return;
    }
    // The interactive indoor sequence raises the ordinary regeneration event
    // only when its exact successor is prepared. Manual R still works below.
    let timed = args.regenerate_ms > 0
        && (args.headless || args.scene_type != ZeroverseSceneType::ProceduralIndoor);
    if timed {
        regenerate_stopwatch.tick(time.delta());
    } else {
        regenerate_stopwatch.reset();
    }

    let due = timed
        && regenerate_stopwatch.elapsed().as_millis() >= args.regenerate_ms as u128
        && !indoor.is_some_and(|status| status.busy());
    #[cfg(feature = "viewer")]
    let typing = input_capture.is_some_and(|input| input.keyboard);
    #[cfg(not(feature = "viewer"))]
    let typing = false;
    let manual = args.keybinds && !typing && keys.just_pressed(KeyCode::KeyR);

    if manual || due {
        #[cfg(feature = "viewer")]
        if manual {
            if let Some(actions) = &mut editor_actions {
                actions.0.push(editor::Action::Next);
                regenerate_stopwatch.reset();
                return;
            }
        }
        regenerate_event.write(RegenerateSceneEvent);
        regenerate_stopwatch.reset();
    }
}

fn rotate_scene(
    time: Res<Time>,
    args: Res<BevyZeroverseConfig>,
    sampler: Option<Res<crate::sample::SamplerState>>,
    mut scene_roots: Query<&mut Transform, With<ZeroverseSceneRoot>>,
) {
    if args.yaw_speed == 0.0 || sampler.is_some_and(|state| state.enabled) {
        return;
    }

    for mut transform in scene_roots.iter_mut() {
        let delta_rot = args.yaw_speed * time.delta_secs();
        if delta_rot == 0.0 {
            continue;
        }
        transform.rotate(Quat::from_rotation_y(delta_rot));
    }
}

fn press_m_shuffle_materials_and_meshes(
    keys: Res<ButtonInput<KeyCode>>,
    #[cfg(feature = "viewer")] input_capture: Option<Res<editor::EditorInputCapture>>,
    mut shuffle_material_events: MessageWriter<ShuffleMaterialsEvent>,
    mut shuffle_meshes_events: MessageWriter<ShuffleMeshesEvent>,
) {
    #[cfg(feature = "viewer")]
    if input_capture.is_some_and(|input| input.keyboard) {
        return;
    }
    if keys.just_pressed(KeyCode::KeyM) {
        shuffle_material_events.write(ShuffleMaterialsEvent);
        shuffle_meshes_events.write(ShuffleMeshesEvent);
    }
}

fn press_esc_close(
    keys: Res<ButtonInput<KeyCode>>,
    mut config: ResMut<BevyZeroverseConfig>,
    #[cfg(feature = "viewer")] focus: Option<Res<bevy::input_focus::InputFocus>>,
    primary: Query<Entity, With<bevy::window::PrimaryWindow>>,
    mut close: MessageWriter<bevy::window::WindowCloseRequested>,
    mut exit: MessageWriter<AppExit>,
) {
    if !keys.just_pressed(KeyCode::Escape) {
        return;
    }
    let native_window = if !cfg!(target_arch = "wasm32") && !config.headless {
        primary.single().ok()
    } else {
        None
    };
    // Escape ends a native kiosk presentation. In the ordinary Studio, a
    // widget can own Escape, and fullscreen gets the first press.
    if !config.kiosk || native_window.is_none() {
        #[cfg(feature = "viewer")]
        if focus
            .and_then(|focus| focus.get())
            .is_some_and(|entity| Some(entity) != native_window)
        {
            return;
        }
        if config.fullscreen {
            config.fullscreen = false;
            return;
        }
    }
    if let Some(window) = native_window {
        close.write(bevy::window::WindowCloseRequested { window });
    } else {
        exit.write(AppExit::Success);
    }
}

#[cfg(all(test, feature = "viewer"))]
mod viewer_tests;
