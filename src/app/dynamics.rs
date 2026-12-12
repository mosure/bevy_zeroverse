//! Resolve the indoor scene preset before planning. Explicit policy fields override
//! the preset, including zero probabilities. A JSON false disables a motion group.
use super::BevyZeroverseConfig;
use crate::{
    human_motion::HumanMotionConfig,
    scene::procedural_indoor::{appearance::AppearanceSettings, motion::IndoorMotionConfig},
};
use serde_json::Value;

pub(crate) const KIOSK_DYNAMIC_PEOPLE_DENSITY: f32 = 0.55;

const HUMAN: &str = r#"{"engine":"procedural","fraction":0.95,"max_actors":12,"locomotion_fraction":0.92,"energetic_fraction":0.28,"sequence_fraction":0.3}"#;
const OBJECTS: &str = r#"{
    "supported_person_fraction":0, "max_mechanisms":48,
    "chair_fraction":0.98, "chair_travel_m":1.5, "chair_swivel_degrees":120,
    "prop_fraction":0.88, "prop_travel_m":0.62, "prop_rotation_degrees":125,
    "prop_pickup_fraction":0, "prop_lift_m":0.24,
    "cart_fraction":0.96, "cart_travel_m":1.85, "reposition_return_fraction":0.85,
    "door_fraction":0.92, "cabinet_fraction":0.82, "covering_fraction":0.95,
    "covering_return_fraction":0.9,
    "operation_return_fraction":0.72, "window_sash_fraction":0.38,
    "projection_screen_fraction":0.40, "teaching_board_fraction":0.32,
    "screen_change_fraction":0.45, "screen_followup_fraction":0.80, "light_change_fraction":0.25,
    "desk_fan_fraction":0.6, "washer_spin_fraction":0.45
}"#;
const APPEARANCE: &str = r#"{"sensor":{"probability":0.25}}"#;

fn resolve<T>(
    dynamic: bool,
    raw: Option<&str>,
    preset: &str,
    parse: impl Fn(&str) -> Result<T, String>,
) -> Result<Option<T>, String> {
    let raw = raw.map(str::trim);
    if !dynamic {
        return raw.map(parse).transpose();
    }
    let Some(raw) = raw else {
        return parse(preset).map(Some);
    };
    let mut value: Value = serde_json::from_str(preset).expect("valid indoor preset");
    super::merge_config_fields(
        &mut value,
        &serde_json::from_str(raw).map_err(|e| e.to_string())?,
    );
    parse(&value.to_string()).map(Some)
}

pub(crate) fn human(dynamic: bool, raw: Option<&str>) -> Result<Option<HumanMotionConfig>, String> {
    if raw.is_some_and(|s| s.trim() == "false") {
        return Ok(None);
    }
    resolve(dynamic, raw, HUMAN, HumanMotionConfig::parse)
}

pub(crate) fn objects(
    dynamic: bool,
    raw: Option<&str>,
    people: Option<&str>,
) -> Result<Option<IndoorMotionConfig>, String> {
    if raw.is_some_and(|s| s.trim() == "false") {
        return Ok(None);
    }
    let mut policy = resolve(dynamic, raw, OBJECTS, IndoorMotionConfig::parse)?;
    // Occupied seats and exercise stations can independently select a person.
    // An explicit people opt-out must cover both selection paths.
    if let Some(policy) = policy
        .as_mut()
        .filter(|_| people.is_some_and(|s| s.trim() == "false"))
    {
        policy.supported_person_fraction = 0.;
    }
    Ok(policy)
}

pub(crate) fn appearance(
    dynamic: bool,
    raw: Option<&str>,
) -> Result<Option<AppearanceSettings>, String> {
    resolve(dynamic, raw, APPEARANCE, AppearanceSettings::parse)
}

impl BevyZeroverseConfig {
    /// Effective people policy, including the fast CPU engine inherited by a dynamic room.
    pub fn effective_human_motion(&self) -> Result<Option<HumanMotionConfig>, String> {
        human(self.dynamic_scene, self.human_motion.as_deref())?
            .map(|policy| {
                let duration = if policy.fit_room_duration {
                    self.indoor_camera
                        .as_deref()
                        .map(crate::scene::procedural_indoor::cameras::CameraSettings::parse)
                        .transpose()?
                        .and_then(|camera| camera.duration_seconds)
                } else {
                    None
                };
                policy.for_room_duration(duration)
            })
            .transpose()
    }

    /// Effective furnishing, screen and lighting policy.
    pub fn effective_indoor_motion(&self) -> Result<Option<IndoorMotionConfig>, String> {
        objects(
            self.dynamic_scene,
            self.indoor_motion.as_deref(),
            self.human_motion.as_deref(),
        )
    }

    /// Effective material, illumination and RGB sensor settings.
    pub fn effective_indoor_appearance(&self) -> Result<Option<AppearanceSettings>, String> {
        appearance(self.dynamic_scene, self.indoor_appearance.as_deref())
    }
}
