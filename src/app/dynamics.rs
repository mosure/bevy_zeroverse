//! Resolve the indoor scene preset before planning. Explicit policy fields override
//! the preset, including zero probabilities. A JSON false disables a motion group.
use super::BevyZeroverseConfig;
use crate::{
    human_motion::HumanMotionConfig,
    scene::procedural_indoor::{appearance::AppearanceSettings, motion::IndoorMotionConfig},
};
use serde_json::Value;

const HUMAN: &str = r#"{"engine":"procedural","fraction":0.7}"#;
const OBJECTS: &str = r#"{"supported_person_fraction":0,"screen_change_fraction":0.45,"light_change_fraction":0.25,"prop_pickup_fraction":0.32,"desk_fan_fraction":0.5,"window_sash_fraction":0.22,"operation_return_fraction":0.4,"projection_screen_fraction":0.25,"teaching_board_fraction":0.18,"washer_spin_fraction":0.45}"#;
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
        human(self.dynamic_scene, self.human_motion.as_deref())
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
