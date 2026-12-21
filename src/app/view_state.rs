//! Serializable studio state, independent of widgets and render schedules.
use bevy::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Page {
    #[default]
    Scene,
    Cameras,
    Appearance,
    People,
    View,
    Advanced,
}
impl Page {
    pub const ALL: [Self; 6] = [
        Self::Scene,
        Self::Cameras,
        Self::Appearance,
        Self::People,
        Self::View,
        Self::Advanced,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Self::Scene => "Scene",
            Self::Cameras => "Cameras",
            Self::Appearance => "Appearance",
            Self::People => "People & motion",
            Self::View => "View & playback",
            Self::Advanced => "Capture & tools",
        }
    }
    pub fn intro(self) -> &'static str {
        match self {
            Self::Scene => "Choose a room, then tune its furnishings and variation.",
            Self::Cameras => "Place views, choose lenses, then plan their movement.",
            Self::Appearance => "Tune materials, lighting and RGB camera augmentation.",
            Self::People => {
                "People, furniture and portable-item motion. Every animation is optional."
            }
            Self::View => "Preview annotations, overlays and time. These controls update live.",
            Self::Advanced => "Capture dimensions, export policies and configuration tools.",
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ViewState {
    pub version: u32,
    pub page: Page,
    pub collapsed: bool,
    /// F1 presents the selected viewport edge to edge, preserving the controls underneath.
    pub viewport_only: bool,
    pub expanded: std::collections::BTreeSet<String>,
    /// Explicitly closed default-open Studio groups. Empty in old links.
    #[serde(skip_serializing_if = "std::collections::BTreeSet::is_empty")]
    pub closed_sections: std::collections::BTreeSet<String>,
    pub progress: f32,
    pub direction: f32,
    /// Curve to resume from a paused or scrubbed Studio view. Old paused links use Loop.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub paused_curve: Option<crate::camera::PlaybackMode>,
    pub flow_interval: f32,
    pub flow_scale: f32,
    /// Kiosk preview only. Captures sample the exact recorded switch times.
    pub fade_light_switches: bool,
    pub camera: Option<CameraPose>,
    pub scene_rotation: Option<[f32; 4]>,
    /// Unapplied controls travel with the link without changing the rendered scene.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pending: Option<Value>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraPose {
    pub focus: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub radius: f32,
    pub fov: f32,
}
impl Default for ViewState {
    fn default() -> Self {
        Self {
            version: 1,
            page: Page::Scene,
            collapsed: false,
            viewport_only: false,
            expanded: default(),
            closed_sections: default(),
            progress: 0.,
            direction: 1.,
            paused_curve: None,
            flow_interval: 0.05,
            flow_scale: 32.,
            fade_light_switches: false,
            camera: None,
            scene_rotation: None,
            pending: None,
        }
    }
}
impl ViewState {
    pub fn parse(s: &str) -> Result<Self, String> {
        let v: Self = serde_json::from_str(s).map_err(|e| e.to_string())?;
        v.validate()?;
        Ok(v)
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.version != 1
            || !(0.0..=1.0).contains(&self.progress)
            || ![-1., 1.].contains(&self.direction)
            || self.paused_curve == Some(crate::camera::PlaybackMode::Still)
            || !(0.005..=0.5).contains(&self.flow_interval)
            || !(1.0..=256.).contains(&self.flow_scale)
        {
            return Err("Invalid viewer state version, time or flow settings".into());
        }
        if self.scene_rotation.is_some_and(|r| {
            !Quat::from_array(r).is_finite()
                || (Quat::from_array(r).length_squared() - 1.).abs() > 0.01
        }) {
            return Err("Invalid scene rotation".into());
        }
        if self.camera.as_ref().is_some_and(|c| {
            !c.focus.iter().all(|f| f.is_finite())
                || !c.yaw.is_finite()
                || !c.pitch.is_finite()
                || !(0.01..=10000.).contains(&c.radius)
                || !(0.05..=3.05).contains(&c.fov)
        }) {
            return Err("Invalid editor camera".into());
        }
        Ok(())
    }
}
