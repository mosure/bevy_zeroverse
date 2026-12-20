//! Match room controls between the CPU planner and the capture benchmark.
//! Optional overrides preserve the selected preset, including kiosk optics.
use bevy_zeroverse::{app::BevyZeroverseConfig, scene::procedural_indoor::layout::IndoorLayout};

#[derive(clap::Args)]
pub struct RoomOptions {
    /// Room program. Defaults to the selected preset's mixed distribution.
    #[arg(long, visible_alias = "indoor-layout", value_enum)]
    layout: Option<IndoorLayout>,
    /// Probability of secondary props and vegetation in [0, 1].
    #[arg(long, visible_alias = "indoor-density")]
    density: Option<f32>,
    /// Attendance in [0, 1]. Zero disables people.
    #[arg(long, visible_alias = "indoor-human-density")]
    human_density: Option<f32>,
    /// Camera, lens, native resolution and multi-view policy JSON.
    #[arg(long)]
    indoor_camera: Option<String>,
    /// Material, illumination and sensor policy JSON.
    #[arg(long)]
    indoor_appearance: Option<String>,
    /// Table clutter policy JSON.
    #[arg(long)]
    indoor_clutter: Option<String>,
    /// Use the viewer's people, furnishing and sensor motion defaults.
    #[arg(long, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    dynamic_scene: Option<bool>,
    /// Furnishing, screen and light motion policy JSON.
    #[arg(long)]
    indoor_motion: Option<String>,
}

impl RoomOptions {
    pub fn apply(&self, mut config: BevyZeroverseConfig) -> BevyZeroverseConfig {
        config.indoor_layout = self.layout.unwrap_or(config.indoor_layout);
        config.indoor_density = self.density.unwrap_or(config.indoor_density);
        config.indoor_human_density = self.human_density.unwrap_or(config.indoor_human_density);
        config.dynamic_scene = self.dynamic_scene.unwrap_or(config.dynamic_scene);
        config.indoor_camera = self.indoor_camera.clone().or(config.indoor_camera);
        config.indoor_appearance = self.indoor_appearance.clone().or(config.indoor_appearance);
        config.indoor_clutter = self.indoor_clutter.clone().or(config.indoor_clutter);
        config.indoor_motion = self.indoor_motion.clone().or(config.indoor_motion);
        config
    }
}
