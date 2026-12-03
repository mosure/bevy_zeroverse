//! Optional procedural and text-conditioned motion. Planning and metadata never load a model.
//! Runtime inference is gated by the `human_motion` Cargo feature and configuration.
#[cfg(feature = "human_motion")]
mod contact;
mod navigation;
pub mod planning;
pub use navigation::NavigationRecipe;
mod prompts;
pub use prompts::{
    ActionPhase, Family as MotionFamily, PromptRecipe, PromptSamplingConfig, PROMPT_PROGRAM_VERSION,
};
#[cfg(feature = "human_motion")]
mod runtime;
#[cfg(all(
    feature = "human_motion",
    feature = "solari",
    not(target_arch = "wasm32")
))]
pub(crate) use runtime::MotionPart;
#[cfg(feature = "human_motion")]
mod skin;
#[cfg(feature = "human_motion")]
mod temporal;
pub mod validation;
#[cfg(feature = "human_motion")]
pub use runtime::{HumanMotionClips, HumanMotionPlugin};

use bevy::prelude::*;
use burn_human_motion::{MotionRequest, Waypoint};
use serde::{Deserialize, Serialize};

pub const MAX_CLIP_FRAMES: usize = 1200;
pub const POSE_HZ: f32 = 20.;
pub const MIN_WALK_METRES: f32 = 1.2;
pub const MAX_WALK_METRES: f32 = 75.0;

/// Immutable policy captured when a scene is requested. Editing a viewer slider
/// must not cancel inference, reload models or replace the active actors.
#[derive(Component, Clone, Default)]
#[cfg_attr(not(feature = "human_motion"), allow(dead_code))]
pub(crate) struct SceneMotionPolicy(pub Option<String>);

/// Motion source for an enabled people policy. Existing policies select ARDY.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HumanMotionEngine {
    #[default]
    Ardy,
    #[serde(alias = "fast")]
    Procedural,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HumanMotionConfig {
    pub engine: HumanMotionEngine,
    /// Fraction of eligible people, rounded up and capped by max_actors.
    /// Fitted bike and mat users retain their station contacts.
    pub fraction: f32,
    /// Share of selected actors assigned room travel with the default family weights.
    pub locomotion_fraction: f32,
    /// Total horizontal metres along an automatic walking route, including turns.
    /// Within this interval the sampler chooses a pace appropriate to the clip duration.
    pub travel_distance_m: [f32; 2],
    /// Share of feasible walking clips composed with a timed action and resumption.
    pub sequence_fraction: f32,
    /// Share of energetic travel proposals and higher-effort procedural cardio users.
    pub energetic_fraction: f32,
    pub prompt_sampling: PromptSamplingConfig,
    pub max_actors: usize,
    pub frames: usize,
    /// Author procedural routes and gestures for the room's metric duration.
    /// Explicit frame counts retain their own timing unless this is enabled.
    pub fit_room_duration: bool,
    pub diffusion_steps: usize,
    /// Context retained between ARDY autoregressive windows, at 20 Hz.
    pub history_frames: usize,
    /// Constrain the whole interpolated navigation path, not only key waypoints.
    pub dense_trajectory: bool,
    pub batch_size: usize,
    /// Bounded independent model samples for rejected clips; models stay cached.
    pub max_attempts: usize,
    pub text_guidance: f32,
    pub trajectory_guidance: f32,
    /// Fail capture instead of retaining the static person when a clip is rejected.
    pub strict: bool,
    /// A CDN or local mirror root, retaining the loaders' pinned artifact digests.
    pub model_root: Option<String>,
    pub trajectories: Vec<HumanTrajectory>,
}
impl Default for HumanMotionConfig {
    fn default() -> Self {
        Self {
            engine: HumanMotionEngine::Ardy,
            fraction: 0.35,
            locomotion_fraction: 0.85,
            travel_distance_m: [MIN_WALK_METRES, 15.0],
            sequence_fraction: 0.45,
            energetic_fraction: 0.15,
            prompt_sampling: PromptSamplingConfig::default(),
            max_actors: 8,
            frames: 160,
            fit_room_duration: false,
            diffusion_steps: 10,
            history_frames: 80,
            dense_trajectory: true,
            batch_size: 2,
            max_attempts: 2,
            text_guidance: 2.0,
            trajectory_guidance: 3.0,
            strict: false,
            model_root: None,
            trajectories: Vec::new(),
        }
    }
}
impl HumanMotionConfig {
    pub fn check_runtime(&self) -> Result<(), String> {
        if self.engine == HumanMotionEngine::Ardy && !cfg!(feature = "human_motion") {
            return Err("ARDY requires the human_motion Cargo feature".into());
        }
        Ok(())
    }
    pub fn parse(json: &str) -> Result<Self, String> {
        let fields: serde_json::Value =
            serde_json::from_str(json).map_err(|e| format!("human_motion: {e}"))?;
        let automatic = fields.get("frames").is_none() && fields.get("fit_room_duration").is_none();
        let mut policy: Self =
            serde_json::from_value(fields).map_err(|e| format!("human_motion: {e}"))?;
        if automatic && policy.engine == HumanMotionEngine::Procedural {
            policy.fit_room_duration = true;
        }
        // A minimum route can be feasible for a long room even when it would
        // exceed the fallback source length. Check it after resolving the room.
        policy.validate_source(
            policy.engine != HumanMotionEngine::Procedural || !policy.fit_room_duration,
        )?;
        Ok(policy)
    }

    /// Resolve the 20 Hz source take once during preparation. Capture cadence
    /// never enters the planner. The first and last poses span frames - 1 intervals.
    pub fn for_room_duration(mut self, duration_seconds: Option<f32>) -> Result<Self, String> {
        if let Some(seconds) = duration_seconds
            .filter(|_| self.engine == HumanMotionEngine::Procedural && self.fit_room_duration)
        {
            if !seconds.is_finite() || seconds <= 0. {
                return Err("room motion duration must be finite and positive".into());
            }
            self.frames = (((seconds * POSE_HZ + 1.) / 4.).round() * 4.)
                .clamp(40., MAX_CLIP_FRAMES as f32) as usize;
        }
        self.validate()?;
        Ok(self)
    }
    pub fn validate(&self) -> Result<(), String> {
        self.validate_source(true)
    }
    fn validate_source(&self, duration_known: bool) -> Result<(), String> {
        self.prompt_sampling.validate()?;
        if self.engine == HumanMotionEngine::Procedural && !self.trajectories.is_empty() {
            return Err("explicit text prompts and pelvis waypoints require the ardy engine; procedural motion samples its own floor routes".into());
        }
        let [min, max] = self.travel_distance_m;
        if !(MIN_WALK_METRES..=MAX_WALK_METRES).contains(&min)
            || !(MIN_WALK_METRES..=MAX_WALK_METRES).contains(&max)
            || min > max
        {
            return Err(
                "travel_distance_m requires ordered finite bounds in metres, in 1.2..=75".into(),
            );
        }
        if !self.fraction.is_finite()
            || !(0.0..=1.0).contains(&self.fraction)
            || !self.locomotion_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.locomotion_fraction)
            || !(0.0..=1.0).contains(&self.sequence_fraction)
            || !(0.0..=1.0).contains(&self.energetic_fraction)
            || !(1..=16).contains(&self.max_actors)
            || !(1..=8).contains(&self.batch_size)
            || !(1..=3).contains(&self.max_attempts)
            || !(40..=MAX_CLIP_FRAMES).contains(&self.frames)
            || !self.frames.is_multiple_of(4)
            || !(1..=10).contains(&self.diffusion_steps)
            || self.history_frames > 160
            || !self.history_frames.is_multiple_of(4)
            || [self.text_guidance, self.trajectory_guidance]
                .iter()
                .any(|v| !v.is_finite() || !(0.0..=10.0).contains(v))
            || self.trajectories.len() > self.max_actors
        {
            return Err("invalid motion fraction, actor limit (1..16), batch limit (1..8), frames (40..1200, multiple of 4), steps (1..10), history (0..160, multiple of 4), or guidance".into());
        }
        if duration_known
            && self.fraction > 0.
            && self.locomotion_fraction > 0.
            && self.prompt_sampling.locomotion > 0.
            && self.trajectories.len() < self.max_actors
            && min > self.maximum_travel()
        {
            return Err("minimum travel_distance_m exceeds the clip duration at 1.25 m/s; increase frames or reduce the minimum".into());
        }
        let mut ids = std::collections::HashSet::new();
        for trajectory in &self.trajectories {
            if !ids.insert(trajectory.actor_id)
                || trajectory.prompt.trim().is_empty()
                || trajectory.prompt.len() > 240
                || trajectory.waypoints.len() < 2
            {
                return Err("trajectories require unique actor IDs, a short prompt and at least two waypoints".into());
            }
            let request = self.request(trajectory.prompt.clone(), 0, trajectory.waypoints.clone());
            request.validate().map_err(|e| e.to_string())?;
        }
        Ok(())
    }
    fn maximum_travel(&self) -> f32 {
        self.travel_distance_m[1].min((self.frames - 1) as f32 / POSE_HZ * 1.25)
    }
    pub fn request(
        &self,
        prompt: String,
        seed: u64,
        mut waypoints: Vec<Waypoint>,
    ) -> MotionRequest {
        // The planner and admission checks reserve the first and last positions
        // outside authored times. ARDY interpolates only between supplied keys.
        if self.dense_trajectory && waypoints.len() >= 2 {
            if waypoints[0].frame > 0 {
                waypoints.insert(
                    0,
                    Waypoint {
                        frame: 0,
                        ..waypoints[0].clone()
                    },
                );
            }
            let last = waypoints.last().unwrap();
            let end_frame = self.frames.saturating_sub(1);
            if last.frame < end_frame {
                waypoints.push(Waypoint {
                    frame: end_frame,
                    ..last.clone()
                });
            }
        }
        MotionRequest {
            prompt,
            seed,
            frames: self.frames,
            history_frames: self.history_frames,
            diffusion_steps: self.diffusion_steps,
            text_guidance: self.text_guidance,
            trajectory_guidance: self.trajectory_guidance,
            waypoints,
            dense_trajectory: self.dense_trajectory,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HumanTrajectory {
    pub actor_id: usize,
    pub prompt: String,
    /// Optional contact furniture for custom sit/stand prompts. Otherwise the
    /// actor's assigned chair is used. Its actual mesh is still collision tested.
    #[serde(default)]
    pub support_chair: Option<usize>,
    /// Scene-local metres, +Y up. Frame numbers are at 20 Hz.
    pub waypoints: Vec<Waypoint>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MotionPlan {
    pub actor_id: usize,
    pub behavior: String,
    pub request: MotionRequest,
    pub support_chair: Option<usize>,
    /// Sampled grammar and physical action schedule; absent for explicit prompts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_recipe: Option<PromptRecipe>,
}

#[cfg(feature = "human_motion")]
impl MotionPlan {
    fn next_attempt(&self) -> Self {
        let mut next = self.clone();
        next.request.seed = next.request.seed.wrapping_add(0x9e3779b97f4a7c15);
        next
    }
}

#[derive(Resource, Default, Clone, Debug, Serialize, Deserialize)]
pub struct HumanMotionReport {
    #[serde(default)]
    pub engine: HumanMotionEngine,
    /// Realized fast clips, including support-bound participants.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub procedural_actors: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub procedural_frames: Option<usize>,
    pub scene_seed: u64,
    pub pending: bool,
    pub stage: String,
    pub model_loads: usize,
    pub generated_batches: usize,
    pub embedding_hits: usize,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub model_artifacts: std::collections::BTreeMap<String, String>,
    pub requested: Vec<MotionPlan>,
    pub accepted: Vec<MotionPlan>,
    pub rejected: Vec<MotionRejection>,
}

/// Retire scene-owned motion state without dropping cached models or waiting for
/// inference. Late results cannot attach to a successor's people or metadata.
pub(crate) fn retire_scene(world: &mut World) {
    #[cfg(feature = "human_motion")]
    runtime::retire_scene(world);
    #[cfg(not(feature = "human_motion"))]
    world.remove_resource::<HumanMotionReport>();
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MotionRejection {
    pub actor_id: usize,
    pub reason: String,
}

#[cfg(not(feature = "human_motion"))]
pub struct HumanMotionPlugin;
#[cfg(not(feature = "human_motion"))]
impl Plugin for HumanMotionPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<crate::sample::CaptureFailure>();
        app.add_systems(
            PreUpdate,
            |config: Res<crate::app::BevyZeroverseConfig>,
             mut failure: ResMut<crate::sample::CaptureFailure>| {
                if config.is_changed() && failure.0.is_none() {
                    let Err(error) = config
                        .effective_human_motion()
                        .and_then(|policy| policy.map_or(Ok(()), |p| p.check_runtime()))
                    else {
                        return;
                    };
                    failure.0 = Some(error);
                    error!("{}", failure.0.as_ref().unwrap());
                }
            },
        );
    }
}

#[cfg(test)]
mod policy_tests {
    use super::*;
    #[test]
    fn metric_motion_source_counts_are_bounded_and_independent_of_exposure_rate() {
        let long =
            HumanMotionConfig::parse(r#"{"engine":"procedural","travel_distance_m":[12,15]}"#)
                .unwrap();
        assert!(long.clone().for_room_duration(None).is_err());
        assert!(long.clone().for_room_duration(Some(4.)).is_err());
        assert_eq!(long.for_room_duration(Some(14.)).unwrap().frames, 280);
        let fast = HumanMotionConfig::parse(r#"{"engine":"fast"}"#).unwrap();
        for (seconds, frames) in [
            (None, 160),
            (Some(0.1), 40),
            (Some(3.95), 80),
            (Some(4.), 80),
            (Some(8.), 160),
            (Some(3600.), MAX_CLIP_FRAMES),
        ] {
            assert_eq!(
                fast.clone().for_room_duration(seconds).unwrap().frames,
                frames
            );
        }
        for policy in [
            r#"{"engine":"procedural","frames":160}"#,
            r#"{"engine":"fast","fit_room_duration":false}"#,
            r#"{"engine":"ardy"}"#,
        ] {
            assert_eq!(
                HumanMotionConfig::parse(policy)
                    .unwrap()
                    .for_room_duration(Some(4.))
                    .unwrap()
                    .frames,
                160
            );
        }
        let fast = HumanMotionConfig::parse(
            r#"{"engine":"procedural","frames":160,"fit_room_duration":true}"#,
        )
        .unwrap();
        assert_eq!(fast.for_room_duration(Some(4.)).unwrap().frames, 80);
    }

    #[test]
    fn sampler_controls_validate_and_reach_model_requests() {
        let policy = HumanMotionConfig::parse(r#"{"diffusion_steps":8,"history_frames":40,"frames":124,"text_guidance":1.5,"trajectory_guidance":2.5,"dense_trajectory":false}"#).unwrap();
        let request = policy.request("A person walks.".into(), 17, vec![]);
        assert_eq!(
            (
                request.diffusion_steps,
                request.history_frames,
                request.frames
            ),
            (8, 40, 124)
        );
        assert_eq!(
            (request.text_guidance, request.trajectory_guidance),
            (1.5, 2.5)
        );
        assert!(!request.dense_trajectory);
        for invalid in [
            r#"{"diffusion_steps":11}"#,
            r#"{"history_frames":3}"#,
            r#"{"history_frames":164}"#,
            r#"{"travel_distance_m":[10,8]}"#,
            r#"{"frames":40,"travel_distance_m":[6,12]}"#,
            r#"{"travel_distance_m":[0,0.8]}"#,
        ] {
            assert!(HumanMotionConfig::parse(invalid).is_err());
        }
        let legacy = HumanMotionConfig::parse("{}").unwrap();
        assert_eq!(legacy.travel_distance_m, [1.2, 15.0]);
        assert_eq!(legacy.history_frames, 80);
        assert!(legacy.dense_trajectory);
    }
}
