//! Contact-preserving clips on the room clock. The fitted pose is the bind pose.
use super::*;
pub(crate) mod binding;
pub(crate) mod equipment;
pub use binding::Skin as SupportedSkin;
mod pose;
pub(crate) mod runtime;
pub(crate) use pose::{fit_pedals, Clip};
pub(crate) const VERSION: u32 = 353;
pub(crate) const STEPS: usize = 64;

/// Realized range of a seated gesture after support and collision checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeatedHandMotion {
    Still,
    Wrist,
    Arm,
}
impl SeatedHandMotion {
    pub(crate) fn smaller(self) -> Self {
        match self {
            Self::Arm => Self::Wrist,
            Self::Wrist | Self::Still => Self::Still,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum SupportedAction {
    Seated {
        hands: [SeatedHandMotion; 2],
    },
    Stretch,
    Pedal {
        /// Maximum angle on a partial stroke; zero denotes a full revolution.
        rocking_angle: f32,
    },
    BeltWalk,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SupportedActivity {
    pub actor_id: usize,
    pub support_id: usize,
    pub action: SupportedAction,
    /// Cycles over one normalized camera trajectory; playback speed scales the whole scene.
    pub cycles: f32,
    pub amplitude: f32,
    pub lead: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swept_bounds: Option<(Vec3, Vec3)>,
}
impl SupportedActivity {
    pub(crate) fn sample(h: &IndoorHuman, probability: f32) -> Option<Self> {
        if probability <= 0. {
            return None;
        }
        let (support_id, action) = match h.exercise_support() {
            Some(exercise::ExerciseSupport::Cycle { station, .. }) => {
                (*station, SupportedAction::Pedal { rocking_angle: 0. })
            }
            Some(exercise::ExerciseSupport::Mat { station, .. }) => {
                (*station, SupportedAction::Stretch)
            }
            Some(exercise::ExerciseSupport::Treadmill { station, .. }) => {
                (*station, SupportedAction::BeltWalk)
            }
            None if h.pose.seated() => (
                h.chair?,
                SupportedAction::Seated {
                    hands: h
                        .worktop_contact
                        .as_ref()
                        .map_or([SeatedHandMotion::Arm; 2], |c| {
                            c.palms.map(|p| {
                                if p {
                                    SeatedHandMotion::Still
                                } else {
                                    SeatedHandMotion::Arm
                                }
                            })
                        }),
                },
            ),
            _ => return None,
        };
        let mut r = stream(h.seed, u64::from_le_bytes(*b"SuppMove"));
        if !r.random_bool(probability.into()) {
            return None;
        }
        let cycles = match action {
            SupportedAction::Seated { .. } => r.random_range(0.6..1.5),
            SupportedAction::Stretch => r.random_range(0.45..0.95),
            SupportedAction::Pedal { .. } => r.random_range(1.7..3.6),
            SupportedAction::BeltWalk => r.random_range(1.5..3.1),
        };
        Some(Self {
            actor_id: h.id,
            support_id,
            action,
            cycles,
            amplitude: r.random_range(0.64..1.0),
            lead: if r.random_bool(0.5) { 1. } else { -1. },
            swept_bounds: None,
        })
    }
    pub(crate) fn fits_actor(&self, h: &IndoorHuman) -> bool {
        if !self.cycles.is_finite()
            || self.cycles <= 0.
            || !(0.0..=1.).contains(&self.amplitude)
            || self.lead.abs() != 1.
        {
            return false;
        }
        match (self.action, h.exercise_support()) {
            (
                SupportedAction::Pedal { .. },
                Some(exercise::ExerciseSupport::Cycle { station, .. }),
            )
            | (
                SupportedAction::BeltWalk,
                Some(exercise::ExerciseSupport::Treadmill { station, .. }),
            )
            | (SupportedAction::Stretch, Some(exercise::ExerciseSupport::Mat { station, .. })) => {
                self.support_id == *station
            }
            (SupportedAction::Seated { hands }, None) => {
                h.pose.seated()
                    && h.chair == Some(self.support_id)
                    && h.worktop_contact.as_ref().is_none_or(|c| {
                        !(0..2).any(|i| hands[i] != SeatedHandMotion::Still && c.palms[i])
                    })
            }
            _ => false,
        }
    }
    pub(crate) fn phase(&self, t: f32) -> f32 {
        (t.clamp(0., 1.) * self.cycles).fract() * TAU
    }
    pub(crate) fn crank_angle(&self, phase: f32) -> f32 {
        match self.action {
            SupportedAction::Pedal { rocking_angle } if rocking_angle != 0. => {
                rocking_angle * 0.5 * (1. - phase.cos())
            }
            _ => phase,
        }
    }
}
/// Learned trajectories own their actors. When only the people policy is set,
/// installed exercises can use its remaining actor budget.
pub(crate) fn select(
    scene: &mut IndoorManifest,
    learned: &[usize],
    human: Option<&crate::human_motion::HumanMotionConfig>,
) {
    if scene.generator_version < VERSION {
        return;
    }
    let indoor = scene
        .indoor_motion
        .as_ref()
        .map(|v| v.policy.supported_person_fraction);
    if indoor.is_none() && human.is_none() {
        return;
    }
    let mut chosen: Vec<_> = scene
        .humans
        .iter()
        .filter(|h| {
            !learned.contains(&h.id)
                && human.is_none_or(|p| !p.trajectories.iter().any(|t| t.actor_id == h.id))
                && (indoor.is_some() || h.exercise_support().is_some())
        })
        .filter_map(|h| {
            SupportedActivity::sample(h, indoor.unwrap_or_else(|| human.unwrap().fraction))
        })
        .collect();
    if indoor.is_none() {
        chosen.sort_by_key(|p| stream(scene.seed, p.actor_id as u64 ^ 0x4359434c).random::<u64>());
        chosen.truncate(human.unwrap().max_actors.saturating_sub(learned.len()));
    }
    scene.supported_activities = chosen;
}

#[cfg(test)]
mod tests;
