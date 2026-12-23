//! Contact-preserving clips on the room clock. The fitted pose is the bind pose.
use super::*;
pub(crate) mod binding;
mod cardio_form;
pub(crate) mod digits;
pub(crate) mod facial;
pub use cardio_form::{CardioAttention, CardioForm};
pub use facial::FacialMotion;
pub(crate) mod equipment;
pub mod fast;
pub use binding::Skin as SupportedSkin;
mod mat;
mod pose;
mod ribs;
#[cfg(test)]
pub(super) use pose::Frame;
pub(crate) mod runtime;
mod seated;
pub(crate) use pose::{fit_pedals, Clip};
pub(crate) use seated::ArmSweep;
pub use seated::{SeatedGesture, TableAttention};
pub(crate) const VERSION: u32 = 353;
/// Keep the new resting poses and their swept sleeve clearance together.
pub(crate) const ARM_CLEARANCE_VERSION: u32 = 497;
/// Seated reaches use the fitted palm both in the rest pose and during motion.
pub(crate) const SEATED_REACH_VERSION: u32 = 508;
/// Route low hands around a seat arm and check the turn past the thigh.
pub(crate) const SEATED_DRAPE_VERSION: u32 = 544;
pub(crate) const STEPS: usize = 64;

/// Realized range of a seated gesture after support and collision checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeatedHandMotion {
    Still,
    Wrist,
    /// The upper arm and elbow stay put while the forearm bends.
    Forearm,
    Arm,
}
impl SeatedHandMotion {
    pub(crate) fn smaller(self, allow_forearm: bool) -> Self {
        match self {
            Self::Arm if allow_forearm => Self::Forearm,
            Self::Arm | Self::Forearm => Self::Wrist,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatFlow {
    OverheadReach,
    SideBend,
    TrunkTurn,
    ChairPose,
    HipHinge,
    LateralWeightShift,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SupportedActivity {
    pub actor_id: usize,
    pub support_id: usize,
    pub action: SupportedAction,
    /// Cycles over one normalized camera trajectory; playback speed scales the whole scene.
    pub cycles: f32,
    /// Fraction of a cycle already in progress at the first camera instant.
    #[serde(default, skip_serializing_if = "steady")]
    pub start_cycle: f32,
    /// Fractional tempo variation around the mean cadence, shared by person and equipment.
    #[serde(default, skip_serializing_if = "steady")]
    pub cadence_variation: f32,
    pub amplitude: f32,
    pub lead: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facial_motion: Option<FacialMotion>,
    /// Hold the head at its fitted orientation when the chair obstructs a turn.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub head_still: bool,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mat_flow: Option<MatFlow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seated_gesture: Option<SeatedGesture>,
    /// Alternating seated strokes, fitted to this chair occupant's available hands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seated_phrases: Option<fast::SeatedPhrases>,
    /// Realized head and upper-body movement at a shared table.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub table_attention: Option<TableAttention>,
    /// Sampled upper-body effort and attention for a fitted cardio station.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cardio_form: Option<CardioForm>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swept_bounds: Option<(Vec3, Vec3)>,
}
fn steady(v: &f32) -> bool {
    *v == 0.
}
impl SupportedActivity {
    /// Keep a conversational stroke usable if admission shortened its leading
    /// arm. The next clearance test checks the new handedness and gaze together.
    pub(crate) fn fit_seated_hands(&mut self, hands: [SeatedHandMotion; 2], can_switch_lead: bool) {
        self.action = SupportedAction::Seated { hands };
        if !can_switch_lead || hands[0] == hands[1] {
            return;
        }
        let right = hands[1] > hands[0];
        if let Some(phrases) = self.seated_phrases.as_mut() {
            for stroke in &mut phrases.strokes {
                stroke.right_lead = right;
            }
        } else if self.seated_gesture.is_some() {
            self.lead = if right { 1. } else { -1. };
        }
    }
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
            mat_flow: None,
            seated_gesture: None,
            head_still: false,
            facial_motion: None,
            seated_phrases: None,
            table_attention: None,
            cardio_form: None,
            start_cycle: 0.,
            cadence_variation: 0.,
            swept_bounds: None,
        })
    }
    pub(crate) fn fits_actor(&self, h: &IndoorHuman) -> bool {
        if (self.head_still
            && (self.table_attention.is_some()
                || !matches!(self.action, SupportedAction::Seated { .. })))
            || self.facial_motion.is_some_and(|p| {
                !p.valid()
                    || ((p.speaking || p.articulated)
                        && !matches!(self.action, SupportedAction::Seated { .. }))
            })
            || self.table_attention.is_some_and(|p| {
                !p.valid()
                    || !matches!(self.action, SupportedAction::Seated { .. })
                    || (p.torso_share > 0.
                        && (h.worktop_contact.is_some()
                            || !matches!(
                                self.action,
                                SupportedAction::Seated {
                                    hands: [SeatedHandMotion::Arm, SeatedHandMotion::Arm]
                                }
                            )))
            })
            || (self.mat_flow.is_some() && self.action != SupportedAction::Stretch)
            || (self.seated_gesture.is_some()
                && !matches!(self.action, SupportedAction::Seated { .. }))
            || self.seated_phrases.as_ref().is_some_and(|p| {
                !matches!(self.action, SupportedAction::Seated { .. })
                    || self.seated_gesture.is_some()
                    || !p.valid()
            })
            || self.cardio_form.is_some_and(|form| {
                !matches!(
                    self.action,
                    SupportedAction::Pedal { .. } | SupportedAction::BeltWalk
                ) || !(0.0..=1.0).contains(&form.effort)
            })
            || !(0.0..1.0).contains(&self.start_cycle)
            || !self.cycles.is_finite()
            || self.cycles <= 0.
            || !(0.0..=0.25).contains(&self.cadence_variation)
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
    pub(crate) fn cycles_at(&self, t: f32) -> f32 {
        let t = t.clamp(0., 1.);
        let linear = t * self.cycles;
        if self.cadence_variation == 0. || t == 0. || t == 1. {
            return linear;
        }
        // Integrate a positive speed. Each bout still covers exactly the
        // requested number of cycles, including fractional pedal revolutions.
        let frequency = TAU * (self.cycles / 4.8).round().clamp(1., 32.);
        let phase = self.lead * (0.5 + self.amplitude);
        linear
            + self.cycles * self.cadence_variation / frequency
                * ((frequency * t + phase).sin() - phase.sin())
    }
    pub(crate) fn phase(&self, t: f32) -> f32 {
        self.drive_cycles(t).fract() * TAU
    }
    pub(super) fn drive_cycles(&self, t: f32) -> f32 {
        self.start_cycle + self.cycles_at(t)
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
pub(crate) fn has_skin(scene: &IndoorManifest, id: usize) -> bool {
    scene.supported_activities.iter().any(|a| a.actor_id == id)
        || scene
            .fast_human_motion
            .as_ref()
            .is_some_and(|m| m.actors.iter().any(|a| a.actor_id == id))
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
            let mut activity =
                SupportedActivity::sample(h, indoor.unwrap_or_else(|| human.unwrap().fraction))?;
            activity.table_attention = TableAttention::sample(scene, h);
            if activity.table_attention.is_some() {
                activity.start_cycle = stream(h.seed, u64::from_le_bytes(*b"SeatTime")).random();
            }
            if scene.generator_version >= facial::VERSION
                && matches!(activity.action, SupportedAction::Seated { .. })
            {
                let mut rng = stream(h.seed, u64::from_le_bytes(*b"SeatRole"));
                let mut seconds = rng.random_range(3.5..6.5);
                if h.conversation_support(scene).is_some() {
                    activity.seated_phrases =
                        fast::SeatedPhrases::sample(h, &activity, 1. / seconds, 0.72, &mut rng);
                    if let Some(phrases) = &activity.seated_phrases {
                        seconds = phrases.period_s;
                    } else {
                        activity.seated_gesture = Some(SeatedGesture::sample(h.pose, &mut rng));
                    }
                    // A furnishing-owned sitter may have no attention target.
                    // They still enter the conversation at their own phase.
                    activity.start_cycle =
                        stream(h.seed, u64::from_le_bytes(*b"SeatTime")).random();
                    if let SupportedAction::Seated { hands } = activity.action {
                        activity.fit_seated_hands(hands, true);
                    }
                }
                activity.facial_motion = FacialMotion::sample(h, scene, seconds, false);
            }
            Some(activity)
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
