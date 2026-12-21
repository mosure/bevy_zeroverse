//! CPU-authored movement on the fitted body. Recipes live in the manifest,
//! while the room owns the evaluated skin, collision reservations and clock.
use super::*;
use crate::human_motion::{
    HumanMotionConfig, HumanMotionEngine, HumanMotionReport, MotionRejection,
};
use rand::seq::SliceRandom;

mod gait;
pub use gait::{
    Footwork, PaceResponse, StrideResponse, WalkingBalance, WalkingCarriage, WalkingForm,
};
mod gesture;
pub(crate) use gesture::Audience;
pub use gesture::{
    GestureSequence, Listener, PassingGreeting, Stroke, StrokeKind, WaveArc, WaveRhythm,
};
mod idle;
mod lowering;
pub use lowering::{FloorMotion, Lowering};
pub(crate) mod pickup;
pub use pickup::Pickup;
mod seated;
mod skeleton;
mod station;
pub use seated::SeatedPhrases;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::walking_fixture;

const STANDING_VERSION: u32 = 463;
const PICKUP_ARC_VERSION: u32 = 492;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    Look,
    Converse,
    Wave,
    Reach,
    Stretch,
    Sway,
    Bend,
    FloorReach,
    PickUp,
    Walk,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RouteKey {
    pub frame: usize,
    pub position: Vec2,
    pub yaw: f32,
    pub distance_m: f32,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Take {
    pub actor_id: usize,
    pub action: Action,
    /// Signed dominant side, movement scale and cycles per source second.
    pub lead: f32,
    pub amplitude: f32,
    pub frequency_hz: f32,
    pub phase: f32,
    pub step_m: f32,
    /// How far ahead on a walking route the head anticipates a turn.
    #[serde(default, skip_serializing_if = "steady")]
    pub gaze_lead_seconds: f32,
    /// Fitted heel/toe contact and stride timing for a routed walker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub walking_form: Option<WalkingForm>,
    /// Timed upper-body gestures. A stationary actor may have a nearby listener.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gestures: Option<GestureSequence>,
    /// Ground-referenced bends and one-handed reaches on a fixed stance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub floor_motion: Option<FloorMotion>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facial_motion: Option<FacialMotion>,

    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub route: Vec<RouteKey>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pickup: Option<Pickup>,
    /// First proposed behavior when clearance required a different action.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proposed: Option<Action>,
    /// Continuous scene-local skin and carried-prop bounds from admission. Walking
    /// uses short sections so a bend in the route leaves the inside corner free.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub swept_bounds: Vec<(Vec3, Vec3)>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FastHumanMotion {
    pub frames: usize,
    pub strict: bool,
    pub selected: Vec<usize>,
    /// Smaller standing actions permitted when a proposed motion is obstructed.
    #[serde(default)]
    pub clearance_fallbacks: Vec<Action>,
    /// Accepted unsupported actors. Chair and exercise clips use the manifest's
    /// supported_activities with their real furniture contacts and drives.
    pub actors: Vec<Take>,
}
impl FastHumanMotion {
    pub(crate) fn lifts(&self, id: usize) -> bool {
        self.actors
            .iter()
            .any(|a| a.pickup.is_some_and(|p| p.object_id == id))
    }
    pub(crate) fn validate(&self, scene: &IndoorManifest) -> Result<(), String> {
        use std::collections::HashSet;
        let selected: HashSet<_> = self.selected.iter().copied().collect();
        let mut seen = HashSet::new();
        let mut props = HashSet::new();
        if !(40..=crate::human_motion::MAX_CLIP_FRAMES).contains(&self.frames)
            || !self.frames.is_multiple_of(4)
            || selected.len() > 16
            || selected.len() != self.selected.len()
            || self.clearance_fallbacks.len() > 3
            || self.clearance_fallbacks.iter().enumerate().any(|(i, a)| {
                self.clearance_fallbacks[..i].contains(a)
                    || match a {
                        Action::Look | Action::Converse => false,
                        Action::Reach => scene.generator_version < 459,
                        _ => true,
                    }
            })
            || selected
                .iter()
                .any(|id| !scene.humans.iter().any(|h| h.id == *id))
        {
            return Err("invalid procedural motion cast or duration".into());
        }
        for (index, take) in self.actors.iter().enumerate() {
            if let Some(cue) = take
                .gestures
                .as_ref()
                .and_then(|g| g.passing_greeting.as_ref())
            {
                if cue.moving_head_local_m.is_some()
                    && !self.actors[..index]
                        .iter()
                        .any(|p| p.actor_id == cue.listener.actor_id && p.action == Action::Walk)
                {
                    return Err("moving greeting needs a previously fitted walker".into());
                }
            }
            if take.rhythmic(scene.generator_version)
                && scene.humans.iter().any(|h| {
                    h.id == take.actor_id
                        && (h.pose.seated()
                            || h.workstation.is_some()
                            || h.worktop_contact.is_some())
                })
            {
                return Err("standing exercise needs a free standing actor".into());
            }
            if matches!(
                take.action,
                Action::FloorReach | Action::Bend | Action::PickUp | Action::Walk
            ) && scene
                .humans
                .iter()
                .any(|h| h.id == take.actor_id && h.pose.seated())
            {
                return Err("a standing leg trajectory needs a standing actor".into());
            }
            if !selected.contains(&take.actor_id)
                || !seen.insert(take.actor_id)
                || scene
                    .supported_activities
                    .iter()
                    .any(|a| a.actor_id == take.actor_id)
                || take.lead.abs() != 1.
                || !(0.0..=1.).contains(&take.amplitude)
                || !(0.01..=2.).contains(&take.frequency_hz)
                || take.facial_motion.is_some_and(|p| !p.valid())
                || !take.phase.is_finite()
                || !(0.0..=1.).contains(&take.gaze_lead_seconds)
                || (take.action != Action::Walk && take.gaze_lead_seconds != 0.)
                || take
                    .walking_form
                    .is_some_and(|f| take.action != Action::Walk || !f.valid())
                || take
                    .gestures
                    .as_ref()
                    .is_some_and(|g| !g.valid(take, self.frames, scene))
                || take
                    .floor_motion
                    .as_ref()
                    .is_some_and(|m| !m.valid(take.action, self.frames))
                || !(0.15..=0.85).contains(&take.step_m)
            {
                return Err("invalid procedural actor or movement parameters".into());
            }
            if (take.action == Action::PickUp) != take.pickup.is_some()
                || take.pickup.is_some_and(|p| {
                    !props.insert(p.object_id)
                        || !scene.objects.get(p.object_id).is_some_and(|o| {
                            scene
                                .humans
                                .iter()
                                .find(|h| h.id == take.actor_id)
                                .is_some_and(|h| p.valid(h, o))
                        })
                })
            {
                return Err("invalid procedural pickup contact".into());
            }
            let route = &take.route;
            if take.action == Action::Walk {
                if !(2..=self.frames).contains(&route.len())
                    || route[0].frame != 0
                    || route[0].distance_m != 0.
                    || route.last().unwrap().frame != self.frames - 1
                    || route.last().unwrap().distance_m < 0.1
                    || route.iter().any(|k| {
                        !k.position.is_finite() || !k.distance_m.is_finite() || !k.yaw.is_finite()
                    })
                    || route.windows(2).any(|w| {
                        w[1].frame <= w[0].frame
                            || w[1].distance_m < w[0].distance_m
                            || ((w[1].distance_m - w[0].distance_m)
                                - w[0].position.distance(w[1].position))
                            .abs()
                                > 0.001
                    })
                {
                    return Err("invalid procedural walking route".into());
                }
            } else if !route.is_empty() {
                return Err("only walking actors have routes".into());
            }
        }
        Ok(())
    }
    pub(crate) fn acceptance(&self, scene: &IndoorManifest) -> Result<(), String> {
        if self.strict && self.selected.iter().any(|&id| !super::has_skin(scene, id)) {
            return Err(
                "strict procedural human motion could not clear all selected actors".into(),
            );
        }
        Ok(())
    }
    pub(crate) fn report(&self, scene: &IndoorManifest) -> HumanMotionReport {
        let actors: Vec<_> = self
            .selected
            .iter()
            .copied()
            .filter(|&id| super::has_skin(scene, id))
            .collect();
        let rejected = self
            .selected
            .iter()
            .filter(|id| !actors.contains(id))
            .map(|&actor_id| MotionRejection {
                actor_id,
                reason:
                    "no enabled movement cleared this actor's station, route or nearby geometry"
                        .into(),
            })
            .collect();
        HumanMotionReport {
            engine: HumanMotionEngine::Procedural,
            stage: "Ready".into(),
            scene_seed: scene.seed,
            procedural_actors: actors,
            procedural_frames: Some(self.frames),
            rejected,
            ..default()
        }
    }
}

fn cast(scene: &IndoorManifest, policy: &HumanMotionConfig) -> Vec<usize> {
    let mut selected: Vec<_> = if policy.fraction > 0. {
        scene.humans.iter().map(|h| h.id).collect()
    } else {
        Vec::new()
    };
    selected.shuffle(&mut stream(scene.seed, u64::from_le_bytes(*b"FastCast")));
    selected.truncate(
        ((selected.len() as f32 * policy.fraction).ceil() as usize).min(policy.max_actors),
    );
    selected
}
/// A diner is more likely to stay than someone already in circulation.
/// Tablemates share a chance to be finishing up, but the decision to leave
/// still belongs to each visitor. Treat attached seats as one support.
fn courtyard_travel_share(scene: &IndoorManifest, h: &IndoorHuman, travel: f32) -> f32 {
    if travel == 0.
        || travel == 1.
        || !h.pose.seated()
        || h.neighbor
        || !super::super::population::terrace(scene)
    {
        return travel;
    }
    let Some(seat) = h.chair.and_then(|id| scene.objects.get(id)) else {
        return travel;
    };
    let table = h.meeting_table(scene);
    let mut r = stream(table.unwrap_or(seat).seed, u64::from_le_bytes(*b"YardStay"));
    // Scale the odds of staying. At the busy preset's 92% walking
    // share, 12–24% of diners leave a meal in progress, compared with
    // 74–92% at a table that's clearing. Benches turn over faster.
    let stay = if r.random_bool(if table.is_some() { 0.16 } else { 0.24 }) {
        r.random_range(1.0..4.0)
    } else if table.is_some() {
        r.random_range(36.0..84.0)
    } else {
        r.random_range(13.0..48.0)
    };
    travel / (travel + (1. - travel) * stay)
}

fn wants_walk(scene: &IndoorManifest, h: &IndoorHuman, policy: &HumanMotionConfig) -> bool {
    let share = policy
        .prompt_sampling
        .travel_share(policy.locomotion_fraction);
    // Reuse the original draw after staging. A walk accepted at the
    // reduced seated probability remains accepted once the actor stands.
    walk_draw(scene.seed, h, courtyard_travel_share(scene, h, share))
}

fn walk_draw(seed: u64, h: &IndoorHuman, travel: f32) -> bool {
    let mut r = stream(
        seed ^ h.seed.rotate_left(17),
        u64::from_le_bytes(*b"FastWalk"),
    );
    r.random_bool(travel as f64) && h.exercise_support().is_none()
}

/// Reuse the existing obstacle-aware staging solver. Seat and worktop occupants
/// can start in circulation space; the remaining occupants retain their fits.
pub(crate) fn stage(scene: &mut IndoorManifest, policy: &HumanMotionConfig) -> bool {
    let ids: Vec<_> = cast(scene, policy)
        .into_iter()
        .filter(|&id| {
            let h = scene.humans.iter().find(|h| h.id == id).unwrap();
            wants_walk(scene, h, policy)
        })
        .collect();
    let walked = crate::human_motion::planning::stage_people(scene, policy, ids, 24);
    pickup::stage(scene, policy) || walked
}

pub(crate) fn select(scene: &mut IndoorManifest, policy: &HumanMotionConfig) {
    let selected = cast(scene, policy);
    let sample_gesture_timing = scene.generator_version >= 371;
    // Independently enabled furnishing motion can own additional supported actors.
    scene.supported_activities.clear();
    super::select(scene, &selected, None);
    let seconds = (policy.frames - 1) as f32 / crate::human_motion::POSE_HZ;
    // Additional furniture-selected actors share the source duration. Keep
    // the original seated repertoire, and never stretch a few steps or
    // revolutions across an arbitrarily long recording.
    let mut supports = std::mem::take(&mut scene.supported_activities);
    for support in &mut supports {
        if let Some(face) = support.facial_motion {
            support.cycles = seconds / face.seconds;
        } else if scene.generator_version >= facial::TAKE_VERSION
            && !matches!(support.action, SupportedAction::Seated { .. })
        {
            let h = scene
                .humans
                .iter()
                .find(|h| h.id == support.actor_id)
                .unwrap();
            station::configure(support, h, scene, policy, seconds);
        }
    }
    scene.supported_activities = supports;
    let mut actors = Vec::new();
    let mut obstacles = crate::human_motion::planning::WalkingObstacles::default();
    for &id in &selected {
        let h = scene.humans.iter().find(|h| h.id == id).unwrap();
        if let Some(mut support) = SupportedActivity::sample(h, 1.) {
            station::configure(&mut support, h, scene, policy, seconds);
            scene.supported_activities.push(support);
            continue;
        }
        let mut rng = stream(
            h.seed ^ scene.seed.rotate_left(17),
            u64::from_le_bytes(*b"FastTake"),
        );
        let w = &policy.prompt_sampling;
        // Someone still assigned to a worktop has no clear exercise area.
        // Successful staging into an aisle has already released the station.
        let at_counter = scene.generator_version >= STANDING_VERSION && h.workstation.is_some();
        let options: &[(Action, f32)] = if at_counter {
            &[(Action::Look, w.idle), (Action::Reach, w.gesture)]
        } else {
            &[
                (Action::Look, w.idle),
                (Action::Converse, 0.42 * w.gesture),
                (Action::Wave, 0.28 * w.gesture),
                (Action::Reach, 0.30 * w.gesture),
                (Action::Stretch, w.exercise),
                (Action::Sway, w.dance),
                (Action::Bend, w.floor * 0.38),
                (Action::FloorReach, w.floor * 0.62),
            ]
        };
        let pickup = (w.floor > 0.
            && policy.locomotion_fraction < 1.
            && !h.pose.seated()
            && h.workstation.is_none())
        .then(|| pickup::nearby(scene, h))
        .flatten()
        .filter(|p| {
            !actors
                .iter()
                .any(|a: &Take| a.pickup.is_some_and(|v| v.object_id == p.object_id))
        });
        let mut route = Vec::new();
        if pickup.is_none()
            && !at_counter
            && wants_walk(scene, h, policy)
            && h.position.y.abs() < 0.002
            && !h.pose.seated()
            && h.worktop_contact.is_none()
        {
            route = crate::human_motion::planning::procedural_route(
                scene,
                h,
                policy,
                &mut obstacles,
                &mut rng,
            );
        }
        let action = if pickup.is_some() {
            Action::PickUp
        } else if h.worktop_contact.is_some() || h.pose.seated() {
            if w.idle == 0. {
                continue;
            }
            Action::Look
        } else if route.is_empty() {
            let sum: f32 = options.iter().map(|v| v.1).sum();
            if sum == 0. {
                continue;
            }
            let mut pick = rng.random_range(0.0..sum);
            options
                .iter()
                .find(|v| {
                    pick -= v.1;
                    pick < 0.
                })
                .map_or(Action::Look, |v| v.0)
        } else {
            Action::Walk
        };
        // Bernoulli(1) consumes no RNG word. Always draw here so choosing
        // the fastest cadence cannot re-roll the side, amplitude or phase.
        let energetic = if scene.generator_version >= STANDING_VERSION {
            rng.random::<f64>() < f64::from(policy.energetic_fraction)
        } else {
            rng.random_bool(policy.energetic_fraction.into())
        };
        let mut take = Take {
            actor_id: id,
            gestures: None,
            facial_motion: FacialMotion::sample(h, scene, seconds, action == Action::Converse),
            floor_motion: None,
            walking_form: (scene.generator_version >= 374 && action == Action::Walk).then(|| {
                let mut form_rng = stream(
                    h.seed ^ scene.seed.rotate_left(31),
                    u64::from_le_bytes(*b"WalkForm"),
                );
                WalkingForm::sample(energetic, scene.generator_version, &mut form_rng)
            }),
            pickup,
            proposed: None,
            swept_bounds: Vec::new(),
            action,
            route,
            amplitude: rng.random_range(0.63..1.0),
            lead: if rng.random_bool(0.5) { 1. } else { -1. },
            phase: rng.random_range(0.0..TAU),
            step_m: h.stature
                * if energetic {
                    rng.random_range(0.29..0.34)
                } else {
                    rng.random_range(0.21..0.30)
                },
            frequency_hz: match action {
                Action::PickUp => rng.random_range(0.16..0.24),
                Action::Stretch if scene.generator_version >= STANDING_VERSION => {
                    rng.random_range(if energetic { 0.17..0.26 } else { 0.105..0.19 })
                }
                Action::Sway if scene.generator_version >= STANDING_VERSION => {
                    rng.random_range(if energetic { 0.62..0.90 } else { 0.34..0.66 })
                }
                Action::FloorReach | Action::Bend | Action::Stretch => rng.random_range(0.10..0.25),
                Action::Wave | Action::Converse => rng.random_range(0.33..0.70),
                _ => rng.random_range(0.15..0.41),
            },
            gaze_lead_seconds: if sample_gesture_timing && action == Action::Walk {
                rng.random_range(0.24..0.8)
            } else {
                0.
            },
        };
        if action == Action::Walk
            && scene.generator_version
                >= crate::scene::procedural_indoor::humans::population::circulation::VERSION
        {
            gait::pace_route(&mut take, h.stature);
        }
        if scene.generator_version >= 376 {
            let expressive = scene.generator_version >= 398;
            let walk_gesture = action == Action::Walk
                && expressive
                && gesture::walking_gestures(scene.seed, h, w.gesture, w.locomotion);
            if action != Action::Walk || walk_gesture {
                take.sample_gestures(scene.seed, h, policy.frames, scene.generator_version);
            }
        }
        if scene.generator_version >= 377 {
            take.sample_floor_motion(scene.seed, h, policy.frames);
        }
        actors.push(take);
    }
    if scene.generator_version >= 376 {
        gesture::assign_listeners(scene, &mut actors);
    }
    let mut clearance_fallbacks = Vec::new();
    if policy.prompt_sampling.gesture > 0. {
        clearance_fallbacks.push(Action::Converse);
        if scene.generator_version >= 459 && actors.iter().any(|a| a.action == Action::Walk) {
            clearance_fallbacks.push(Action::Reach);
        }
    }
    if policy.prompt_sampling.idle > 0. {
        clearance_fallbacks.push(Action::Look);
    }
    scene.fast_human_motion = Some(FastHumanMotion {
        frames: policy.frames,
        strict: policy.strict,
        selected,
        clearance_fallbacks,
        actors,
    });
}

impl Take {
    pub(crate) fn sample_floor_motion(&mut self, scene_seed: u64, h: &IndoorHuman, frames: usize) {
        self.floor_motion = FloorMotion::sample(self, scene_seed ^ h.seed.rotate_left(31), frames);
    }

    pub(crate) fn sample_gestures(
        &mut self,
        scene_seed: u64,
        h: &IndoorHuman,
        frames: usize,
        version: u32,
    ) {
        self.gestures =
            GestureSequence::sample(self, scene_seed ^ h.seed.rotate_left(31), frames, version);
    }

    fn rhythmic(&self, version: u32) -> bool {
        version >= STANDING_VERSION && matches!(self.action, Action::Stretch | Action::Sway)
    }

    #[cfg(test)]
    pub(crate) fn clip(&self, frames: usize, h: &IndoorHuman, body: &HumanAssembly) -> Clip {
        self.clip_at_version(frames, h, body, bevy_zeroverse_capture::GENERATOR_VERSION)
    }

    pub(crate) fn clip_at_version(
        &self,
        frames: usize,
        h: &IndoorHuman,
        body: &HumanAssembly,
        version: u32,
    ) -> Clip {
        let mut clip = if self.rhythmic(version) {
            skeleton::Rig::fit(body).rhythm_clip(self, h, frames)
        } else {
            self.body_clip(frames, h, body, version)
        };
        if let Some(face) = self.facial_motion {
            let speaker = (self.action == Action::Converse && self.gestures.is_some()).then(|| {
                facial::Speaker {
                    amplitude: self.amplitude,
                    neck: skeleton::speech_pivot(
                        body.local_joints[4],
                        body.local_head_rotation,
                        h.stature,
                    ),
                }
            });
            face.animate(&mut clip, body, speaker);
        }
        clip
    }

    fn body_clip(
        &self,
        frames: usize,
        h: &IndoorHuman,
        body: &HumanAssembly,
        version: u32,
    ) -> Clip {
        if self.action == Action::Look && body.facial_rig.as_ref().is_some_and(|r| r.attention()) {
            if let Some(clock) = self.facial_motion {
                return idle::clip(self, h, body, frames, clock.seed);
            }
        }
        let rig = skeleton::Rig::fit(body);
        if let Some(gestures) = self
            .gestures
            .as_ref()
            .filter(|_| self.action != Action::Walk)
        {
            return rig.gesture_clip(self, gestures, frames, h.stature);
        }
        if let Some(motion) = &self.floor_motion {
            return rig.floor_clip(self, motion, frames, h, body);
        }
        // The exported clock is 20 Hz. Evaluate FK/IK once at source instants.
        // A held camera can then seek directly, independent of prior updates.
        let walk = self
            .walking_form
            .map(|form| gait::Walk::fit(self, form, h, body, version));
        if let (Some(walk), Some(carriage)) = (&walk, self.walking_form.and_then(|f| f.carriage)) {
            return rig.walk_clip(self, walk, carriage, h, frames, version);
        }
        let holds = if self.action == Action::Walk && walk.is_none() {
            gait::hold_ends(&self.route)
        } else {
            Vec::new()
        };
        Clip(
            (0..frames)
                .map(|i| skeleton::frame(self, h, &rig, walk.as_ref(), &holds, i, version))
                .collect(),
        )
    }
}
