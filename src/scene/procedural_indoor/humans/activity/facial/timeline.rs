//! Supported actions repeat a short fitted body cycle. Facial details run once
//! across the whole fast take, even when the same pedal angle is revisited.
use super::*;

impl SupportedActivity {
    pub(crate) fn take_rig<'a>(&self, body: &'a HumanAssembly) -> Option<&'a Rig> {
        self.facial_motion.filter(|p| p.valid())?;
        body.facial_rig
            .as_deref()
            .filter(|r| r.take_seconds.is_some())
    }
}

/// Pre-roll avoids a synchronized rest pose at the first exposure. Extra time
/// at the end keeps the last blink/utterance natural even for very short takes.
#[cfg_attr(test, derive(Clone))]
pub(crate) struct Timeline {
    breathing: Option<Breathing>,
    rig: Rig,
    pub(super) track: Track,

    #[cfg(test)]
    pub held: bool,
}

/// Slight changes in aperture on exhalation, without speech shapes or a
/// fixed relationship between breaths and individual strides.
#[cfg_attr(test, derive(Clone))]
struct Breathing {
    phase: f32,
    rate: f32,
    aperture: f32,
}
impl Breathing {
    fn sample(activity: &SupportedActivity, seed: u64) -> Option<Self> {
        let mut rng = stream(seed, u64::from_le_bytes(*b"Exhaling"));
        let (rate, effort) = match activity.action {
            SupportedAction::Seated { .. } => return None,
            SupportedAction::Stretch => (rng.random_range(0.14..0.26), 0.10),
            _ => {
                let effort = activity.cardio_form.map_or(0.25, |c| c.effort);
                (rng.random_range(0.21..0.31) + 0.24 * effort, effort)
            }
        };
        Some(Self {
            phase: rng.random_range(0.0..TAU),
            rate,
            aperture: rng.random_range(0.04..0.10) + 0.23 * effort,
        })
    }
    fn apply(&self, seconds: f32, action: &mut Action) {
        let phase = self.phase + TAU * self.rate * seconds;
        let flow = 0.5 + 0.5 * (phase + 0.32 * (0.37 * phase).sin()).sin();
        action.smile *= 0.40;
        action.squint *= 0.40;
        action.brow = action.brow.map(|b| b * 0.55);
        action.jaw = self.aperture * flow * flow;
        action.rounding = 0.38 * action.jaw;
    }
}

impl Timeline {
    pub(crate) fn new(activity: &SupportedActivity, body: &HumanAssembly) -> Option<Self> {
        let motion = activity.facial_motion?;
        let rig = activity.take_rig(body)?;
        let seconds = rig.take_seconds?;
        let track = Track::build(
            FacialMotion { seconds, ..motion },
            pre_roll(motion.seed),
            rig.generator_version,
        );
        Some(Self {
            breathing: Breathing::sample(activity, motion.seed),
            rig: rig.clone(),
            track,
            #[cfg(test)]
            held: false,
        })
    }

    pub(crate) fn seconds(&self) -> f32 {
        self.track.seconds
    }

    pub(crate) fn at(&self, progress: f32) -> Action {
        #[cfg(test)]
        if self.held {
            return Action::default();
        }
        let t = self.track.lead + progress.clamp(0., 1.) * self.track.seconds;
        let mut action = self.track.at_seconds(t);
        if let Some(breath) = &self.breathing {
            breath.apply(t, &mut action);
        }
        action
    }

    pub(crate) fn apply(&self, progress: f32, f: &mut pose::Frame) {
        let action = self.at(progress);
        let parent = f.bones[4];
        let matrices = f.face.get_or_insert_with(|| Box::new([parent; COUNT]));
        **matrices = if action == Action::default() {
            [parent; COUNT]
        } else {
            self.rig.matrices(action, parent)
        };
    }
}

impl Rig {
    // A rotation moves a vertex by at most radius * |angle|. Bounds on the
    // additive terms follow Rig::matrices for unit activation, including jaw
    // plus corner and lip motion. The head parent is rigid or a convex blend
    // of rigid keys, so it cannot increase any of these distances.
    pub(in crate::scene::procedural_indoor::humans::activity) fn travel(
        &self,
        index: usize,
        (lo, hi): binding::Bounds,
    ) -> f32 {
        let radius = |p: Vec3| (lo - p).abs().max((hi - p).abs()).length();
        let mm = self.scale * 0.001;
        let jaw = || 0.105 * radius(self.jaw);
        match index {
            JAW => jaw(),
            UPPER_LID..LOWER_LID => {
                let side = index - UPPER_LID;
                self.closure[side][0].abs() * radius(self.eyes[side]) + self.lid_clearance_m()
            }
            LOWER_LID..UPPER_CORNER => {
                let side = index - LOWER_LID;
                self.closure[side][1].abs() * radius(self.eyes[side])
            }
            UPPER_CORNER..LOWER_CORNER => 9. * mm,
            LOWER_CORNER..BROW => jaw() + 9. * mm,
            BROW..UPPER_LIP => 4. * mm,
            UPPER_LIP => 5. * mm,
            LOWER_LIP => jaw() + 4. * mm,
            TONGUE => jaw() + 3.5 * mm,
            _ => 0.,
        }
    }
}
