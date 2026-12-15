//! A short, repeatable exchange from the fitted seated posture. Durations
//! are seconds on the source clock; the chair still owns the world transform.
use super::*;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SeatedPhrases {
    pub period_s: f32,
    pub finger_expression: f32,
    pub strokes: [Stroke; 2],
    /// Small signed yaw and pitch excursions while resting or listening.
    #[serde(default)]
    pub resting_gaze_rad: Vec2,
}

impl SeatedPhrases {
    pub(in crate::scene::procedural_indoor::humans::activity) fn sample(
        h: &IndoorHuman,
        support: &SupportedActivity,
        hz: f32,
        gesture_weight: f32,
        rng: &mut impl Rng,
    ) -> Option<Self> {
        let SupportedAction::Seated { hands } = support.action else {
            return None;
        };
        if hands == [SeatedHandMotion::Still; 2] || gesture_weight <= 0. {
            return None;
        }
        let odds = match h.pose {
            HumanPoseKind::SeatedTalking => 4.6,
            HumanPoseKind::SeatedWorking => 0.27,
            _ => 0.80,
        } * f64::from(gesture_weight);
        if !rng.random_bool(odds / (1. + odds)) {
            return None;
        }
        let tempo = ((hz - 0.15) / 0.30).clamp(0., 1.);
        let period_s = 6.7 - 1.7 * tempo + rng.random_range(-0.5..0.5);
        let mut first_hand = usize::from(support.lead > 0.);
        if hands[first_hand] == SeatedHandMotion::Still {
            first_hand = 1 - first_hand;
        }
        let mut kind = |reply| {
            use StrokeKind::*;
            let choices = match (h.pose, reply) {
                (HumanPoseKind::SeatedTalking, false) => {
                    [Count, OfferPalm, Point, Measure, Sweep, Beckon]
                }
                (HumanPoseKind::SeatedWorking, false) => {
                    [WristWave, Point, Beat, TraceLoop, OfferPalm, ForearmWave]
                }
                (_, false) => [RaiseHand, RaiseHand, Greeting, WristWave, Beckon, Point],
                (_, true) => [Beat, OfferPalm, Count, TraceLoop, OpenHands, Sweep],
            };
            choices[rng.random_range(0..choices.len())]
        };
        let kinds = [kind(false), kind(true)];
        let strokes = std::array::from_fn(|i| {
            let kind = kinds[i];
            let right = if i == 1
                && hands[1 - first_hand] != SeatedHandMotion::Still
                && rng.random_bool(0.50)
            {
                1 - first_hand
            } else {
                first_hand
            };
            let extent = if matches!(kind, StrokeKind::OpenHands | StrokeKind::Measure) {
                rng.random_range(0.66..0.94)
            } else {
                rng.random_range(0.0..0.27)
            };
            Stroke {
                kind,
                start_s: (if i == 0 {
                    rng.random_range(0.035..0.095)
                } else {
                    rng.random_range(0.535..0.595)
                }) * period_s,
                duration_s: rng.random_range(0.30..0.39) * period_s,
                peak_fraction: rng.random_range(0.33..0.42),
                hold_fraction: rng.random_range(0.23..0.34),
                right_lead: right != 0,
                width: rng.random_range(0.18..0.90),
                height: rng.random_range(0.16..0.94),
                other_hand: extent,
                carry_into_next: 0.,
                wave_arc: kind.is_wave().then(|| WaveArc {
                    frequency_hz: if rng.random_bool(0.5) { 1. } else { -1. }
                        * rng.random_range(1.02..1.96),
                    incline_rad: rng.random_range(-0.56..0.56),
                    rhythm: None,
                }),
            }
        });
        Some(Self {
            period_s,
            strokes,
            finger_expression: rng.random_range(0.72..1.),
            resting_gaze_rad: Vec2::new(
                rng.random_range(0.033..0.093) * if rng.random_bool(0.5) { 1. } else { -1. },
                rng.random_range(0.013..0.039) * if rng.random_bool(0.5) { 1. } else { -1. },
            ),
        })
    }

    pub(in super::super) fn valid(&self) -> bool {
        (4.0..=8.).contains(&self.period_s)
            && (0.0..=1.).contains(&self.finger_expression)
            && self
                .resting_gaze_rad
                .abs()
                .cmple(Vec2::new(0.10, 0.05))
                .all()
            && self.strokes.iter().all(|s| {
                s.start_s >= 0.
                    && s.start_s + s.duration_s <= self.period_s
                    && s.valid_shape()
                    && s.carry_into_next == 0.
            })
            && self.strokes[0].start_s + self.strokes[0].duration_s <= self.strokes[1].start_s
    }
}
