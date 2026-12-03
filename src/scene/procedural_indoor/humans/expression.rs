//! Resting facial actions for the current activity. Both lip loops deform
//! together. The underlying eye centres, bite and skeletal joints stay fixed.
use super::{stream, HumanPoseKind};
use rand::Rng;
use serde::{Deserialize, Serialize};

/// Resting eye and brow expression in head space. The two lids continue to
/// follow binocular fixation, independently of the asymmetry in the brows.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EyeAction {
    /// Positive opens the eyes, negative narrows them.
    pub opening: f32,
    /// Brow displacement at the nose and temple, in rest-head metres.
    pub inner_lift_m: f32,
    pub outer_lift_m: f32,
    /// Signed difference in engagement across the face.
    pub emphasis: f32,
}

impl EyeAction {
    fn sample(seed: u64, engaged: f64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"EyeAct01"));
        let opening = if r.random_bool(engaged) {
            r.random_range(-0.88..0.28)
        } else {
            r.random_range(-0.24..0.98)
        };
        Self {
            opening,
            inner_lift_m: r.random_range(-0.0029..0.0039) + 0.0018 * opening,
            outer_lift_m: r.random_range(-0.0019..0.0035) + 0.0010 * opening,
            emphasis: r.random::<f32>() - r.random::<f32>(),
        }
    }

    fn valid(self) -> bool {
        (-1.0..=1.).contains(&self.opening)
            && (-1.0..=1.).contains(&self.emphasis)
            && (-0.005..=0.006).contains(&self.inner_lift_m)
            && (-0.003..=0.005).contains(&self.outer_lift_m)
    }

    pub(crate) fn brow_lift(self, side: usize, outward: f32) -> f32 {
        let lift = self.inner_lift_m + (self.outer_lift_m - self.inner_lift_m) * outward;
        let signed = if side == 0 {
            self.emphasis
        } else {
            -self.emphasis
        };
        lift + signed * (0.0012 + 0.0022 * outward)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Expression {
    /// Closed-mouth commissure lift. A negative value turns the corners down.
    pub smile: f32,
    /// Difference in engagement between the left and right corners.
    pub asymmetry: f32,
    /// Gentle compression around the centre of the vermilion.
    pub lip_press: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eyes: Option<EyeAction>,
}

impl Expression {
    pub(super) fn sample(seed: u64, pose: HumanPoseKind) -> Self {
        use HumanPoseKind::*;
        let mut rng = stream(seed, u64::from_le_bytes(*b"FacePose"));
        let (social, engaged) = match pose {
            StandingConversation | SeatedTalking | StandingPresenting => (0.57, 0.28),
            SeatedListening | StandingRelaxed => (0.36, 0.23),
            SeatedWorking | StandingReading | StandingPreparing => (0.15, 0.50),
            _ => (0.22, 0.38),
        };
        let draw = rng.random::<f32>();
        let smile = if draw < social {
            rng.random_range(0.19..0.96)
        } else if draw < social + 0.10 {
            rng.random_range(-0.35..-0.09)
        } else {
            rng.random_range(-0.06..0.18)
        };
        Self {
            smile,
            asymmetry: (rng.random::<f32>() - rng.random::<f32>()) * 0.23,
            lip_press: if rng.random_bool(engaged) {
                rng.random_range(0.28..0.84) * (1. - 0.65 * smile.max(0.))
            } else {
                rng.random_range(0.0..0.22)
            },
            eyes: Some(EyeAction::sample(seed, engaged)),
        }
    }
    pub(super) fn lid_angles(self, rest: [f32; 2], follow: f32) -> [[f32; 2]; 2] {
        let Some(eyes) = self.eyes else {
            return [[rest[0] + follow, rest[1]]; 2];
        };
        std::array::from_fn(|side| {
            let signed = if side == 0 {
                eyes.emphasis
            } else {
                -eyes.emphasis
            };
            let opening = eyes.opening + 0.20 * signed;
            [
                (rest[0] + follow - 0.085 - 0.155 * opening).clamp(-0.17, 0.264),
                (rest[1] + 0.029 * self.smile.max(0.) - 0.035 * opening).clamp(-0.028, 0.079),
            ]
        })
    }
    pub(super) fn valid(self) -> bool {
        (-0.35..=1.).contains(&self.smile)
            && self.asymmetry.abs() <= 0.23
            && (0.0..=0.85).contains(&self.lip_press)
            && self.eyes.is_none_or(EyeAction::valid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn eye_actions_replay_and_allow_alert_and_narrowed_eyes_for_each_task() {
        for pose in [
            HumanPoseKind::StandingConversation,
            HumanPoseKind::SeatedWorking,
            HumanPoseKind::StandingRelaxed,
            HumanPoseKind::StandingPresenting,
        ] {
            let mut counts = [0_usize; 4];
            for seed in 0..1024 {
                let mut e = Expression::sample(seed, pose);
                let a = e.eyes.unwrap();
                assert!(e.valid());
                assert_eq!(Expression::sample(seed, pose), e);
                counts[0] += usize::from(a.opening < -0.35);
                counts[1] += usize::from(a.opening > 0.5);
                let gap = a.brow_lift(0, 1.) - a.brow_lift(1, 1.);
                counts[2] += usize::from(gap < -0.002);
                counts[3] += usize::from(gap > 0.002);
                let rest = [0.04, 0.03];
                let follow = 0.025;
                for [upper, lower] in e.lid_angles(rest, follow) {
                    assert!((-0.17..=0.264).contains(&upper) && (-0.028..=0.079).contains(&lower));
                }
                e.eyes = None;
                let legacy = serde_json::to_value(e).unwrap();
                assert!(legacy.get("eyes").is_none());
                let old: Expression = serde_json::from_value(legacy).unwrap();
                assert_eq!(
                    old.lid_angles(rest, follow),
                    [[rest[0] + follow, rest[1]]; 2]
                );
            }
            println!(
                "{pose:?} narrowed/open eyes and raised outer brow left/right, n=1024: {counts:?}"
            );
            assert!(counts.iter().all(|&n| n > 80));
        }
        let mut e = Expression::sample(42, HumanPoseKind::SeatedWorking);
        e.eyes.as_mut().unwrap().outer_lift_m = f32::NAN;
        assert!(!e.valid());
    }
    #[test]
    fn activity_changes_the_distribution_but_allows_the_same_expressions() {
        let mut distinct = [0; 3];
        for (slot, pose) in [
            HumanPoseKind::SeatedTalking,
            HumanPoseKind::StandingRelaxed,
            HumanPoseKind::SeatedWorking,
        ]
        .into_iter()
        .enumerate()
        {
            let mut counts = [0; 3];
            for seed in 0..1024 {
                let e = Expression::sample(seed, pose);
                assert!(e.valid());
                assert_eq!(e, Expression::sample(seed, pose));
                counts[if e.smile >= 0.19 {
                    2
                } else if e.smile <= -0.09 {
                    0
                } else {
                    1
                }] += 1;
            }
            assert!(counts.iter().all(|&n| n > 60), "{pose:?} {counts:?}");
            distinct[slot] = counts[2];
            println!("{pose:?} downturned/neutral/smiling {counts:?} across 1024 seeds");
        }
        assert!(distinct[0] > distinct[1] + 130 && distinct[1] > distinct[2] + 130);
    }
}
