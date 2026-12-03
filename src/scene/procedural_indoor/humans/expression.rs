//! Resting facial actions for the current activity. Both lip loops deform
//! together. The underlying eye centres, bite and skeletal joints stay fixed.
use super::{stream, HumanPoseKind};
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Expression {
    /// Closed-mouth commissure lift. A negative value turns the corners down.
    pub smile: f32,
    /// Difference in engagement between the left and right corners.
    pub asymmetry: f32,
    /// Gentle compression around the centre of the vermilion.
    pub lip_press: f32,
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
        }
    }
    pub(super) fn valid(self) -> bool {
        (-0.35..=1.).contains(&self.smile)
            && self.asymmetry.abs() <= 0.23
            && (0.0..=0.85).contains(&self.lip_press)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
