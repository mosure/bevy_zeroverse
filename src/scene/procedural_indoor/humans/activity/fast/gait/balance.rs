//! Weight transfers before departure, through a stop, and while waiting.
//! Both shoe plants and the room's authored waypoint clock stay authoritative.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WalkingBalance {
    pub anticipation_s: f32,
    pub settling_s: f32,
    /// Lateral displacement as a fraction of stature.
    pub shift: f32,
    pub turn_anticipation: f32,
    pub wrist_inertia: f32,
}

impl WalkingBalance {
    pub(super) fn sample(rng: &mut impl Rng) -> Self {
        Self {
            anticipation_s: rng.random_range(0.35..0.71),
            settling_s: rng.random_range(0.42..0.94),
            shift: rng.random_range(0.014..0.030),
            turn_anticipation: rng.random_range(0.18..0.49),
            wrist_inertia: rng.random_range(0.14..0.36),
        }
    }

    pub(super) fn valid(self) -> bool {
        (0.30..=0.8).contains(&self.anticipation_s)
            && (0.35..=1.05).contains(&self.settling_s)
            && (0.0..=0.035).contains(&self.shift)
            && (0.0..=0.55).contains(&self.turn_anticipation)
            && (0.0..=0.4).contains(&self.wrist_inertia)
    }
}

#[derive(Default, Clone, Copy)]
pub(super) struct Transfer {
    pub arrival: f32,
    pub departure: f32,
}

fn ease(x: f32) -> f32 {
    let u = x.clamp(0., 1.);
    u * u * (3. - 2. * u)
}

impl Transfer {
    pub(super) fn strength(hold_frames: usize) -> f32 {
        ease(hold_frames as f32 / (0.75 * crate::human_motion::POSE_HZ))
    }

    pub(super) fn sample(
        self,
        form: WalkingBalance,
        hold: bool,
        elapsed: f32,
        remaining: f32,
        phase: f32,
    ) -> Vec2 {
        if !hold
            && (self.arrival == 0. || elapsed >= form.settling_s)
            && (self.departure == 0. || remaining >= form.anticipation_s)
        {
            return Vec2::ZERO;
        }
        let half = 0.5 * (elapsed + remaining);
        // At a shared waypoint the still and moving bouts agree on load and
        // have zero derivative. Very short pauses induce a smaller transfer.
        let arrival = 1. - ease(elapsed / half.min(form.settling_s));
        let departure = 1. - ease(remaining / half.min(form.anticipation_s));
        let lean = self.arrival.abs() * arrival - self.departure.abs() * departure;
        let mut lateral = self.arrival * arrival + self.departure * departure;
        if hold {
            let span = elapsed + remaining;
            let settle = ease(span - 0.6) * (1. - arrival) * (1. - departure);
            let preferred = if self.arrival != 0. {
                self.arrival
            } else {
                self.departure
            };
            lateral += preferred * settle * (0.60 + 0.21 * (phase + 0.87 * elapsed).sin());
        }
        Vec2::new(lateral, if hold { -lean } else { lean })
    }
}
