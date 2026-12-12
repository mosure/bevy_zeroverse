//! Standing bends and low reaches on the room's 20 Hz motion clock.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lowering {
    pub start_s: f32,
    pub duration_s: f32,
    pub descent_fraction: f32,
    pub hold_fraction: f32,
    /// Low values favor a hip hinge. High values lower the hips further.
    pub knee_share: f32,
    pub right_hand: bool,
    /// Hand landmark above the local floor, as a fraction of stature.
    pub height_fraction: f32,
    /// Offset forward and outward from the leading shoe, in stature units.
    pub forward_fraction: f32,
    pub outward_fraction: f32,
    pub counterbalance: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FloorMotion {
    pub efforts: Vec<Lowering>,
}

impl FloorMotion {
    pub(super) fn sample(take: &Take, seed: u64, frames: usize) -> Option<Self> {
        let height = match take.action {
            Action::FloorReach => 0.023..0.066,
            Action::Bend => 0.15..0.29,
            _ => return None,
        };
        let mut rng = stream(seed, u64::from_le_bytes(*b"FloorAim"));
        let period = take.frequency_hz.recip().clamp(3.3, 9.5);
        let mut start_s = rng.random_range(-1.55..0.38);
        let mut efforts = Vec::new();
        while start_s <= (frames - 1) as f32 / 20. {
            let duration_s = (period * rng.random_range(0.54..0.82)).clamp(2.3, 6.0);
            efforts.push(Lowering {
                start_s,
                duration_s,
                descent_fraction: rng.random_range(0.33..0.48),
                hold_fraction: rng.random_range(0.10..0.27),
                knee_share: rng.random_range(0.04..0.96),
                right_hand: (take.lead > 0.) ^ rng.random_bool(0.28),
                height_fraction: rng.random_range(height.clone()),
                forward_fraction: rng.random_range(0.025..0.10),
                outward_fraction: rng.random_range(0.046..0.105),
                counterbalance: rng.random(),
            });
            start_s += duration_s + (period * rng.random_range(0.17..0.55)).clamp(0.55, 3.5);
        }
        Some(Self { efforts })
    }

    pub(super) fn valid(&self, action: Action, frames: usize) -> bool {
        let height = match action {
            Action::Bend => 0.15..=0.29,
            Action::FloorReach => 0.023..=0.066,
            _ => return false,
        };
        (1..=24).contains(&self.efforts.len())
            && self.efforts.iter().all(|e| {
                (-1.55..=(frames - 1) as f32 / 20.).contains(&e.start_s)
                    && (2.3..=6.).contains(&e.duration_s)
                    && (0.33..=0.48).contains(&e.descent_fraction)
                    && (0.10..=0.27).contains(&e.hold_fraction)
                    && (0.04..=0.96).contains(&e.knee_share)
                    && height.contains(&e.height_fraction)
                    && (0.025..=0.10).contains(&e.forward_fraction)
                    && (0.046..=0.105).contains(&e.outward_fraction)
                    && (0.0..=1.).contains(&e.counterbalance)
            })
            && self
                .efforts
                .windows(2)
                .all(|w| w[0].start_s + w[0].duration_s <= w[1].start_s)
    }
}
