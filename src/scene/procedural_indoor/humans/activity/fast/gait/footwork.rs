use super::*;

/// Personal cadence at the authored step length, airborne timing and outward
/// foot progression angles in radians. Positive angles point away from the other shoe.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Footwork {
    pub cadence_hz: f32,
    pub lift_peak: f32,
    pub heel_recovery: f32,
    pub toe_out_rad: [f32; 2],
}

impl Footwork {
    pub(super) fn sample(drive: f32, rng: &mut impl Rng) -> Self {
        let toe_out = rng.random_range(-0.015..0.19);
        let asymmetry = rng.random_range(-0.048..0.048);
        Self {
            cadence_hz: rng.random_range(1.50..1.89) + 0.22 * drive,
            lift_peak: rng.random_range(0.32..0.46),
            heel_recovery: rng.random_range(0.055..0.15),
            toe_out_rad: [toe_out + asymmetry, toe_out - asymmetry],
        }
    }

    pub(super) fn valid(self) -> bool {
        (1.25..=2.25).contains(&self.cadence_hz)
            && (0.30..=0.50).contains(&self.lift_peak)
            && (0.0..=0.16).contains(&self.heel_recovery)
            && self.toe_out_rad.iter().all(|v| (-0.09..=0.26).contains(v))
    }

    pub(super) fn step_length(self, speed: f32, preferred_m: f32, stature: f32) -> f32 {
        // Share a change in speed between cadence and stride length. Bound both
        // the turnover rate and leg extension at the extremes of the route sampler.
        let cadence = (speed * self.cadence_hz / preferred_m)
            .sqrt()
            .clamp(1.05, 2.40);
        (speed / cadence).clamp(0.12 * stature, 0.40 * stature)
    }

    pub(super) fn shoe_yaws(self, joints: &[Vec3]) -> [f32; 2] {
        std::array::from_fn(|i| {
            let ankle = 15 + 4 * i;
            let toes = joints[ankle + 1] - joints[ankle];
            let bind = (-toes.x).atan2(-toes.z);
            let target = [1., -1.][i] * self.toe_out_rad[i];
            // Preserve unusual fitted stances without twisting the ankle through
            // a large angle just to meet the sampled progression angle.
            ((target - bind + PI).rem_euclid(TAU) - PI).clamp(-0.35, 0.35)
        })
    }
}
