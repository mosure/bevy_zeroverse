//! Free arms swing about the shoulder. The elbow opens on the backswing
//! and flexes on the return, with less excursion on a slow approach.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PaceResponse {
    /// Scale of upper-body pitch while gaining speed or braking.
    pub lean_rad: f32,
    pub resting_elbow_rad: [f32; 2],
    pub shoulder_arc_rad: f32,
    pub elbow_arc_rad: f32,
    /// Inward inclination of the forward swing relative to the sagittal plane.
    pub inward_rad: f32,
}

impl PaceResponse {
    pub(super) fn sample(drive: f32, rng: &mut impl Rng) -> Self {
        let rest = rng.random_range(0.21..0.46);
        let offset = rng.random_range(-0.065..0.065);
        Self {
            resting_elbow_rad: [rest - offset, rest + offset],
            shoulder_arc_rad: rng.random_range(0.25..0.49) + 0.13 * drive,
            elbow_arc_rad: rng.random_range(0.17..0.41) + 0.16 * drive,
            inward_rad: rng.random_range(-0.04..0.20),
            lean_rad: rng.random_range(0.045..0.11),
        }
    }

    pub(super) fn valid(self) -> bool {
        self.resting_elbow_rad
            .iter()
            .all(|v| (0.12..=0.55).contains(v))
            && (0.23..=0.65).contains(&self.shoulder_arc_rad)
            && (0.15..=0.60).contains(&self.elbow_arc_rad)
            && (-0.06..=0.22).contains(&self.inward_rad)
            && (0.035..=0.12).contains(&self.lean_rad)
    }
}

pub(in super::super) struct FittedSwing {
    down: Vec3,
    forward: Vec3,
    upper_fraction: f32,
    resting_elbow: f32,
    shoulder_arc: f32,
    elbow_arc: f32,
    hold: f32,
}

impl FittedSwing {
    pub(in super::super) fn new(
        form: PaceResponse,
        side: usize,
        upper: f32,
        lower: f32,
        carriage: WalkingCarriage,
    ) -> Self {
        let sign = [-1., 1.][side];
        let hold = carriage.response.map_or(0., |r| r.arm_hold[side]);
        let (out, vertical) = (0.095 + 0.065 * carriage.elbow_flexion + 0.055 * hold).sin_cos();
        let (across, along) = form.inward_rad.sin_cos();
        Self {
            down: Vec3::new(sign * out, -vertical, 0.),
            forward: Vec3::NEG_Z * along - Vec3::new(sign * vertical, out, 0.) * across,
            upper_fraction: upper / (upper + lower),
            resting_elbow: form.resting_elbow_rad[side],
            shoulder_arc: form.shoulder_arc_rad,
            elbow_arc: form.elbow_arc_rad,
            hold,
        }
    }

    /// Wrist goal in arm spans and elbow pole in the chest frame. Deriving
    /// both from the same plane keeps the elbow hinge stable near extension.
    pub(in super::super) fn pose(&self, swing: f32, pace: f32) -> (Vec3, Vec3) {
        let swing = swing.clamp(-1.25, 1.25) * (1. - 0.78 * self.hold);
        let shoulder =
            -0.28 * self.resting_elbow + self.shoulder_arc * (0.53 + 0.57 * pace) * swing;
        let free_elbow =
            (self.resting_elbow + self.elbow_arc * pace * (0.28 + 0.72 * swing)).clamp(0.13, 1.20);
        let bend = free_elbow + self.hold * (1.21 - free_elbow);
        let (su, cu) = shoulder.sin_cos();
        let (sl, cl) = (shoulder + bend).sin_cos();
        let upper = self.down * cu + self.forward * su;
        let lower = self.down * cl + self.forward * sl;
        (
            lower.lerp(upper, self.upper_fraction),
            self.down * su - self.forward * cu,
        )
    }
}
