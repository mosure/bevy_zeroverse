//! A free hand can face up, down or across even at the same elbow and
//! wrist positions. Resolve against the shaped arm, never the room axes.
use super::*;

/// The neutral plane is the plane through the upper and lower arm, thumb
/// toward the shoulder. A positive turn rolls the palm toward the desk.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PalmPose {
    pub pronation_rad: f32,
    /// Release of the natural bend at the knuckles, from zero to one.
    pub opening: f32,
}

impl PalmPose {
    pub(super) fn sample(seed: u64, pose: HumanPoseKind) -> Option<[Self; 2]> {
        use HumanPoseKind::*;
        if !matches!(
            pose,
            SeatedTalking | SeatedListening | SeatedWorking | StandingReading | StandingPreparing
        ) {
            return None;
        }
        let mut r = stream(seed, u64::from_le_bytes(*b"PalmRoll"));
        Some(std::array::from_fn(|_| {
            let (pronation_rad, opening) = match pose {
                StandingReading => (r.random_range(-0.87..0.22), r.random_range(0.10..0.81)),
                SeatedTalking => (r.random_range(-0.79..1.24), r.random_range(0.03..0.90)),
                SeatedWorking | StandingPreparing if r.random_bool(0.74) => {
                    (r.random_range(0.68..1.51), r.random_range(0.08..0.92))
                }
                _ => (r.random_range(-0.37..1.20), r.random_range(0.02..0.73)),
            };
            Self {
                pronation_rad,
                opening,
            }
        }))
    }
    pub(in super::super) fn valid(self) -> bool {
        (-std::f32::consts::FRAC_PI_2..=std::f32::consts::FRAC_PI_2).contains(&self.pronation_rad)
            && (0.0..=1.).contains(&self.opening)
    }

    pub(in super::super) fn free(h: &IndoorHuman, joints: &[Vec3], arm: usize) -> Option<Self> {
        let p = h.pose_program.as_ref()?;
        let pose = p.palm_pose?[arm];
        if p.exercise.is_some()
            || p.free_hands.is_none()
            || h.worktop_contact.as_ref().is_some_and(|c| c.palms[arm])
            || lap::palm_down(h, joints, arm)
        {
            return None;
        }
        Some(pose)
    }

    /// The fitted elbow sets the neutral thumb direction. Ease out where the
    /// arm is nearly straight, as its bend plane then becomes ill-defined.
    /// Restrict the correction to avoid twisting the wrist skin through itself.
    pub(in super::super) fn turn(self, m: Mat4, dorsal: Vec3, joints: &[Vec3], arm: usize) -> Mat4 {
        let [s, e, w, p] = std::array::from_fn(|i| joints[5 + arm * 4 + i]);
        let axis = (p - w).normalize_or_zero();
        let along = (w - e).normalize_or_zero();
        let up = (s - e).normalize_or_zero().reject_from_normalized(along);
        let bend = up.length();
        if bend <= 0.14 || axis.dot(along) < 0.54 {
            return m;
        }
        let up = up / bend;
        let side = if arm == 0 { -1. } else { 1. };
        let out = along.cross(up) * side;
        let (sn, cs) = self.pronation_rad.sin_cos();
        let aim = Quat::from_rotation_arc(along, axis) * (cs * out + sn * up);
        let old = m.transform_vector3(dorsal);
        let angle = axis.dot(old.cross(aim)).atan2(old.dot(aim));
        let t = ((bend - 0.14) / 0.39).min(1.);
        let rotation =
            Quat::from_axis_angle(axis, angle.clamp(-0.94, 0.94) * t * t * (3. - 2. * t));
        Mat4::from_translation(w) * Mat4::from_quat(rotation) * Mat4::from_translation(-w) * m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palm_replay_keeps_asymmetry_and_bent_fingers_in_the_population() {
        let mut matched = 0;
        let mut relaxed = 0;
        let mut extended = 0;
        for seed in 0..512 {
            let make = || PalmPose::sample(seed, HumanPoseKind::SeatedWorking).unwrap();
            let pair = make();
            assert_eq!(pair, make());
            assert!(pair.into_iter().all(PalmPose::valid));
            matched += usize::from((pair[0].pronation_rad - pair[1].pronation_rad).abs() < 0.18);
            relaxed += usize::from(pair.iter().all(|p| p.opening < 0.29));
            extended += usize::from(pair.iter().all(|p| p.opening > 0.68));
            assert!(PalmPose::sample(seed, HumanPoseKind::Cycling).is_none());
        }
        assert!((40..230).contains(&matched));
        assert!((8..100).contains(&relaxed) && (8..100).contains(&extended));
    }
}
