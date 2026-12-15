//! Fit an upright sitter to a real seat. The chair origin remains the anchor
//! for rolling and swivelling. Translation is internal to the seated pose.
use super::*;
use crate::scene::procedural_indoor::objects::chairs::PanSize;

pub(in crate::scene::procedural_indoor) const VERSION: u32 = 494;

/// Distances are in the occupant's local frame. A positive pitch raises
/// the heel. The ankle lifts by the same amount that the toe rotates down.
#[derive(Debug, Copy, Clone, PartialEq, Serialize, Deserialize)]
pub struct PanPosture {
    /// Forward extent of the surface including the pad offset.
    pub front_m: f32,
    pub forward_m: f32,
    pub heel_pitch_rad: f32,
}

impl PanPosture {
    pub(in crate::scene::procedural_indoor::humans) const MAX_SLIDE: f32 = 0.075;
    const MAX_ROLL: f32 = 0.435;

    /// The input joints have already been solved at the installed pan height.
    /// Keep the bend behind the knee beyond the front of a deep cushion, then
    /// raise low knees enough to make room for the dressed underside. A slack
    /// allowance per wearer keeps the same chair from imposing one posture.
    pub(in super::super) fn fit(h: &IndoorHuman, height: f32, pan: PanSize) -> Self {
        let s = h.stature / 1.75;
        let [left, right] = [h.joints[14], h.joints[18]];
        let gap = -left.z.max(right.z) - 0.5 * pan.depth;
        let build = h.build - 1.;
        let ease = h
            .appearance
            .as_ref()
            .map_or(0., |a| a.garment.trouser_ease - 0.014);
        let mut rng = stream(h.seed, u64::from_le_bytes(*b"SeatedIK"));
        let clearance = rng.random_range(0.150..0.171) * s.sqrt() + 0.035 * build + 0.6 * ease;
        let forward_m = (clearance - gap).clamp(0., Self::MAX_SLIDE);
        let overhang = (pan.depth - 0.46 - 2. * forward_m).max(0.);
        let knee = height
            + rng.random_range(0.046..0.062) * s
            + 0.034 * build
            + 0.15 * overhang
            + 0.5 * ease;
        let heel_pitch_rad = ((knee - left.y.min(right.y)) / (0.155 * s)).clamp(0., Self::MAX_ROLL);
        Self {
            front_m: pan.front,
            forward_m,
            heel_pitch_rad,
        }
    }

    pub(in super::super) fn valid(self) -> bool {
        (0.0..=Self::MAX_SLIDE).contains(&self.forward_m)
            && (0.0..=Self::MAX_ROLL).contains(&self.heel_pitch_rad)
            && self.front_m > 0.
            && self.front_m <= 0.30
    }

    pub(super) fn pivot(self, toe: Vec3) -> (f32, f32, Vec3) {
        let rolled = Quat::from_rotation_x(-self.heel_pitch_rad) * toe;
        (self.forward_m, toe.y - rolled.y, rolled)
    }
}

#[cfg(test)]
mod tests;
