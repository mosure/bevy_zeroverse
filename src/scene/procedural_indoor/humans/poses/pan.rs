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
    /// Minimum forward reach at each shoe, in order of the ankle joints.
    /// Stored only when a foot could meet the floor hardware.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_ankle_reach_m: Option<[f32; 2]>,
}

impl PanPosture {
    pub(in crate::scene::procedural_indoor::humans) const MAX_SLIDE: f32 = 0.075;
    const MAX_ROLL: f32 = 0.435;

    // A centred pan has at most 275 mm of bearing at the front and
    // 15 mm of turnover. The only deeper supported seat is a lounge
    // cushion over a closed case. Validation pairs every lip to its pan.
    const UPRIGHT_FRONT_M: f32 = 0.30;

    /// Extra travel to reach the edge of a deep lounge cushion. Limit
    /// the forward perch relative to the lip, not the centre of the case.
    pub(in crate::scene::procedural_indoor::humans) fn travel(front_m: f32) -> f32 {
        Self::MAX_SLIDE + (front_m - Self::UPRIGHT_FRONT_M).max(0.)
    }

    /// The input joints have already been solved at the installed pan height.
    /// Keep the bend behind the knee beyond the front of a deep cushion, then
    /// raise low knees enough to make room for the dressed underside. A slack
    /// allowance per wearer keeps the same chair from imposing one posture.
    pub(in super::super) fn fit(h: &IndoorHuman, height: f32, pan: PanSize) -> Self {
        let s = h.stature / 1.75;
        let [left, right] = [h.joints[14], h.joints[18]];
        let reach = if pan.front > Self::UPRIGHT_FRONT_M {
            pan.front
        } else {
            0.5 * pan.depth
        };
        let gap = -left.z.max(right.z) - reach;
        let build = h.build - 1.;
        let ease = h
            .appearance
            .as_ref()
            .map_or(0., |a| a.garment.trouser_ease - 0.014);
        let mut rng = stream(h.seed, u64::from_le_bytes(*b"SeatedIK"));
        let clearance = rng.random_range(0.150..0.171) * s.sqrt() + 0.035 * build + 0.6 * ease;
        let forward_m = (clearance - gap).clamp(0., Self::travel(pan.front));
        let overhang = (2. * reach - 0.46 - 2. * forward_m).max(0.);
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
            min_ankle_reach_m: None,
        }
    }

    pub(in super::super) fn valid(self) -> bool {
        (0.0..=Self::travel(self.front_m)).contains(&self.forward_m)
            && (0.0..=Self::MAX_ROLL).contains(&self.heel_pitch_rad)
            && self.front_m > 0.
            && self.front_m <= 0.51
            && self.min_ankle_reach_m.is_none_or(|pair| {
                self.front_m <= Self::UPRIGHT_FRONT_M
                    && pair.into_iter().all(|r| (0.0..=0.58).contains(&r))
            })
    }

    /// Pull a loose chair back beneath a stationary sitter. Both the
    /// pelvis and the planted heel targets must move in chair space so a
    /// subsequent pose solve keeps each foot at its original world point.
    pub(in super::super) fn pulled_back(mut self, distance: f32) -> Option<Self> {
        // A deep chair has a closed case with a different ankle constraint.
        if Self::travel(self.front_m) > Self::MAX_SLIDE
            || !(distance > 0. && distance <= Self::MAX_SLIDE - self.forward_m)
        {
            return None;
        }
        self.forward_m = (self.forward_m + distance).min(Self::MAX_SLIDE);
        if let Some(limits) = &mut self.min_ankle_reach_m {
            for limit in limits {
                *limit += distance;
            }
        }
        self.valid().then_some(self)
    }

    /// A lounge seat has a solid apron where a spindle chair has space
    /// for a tucked heel. As the ankle approaches it, ease the setback
    /// down rather than planting everyone's heels on a single line.
    pub(super) fn ankle_z(self, foot: usize, requested: f32, scale: f32, build: f32) -> f32 {
        let (limit, ease) = if let Some(reach) = self.min_ankle_reach_m {
            (-reach[foot], 0.025 * scale)
        } else if self.front_m > Self::UPRIGHT_FRONT_M {
            (-self.front_m - 0.096 * scale * build.sqrt(), 0.052 * scale)
        } else {
            return requested;
        };
        let gap = limit - requested;
        if gap >= ease {
            requested
        } else {
            // Value and slope agree at the transition.
            limit - ease * ease / (2. * ease - gap)
        }
    }

    pub(super) fn pivot(self, toe: Vec3) -> (f32, f32, Vec3) {
        let rolled = Quat::from_rotation_x(-self.heel_pitch_rad) * toe;
        (self.forward_m, toe.y - rolled.y, rolled)
    }
}

#[cfg(test)]
mod tests;
