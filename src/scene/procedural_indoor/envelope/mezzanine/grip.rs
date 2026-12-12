//! Graspable rails on the walking side of stair guards. The construction
//! guide runs below the tread noses; the grip follows the noses themselves.
use super::*;
use crate::scene::procedural_indoor::{
    domain::metric_quantiles, layout::stream, objects::Assembly,
};
use rand::Rng;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StairGrip {
    /// Top above the nosing line and the walking surface on level landings.
    pub height_m: f32,
    pub diameter_m: f32,
    pub finger_gap_m: f32,
}

impl StairGrip {
    pub(super) fn sample(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"StairHnd"));
        Self {
            height_m: metric_quantiles(&mut r, [0.871, 0.886, 0.914, 0.943, 0.953]),
            diameter_m: r.random_range(0.032..0.046),
            finger_gap_m: r.random_range(0.039..0.054),
        }
    }
    /// Distance from the guard centerline to the grip's innermost face.
    pub fn projection(self, guard: &super::super::guardrail::GuardSection) -> f32 {
        guard.padding() + self.finger_gap_m + self.diameter_m
    }
    pub(super) fn valid(self, m: &Mezzanine, c: &Construction) -> bool {
        (0.865..=0.96).contains(&self.height_m)
            && (0.032..=0.05).contains(&self.diameter_m)
            && (0.038..=0.060).contains(&self.finger_gap_m)
            && m.stair_width() - 2. * self.projection(&c.guard) >= 0.80
    }

    pub(super) fn build(self, a: &mut Assembly, m: &Mezzanine, c: &Construction, posts: &[Vec3]) {
        let axis = m.stair_axis;
        let cross = 1 - axis;
        let run = m.stair_max[axis] - m.stair_min[axis];
        let tread = m.tread_depth();
        let rise = m.riser_height();
        let radius = self.diameter_m * 0.5;
        let inset = self.projection(&c.guard) - radius;
        let landing = c
            .landing
            .as_ref()
            .map(|l| ((l.after_riser - 1) as f32 * tread, l.extra_run));
        let crown = |d: f32| {
            let level = landing.map_or(0., |(start, length)| (d - start).clamp(0., length));
            ((1. + (d - level) / tread) * rise).min(m.deck.height) + self.height_m
        };
        for (edge, sign) in [(m.stair_min[cross], 1.), (m.stair_max[cross], -1.)] {
            let center = |d: f32| m.point(d, edge + sign * inset, crown(d) - radius);
            let inward = (center(0.) - m.point(0., edge, crown(0.) - radius)).normalize();
            let grip = a.part(c.guard.handrail, "other_structure");
            // A continuous capped grip spans the nosings. The round stock and
            // its bends share a cross-flight normal, including at the landing.
            let mut path = Vec::with_capacity(5);
            path.push(center(-0.018));
            if let Some((start, length)) = landing {
                path.push(center(start));
                path.push(center(start + length));
            }
            path.push(center(run - tread));
            path.push(center(run + 0.012));
            grip.planar_tube(&path, radius, 12, inward);

            // Saddles under both closed ends and all intermediate bays meet
            // the actual posts. Their rounded elbows turn in the cross plane.
            let brackets = a.part(c.guard.frame, "other_structure");
            let start = m.point(0., edge, 0.);
            let direction = (m.point(run, edge, 0.) - start).normalize();
            for &post in posts {
                let d = (post - start).dot(direction);
                if (post.xz()[cross] - edge).abs() > 0.001 || d < -0.001 || d > run + 0.001 {
                    continue;
                }
                let seat = center(d) - Vec3::Y * (radius * 0.82);
                let elbow = seat - Vec3::Y * 0.105;
                brackets.planar_tube(
                    &[
                        elbow - inward * (inset - c.guard.post_width * 0.20),
                        elbow - inward * 0.016,
                        elbow + Vec3::Y * 0.009,
                        seat,
                    ],
                    0.009,
                    8,
                    direction,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests;
