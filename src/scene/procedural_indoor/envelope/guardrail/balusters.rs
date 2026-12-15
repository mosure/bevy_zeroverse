//! Open guard infills. A single stock section and rhythm repeat across the
//! installation. The saw cuts follow the rake while each upright stays plumb.
use super::*;
use crate::scene::procedural_indoor::geometry::{stock::TimberCuts, Geometry};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum BalusterProfile {
    Square,
    Round,
    Blade { yaw_radians: f32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Balusters {
    pub profile: BalusterProfile,
    /// Finished stock dimensions before rotating a blade in plan.
    pub width_m: f32,
    pub depth_m: f32,
    /// Clear opening between two members of a pair. A short bay can use singles.
    pub pair_gap_m: Option<f32>,
    pub shoe_width_m: f32,
    pub shoe_depth_m: f32,
}

impl Balusters {
    pub(super) fn sample(s: &GuardSection) -> Option<Self> {
        if !matches!(s.infill, Infill::Pickets | Infill::Slats) {
            return None;
        }
        let mut rng = stream(s.seed, u64::from_le_bytes(*b"Baluster"));
        let shoe_width_m = s.post_width * rng.random_range(0.76..0.90);
        let limit = (shoe_width_m - 0.003).min(0.80 * s.handrail_width);
        // Transfer the nominal width percentile to stock that fits both rails.
        // Clamping every oversize picket to its cap would pile up at one size.
        let fraction = ((s.infill_width - 0.014) / 0.046).clamp(0., 1.);
        let (profile, width_m, depth_m) = if s.infill == Infill::Pickets {
            let size = 0.012 + fraction * (limit - 0.012);
            let profile = if rng.random_bool(if s.panel.is_cut_timber() { 0.22 } else { 0.46 }) {
                BalusterProfile::Round
            } else {
                BalusterProfile::Square
            };
            (profile, size, size)
        } else {
            let width = 0.026 + fraction * 0.034;
            let depth = s.panel_thickness.min(limit * 0.78);
            // Reserve the full unrotated thickness before spending the
            // remaining transverse clearance on blade angle.
            let max_yaw = ((limit - depth) / width).min(0.5).asin();
            let yaw_radians = if rng.random_bool(0.58) {
                let turn = rng.random_range(0.5..0.98) * max_yaw;
                if rng.random_bool(0.5) {
                    turn
                } else {
                    -turn
                }
            } else {
                0.
            };
            (BalusterProfile::Blade { yaw_radians }, width, depth)
        };
        Some(Self {
            profile,
            width_m,
            depth_m,
            pair_gap_m: rng
                .random_bool(0.30)
                .then(|| s.infill_gap * rng.random_range(0.31..0.64)),
            shoe_width_m,
            shoe_depth_m: rng.random_range(0.019..0.036),
        })
    }

    pub fn yaw_radians(self) -> f32 {
        match self.profile {
            BalusterProfile::Blade { yaw_radians } => yaw_radians,
            _ => 0.,
        }
    }

    /// Extents parallel and perpendicular to the run, including blade rotation.
    pub fn footprint(self) -> Vec2 {
        let (sin, cos) = self.yaw_radians().abs().sin_cos();
        Vec2::new(
            self.width_m * cos + self.depth_m * sin,
            self.depth_m * cos + self.width_m * sin,
        )
    }

    pub(super) fn validate(self, s: &GuardSection) -> Result<(), String> {
        let compatible = match self.profile {
            BalusterProfile::Square | BalusterProfile::Round => {
                s.infill == Infill::Pickets && self.width_m == self.depth_m
            }
            BalusterProfile::Blade { yaw_radians } => {
                s.infill == Infill::Slats
                    && yaw_radians.abs() <= 0.53
                    && self.depth_m <= self.width_m
            }
        };
        let depth = self.footprint().y;
        if compatible
            && (0.011..=0.061).contains(&self.width_m)
            && (0.007..=0.055).contains(&self.depth_m)
            && (0.018..=0.037).contains(&self.shoe_depth_m)
            && (0.020..=s.post_width * 0.92).contains(&self.shoe_width_m)
            && depth <= self.shoe_width_m - 0.002
            && depth <= s.handrail_width * 0.80
            && self
                .pair_gap_m
                .is_none_or(|g| (0.01..s.infill_gap).contains(&g))
        {
            Ok(())
        } else {
            Err("invalid baluster stock or rail fit".into())
        }
    }
}

pub(super) struct Run {
    blank: Geometry,
    surface: Surface,
    width: f32,
    post: f32,
    gap: f32,
    pair_gap: Option<f32>,
    cuts: TimberCuts,
}

impl Run {
    pub(super) fn new(
        a: &mut Assembly,
        s: &GuardSection,
        stock: Balusters,
        run: &GuardRun,
    ) -> Self {
        let span = run.end - run.start;
        let length = span.xz().length();
        let axis = span.with_y(0.) / length;
        let slope = span.y / length;
        let scale = 1_f32.hypot(slope);
        let shoe = run.stair_rise + s.bottom_gap;
        let width = stock.footprint().x;
        let post = if s.round_posts {
            s.post_width
        } else {
            s.post_width * (axis.x.abs() + axis.z.abs())
        };
        if length - post >= width + 0.008 {
            member(
                a,
                s.frame,
                run.start + Vec3::Y * shoe,
                run.end + Vec3::Y * shoe,
                stock.shoe_width_m,
                stock.shoe_depth_m,
                false,
            );
        }
        // Seat the cuts inside both rails. A round handrail uses its actual
        // radius. Even at 80% of that radius across the bar, a 0.40 R cut lies
        // inside the inscribed circle of the twelve-sided cap.
        let cap_inset = if s.round_handrail {
            s.handrail_width * 0.20
        } else {
            s.handrail_depth * 0.5 - 0.002
        };
        let top = run.height - scale * cap_inset;
        let bottom = shoe + scale * (stock.shoe_depth_m * 0.5 - 0.002);
        let mut blank = Geometry::default();
        let yaw = (-axis.z).atan2(axis.x) + stock.yaw_radians();
        let rotation = Quat::from_rotation_y(yaw);
        if stock.profile == BalusterProfile::Round {
            let radius = stock.width_m * 0.5;
            blank.lathe(
                &[(radius, bottom), (radius, top)],
                8,
                Transform::from_rotation(rotation),
            );
        } else {
            blank.cuboid_faces(
                Vec3::new(stock.width_m, top - bottom, stock.depth_m),
                0.,
                Transform::from_xyz(0., (bottom + top) * 0.5, 0.).with_rotation(rotation),
                |n| n.y == 0.,
            );
        }
        // Only the exposed sides need triangles. Shearing the ends preserves
        // vertical side normals. Keep the grain vertical in metric space too.
        for (p, uv) in blank.positions.iter_mut().zip(&mut blank.uvs) {
            p[1] += slope * axis.dot(Vec3::from_array(*p));
            uv[1] = -p[1];
        }
        let key = u64::from(run.start.x.to_bits()) << 32 | u64::from(run.start.z.to_bits());
        Self {
            blank,
            surface: s.panel,
            width,
            post,
            gap: s.infill_gap,
            pair_gap: stock.pair_gap_m,
            cuts: TimberCuts::new(
                s.seed,
                key ^ u64::from(run.end.x.to_bits()).rotate_left(19)
                    ^ u64::from(run.end.z.to_bits()).rotate_left(47),
            ),
        }
    }

    pub(super) fn bay(&mut self, a: &mut Assembly, start: Vec3, end: Vec3) {
        let span = end - start;
        let length = span.xz().length();
        let clear = length - self.post;
        if clear < self.width + 0.008 {
            return;
        }
        let step = span / length;
        // Equal outer openings, including the ones next to the posts. Switch
        // to singles if no count of pairs can satisfy both gap limits.
        let fit = |group: f32| {
            let wanted = ((clear - self.gap) / (group + self.gap)).ceil();
            let capacity = ((clear - 0.004) / (group + 0.004)).floor();
            let count = wanted.min(capacity).max(1.);
            let space = (clear - count * group) / (count + 1.);
            (group, count as usize, space)
        };
        let (group, count, gap) = self
            .pair_gap
            .map(|inner| fit(self.width * 2. + inner))
            .filter(|(_, _, space)| (0.008..=self.gap).contains(space))
            .unwrap_or_else(|| fit(self.width));
        let mesh = a.part(self.surface, "other_structure");
        let first = (self.post + self.width) * 0.5 + gap;
        for i in 0..count {
            let origin = start + step * (first + i as f32 * (group + gap));
            mesh.append_translated(&self.blank, origin, self.cuts.origin());
            if group > self.width {
                mesh.append_translated(
                    &self.blank,
                    origin + step * (group - self.width),
                    self.cuts.origin(),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests;
