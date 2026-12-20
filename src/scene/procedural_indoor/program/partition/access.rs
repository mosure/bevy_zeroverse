use super::super::{
    default_mullion_pitch, stream, IndoorLayout, IndoorManifest, IndoorProgram, Partition,
    PartitionAccess, Zone,
};
use crate::scene::procedural_indoor::envelope::polygon;
use bevy::prelude::{Vec2, Vec3Swizzles};
use rand::Rng;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod optical;

impl Partition {
    pub fn has_portal(&self) -> bool {
        self.access != PartitionAccess::Solid
    }

    pub(in super::super) fn portal_probe_offset(&self) -> Vec2 {
        let normal = if self.axis == 0 { Vec2::X } else { Vec2::Y };
        normal * (self.thickness * 0.5 + 0.12)
    }

    /// Clipping just the partition centreline misses an exterior recess
    /// that runs beside the wall. Move a pinched interior opening within
    /// the original pair of bays, before its arch, hardware or glass exist.
    pub(in crate::scene::procedural_indoor) fn fit_to_outline(
        &mut self,
        outline: &[Vec2],
        zones: &[Zone],
    ) {
        let offset = self.portal_probe_offset();
        let center = self.position(self.door_center, 0.).xz();
        let fits = |p: Vec2, width| {
            let half = self.size(width, 0., 0.).xz() * 0.5 + offset;
            polygon::box_inside(outline, p - half, p + half, 0.)
        };
        if fits(center, self.door_width) {
            return;
        }
        let bay = |p: Vec2| {
            zones
                .iter()
                .find(|z| p.cmpge(z.min).all() && p.cmple(z.max).all())
        };
        let (Some(a), Some(b)) = (bay(center - offset), bay(center + offset)) else {
            return; // A frontage with only one interior side.
        };
        let axis = self.axis;
        if a.max[axis] != self.coordinate || b.min[axis] != self.coordinate {
            return;
        }
        let along = 1 - axis;
        let min_width = if self.access == PartitionAccess::OpenPassage {
            1.8
        } else {
            0.9
        };
        // Start with the recursive split's T-junction setbacks. If a recess
        // leaves one side outside the building, a conventional door can
        // still fit between the recess and the return wall. Fit its full
        // width and both landings before any hardware or glazing is sampled.
        let disconnected = || {
            !polygon::contains(outline, center - offset, 0.)
                || !polygon::contains(outline, center + offset, 0.)
        };
        for (width, setback) in [(self.door_width, 0.65), (min_width, 0.65), (0.9, 0.35)] {
            if setback < 0.65 && !disconnected() {
                break;
            }
            let lo = (self.start + 0.26).max(a.min[along].max(b.min[along]) + setback);
            let hi = (self.end - 0.26).min(a.max[along].min(b.max[along]) - setback);
            if hi - lo < width {
                continue;
            }
            let candidates =
                (0..=20).map(|i| lo + width * 0.5 + (hi - lo - width) * i as f32 / 20.);
            let delta = |x: f32| (x - self.door_center).abs();
            if let Some(at) = candidates
                .filter(|&x| fits(self.position(x, 0.).xz(), width))
                .min_by(|&x, &y| delta(x).total_cmp(&delta(y)))
            {
                self.door_center = at;
                self.door_width = width;
                if width < 1.8 {
                    self.access = PartitionAccess::Doorway;
                }
                return;
            }
        }
    }

    /// Fit a shared opening between the finished wall ends before choosing any leaf.
    pub(in super::super) fn fit_shared_opening(&mut self, height: f32, rng: &mut impl Rng) {
        let length = self.end - self.start;
        let max_width = (length - 1.1).min(0.70 * length).min(3.6);
        if max_width <= 1.8 || height < 2.45 {
            return;
        }
        self.access = PartitionAccess::OpenPassage;
        self.door_width = rng.random_range(1.8..max_width);
        let margin = self.door_width * 0.5 + 0.52;
        self.door_center = self
            .door_center
            .clamp(self.start + margin, self.end - margin);
        self.door_height = rng.random_range(2.16..2.76_f32.min(height - 0.19));
    }

    pub(in super::super) fn solid(
        axis: usize,
        coordinate: f32,
        (start, end): (f32, f32),
        thickness: f32,
    ) -> Self {
        Self {
            access: PartitionAccess::Solid,
            axis,
            coordinate,
            start,
            end,
            thickness,
            door_center: (start + end) * 0.5,
            door_width: 0.,
            door_height: 0.,
            arch_rise: 0.,
            door: None,
            sill: 0.,
            glazing_fraction: 0.,
            mullion_pitch: default_mullion_pitch(),
            transom_fraction: None,
            door_overlight: None,
        }
    }

    pub(in super::super) fn valid_access(&self, scene: &IndoorManifest) -> bool {
        let width_ok = match self.access {
            PartitionAccess::Solid => {
                return self.door_width == 0.
                    && self.door_height == 0.
                    && self.arch_rise == 0.
                    && self.sill == 0.
                    && self.glazing_fraction == 0.
                    && self.door.is_none()
                    && self.door_overlight.is_none()
                    && self.transom_fraction.is_none()
                    && (self.start..=self.end).contains(&self.door_center)
            }
            PartitionAccess::Doorway => (0.9..=1.7).contains(&self.door_width),
            PartitionAccess::OpenPassage => {
                (1.8..=3.6).contains(&self.door_width)
                    && self.door.is_none()
                    && self.door_overlight.is_none()
            }
        };
        width_ok
            && self.door_center - self.door_width * 0.5 >= self.start + 0.25
            && self.door_center + self.door_width * 0.5 <= self.end - 0.25
            && self.door_height <= scene.room_size.y - 0.1
            && (0.0..=0.8).contains(&self.arch_rise)
            && self.door_height - self.arch_rise >= 2.
            && self
                .door
                .as_ref()
                .is_none_or(|d| d.validate() && self.arch_rise == 0.)
            && self.door_overlight.is_none_or(|l| l.valid_in(scene, self))
    }
}

pub(in super::super) fn passage_preference(activity: IndoorLayout) -> Option<f64> {
    match activity {
        IndoorLayout::Coworking => Some(0.76),
        IndoorLayout::OpenOffice => Some(0.66),
        IndoorLayout::Studio => Some(0.54),
        IndoorLayout::Lounge => Some(0.48),
        IndoorLayout::Reception => Some(0.39),
        _ => None,
    }
}

impl IndoorProgram {
    pub(in super::super) fn sample_shared_passages(&mut self, seed: u64, height: f32) {
        for (i, wall) in self.partitions.iter_mut().enumerate() {
            let a = wall.axis;
            let along = 1 - a;
            // Require one shared-use room on each side over the full span. A branch
            // of a T junction can terminate on this wall between two different uses.
            let mut neighbors = [None; 2];
            for zone in &self.zones {
                if zone.min[along] <= wall.start + 0.001 && zone.max[along] >= wall.end - 0.001 {
                    if (zone.max[a] - wall.coordinate).abs() < 0.001 {
                        neighbors[0] = passage_preference(zone.activity);
                    } else if (zone.min[a] - wall.coordinate).abs() < 0.001 {
                        neighbors[1] = passage_preference(zone.activity);
                    }
                }
            }
            let [Some(left), Some(right)] = neighbors else {
                continue;
            };
            let mut rng = stream(seed, u64::from_le_bytes(*b"OpenBays") ^ i as u64);
            if rng.random_bool((left + right) * 0.5) {
                wall.fit_shared_opening(height, &mut rng);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::prelude::{Vec2, Vec3, Vec3Swizzles};

    #[test]
    fn wider_openings_require_shared_use_on_both_sides_of_the_whole_span() {
        let mut plan =
            IndoorProgram::sample(71, Vec3::new(10., 3.4, 8.), IndoorLayout::Classroom, 0.6);
        let mut left = plan.zones[0].clone();
        left.max.x = 0.;
        left.activity = IndoorLayout::Coworking;
        let mut right = left.clone();
        right.min.x = 0.;
        right.max.x = 5.;
        right.activity = IndoorLayout::Lounge;
        let mut private = right.clone();
        private.activity = IndoorLayout::Conference;
        let mut upper = right.clone();
        upper.min.y = 1.;
        let mut lower = right.clone();
        lower.max.y = 1.;

        let wall =
            Partition::sample_frontage(&mut stream(49, 37), 0, 0., (-4., 4.), 0.14, 0.84, 0.);
        let old = serde_json::to_value(&wall).unwrap();
        assert!(old.get("access").is_none());
        assert_eq!(
            serde_json::from_value::<Partition>(old).unwrap().access,
            PartitionAccess::Doorway
        );
        for (neighbors, eligible) in [
            (vec![right], true),
            (vec![private], false),
            (vec![upper, lower], false),
        ] {
            plan.zones = vec![left.clone()];
            plan.zones.extend(neighbors);
            let mut widened = 0;
            for seed in 0..32 {
                plan.partitions = vec![wall.clone()];
                plan.sample_shared_passages(seed, 3.4);
                let w = &plan.partitions[0];
                if w.access == PartitionAccess::OpenPassage {
                    assert!(eligible && (1.8..=3.6).contains(&w.door_width));
                    let (lo, hi) = w.approach();
                    assert!(
                        lo.xz().cmplt(Vec2::new(w.coordinate, w.door_center)).all()
                            && hi.xz().cmpgt(Vec2::new(w.coordinate, w.door_center)).all()
                    );
                    widened += 1;
                }
            }
            assert_eq!(widened > 0, eligible);
            assert!(widened < 32);
        }
    }
}
