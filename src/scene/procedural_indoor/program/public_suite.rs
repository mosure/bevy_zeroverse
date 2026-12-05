//! Plan paired public uses before the envelope, portal clearance and furnishing passes.
use super::{stream, IndoorLayout, IndoorProgram, Partition};
use bevy::prelude::Vec2;
use rand::Rng;
use rand_chacha::ChaCha8Rng;

pub(super) struct PublicSuite {
    pub activities: [IndoorLayout; 2],
    pub axis: usize,
    pub division: f32,
    pub partition: Option<Partition>,
}

impl PublicSuite {
    pub fn sample(seed: u64, size: Vec2) -> Self {
        let mut pair = stream(seed, 8221);
        let axis = pair.random_range(0..2);
        let fraction: f32 = pair.random();
        let (a, b) = suite_activities(&mut pair);
        let span = size[axis];
        let (min_a, weight_a) = floor_allocation(a);
        let (min_b, weight_b) = floor_allocation(b);
        // Give both uses their working width first. The remaining frontage can
        // favour either one, with more space typically going to the larger use.
        let spare = (span - min_a - min_b).max(0.);
        let working_width = min_a.min(span * min_a / (min_a + min_b));
        let typical_extra = (span * weight_a / (weight_a + weight_b) - working_width)
            .clamp(0.15 * spare, 0.85 * spare);
        let width = working_width
            + if fraction < 0.5 {
                2. * fraction * typical_extra
            } else {
                typical_extra + (2. * fraction - 1.) * (spare - typical_extra)
            };
        let division = width - span * 0.5;
        let mut wall = stream(seed, u64::from_le_bytes(*b"SuiteSep"));
        let teaching = [a, b].contains(&IndoorLayout::Classroom);
        let dining = [a, b].contains(&IndoorLayout::Cafeteria);
        let enclosed = if teaching {
            0.78
        } else if dining {
            0.36
        } else {
            0.14
        };
        let along = size[1 - axis] * 0.5;
        let partition = (along >= 2. && wall.random_bool(enclosed)).then(|| {
            let thickness = wall.random_range(0.105..0.19);
            let sill = wall.random_range(0.54..1.35);
            let glazing = if wall.random_bool(if teaching { 0.36 } else { 0.72 }) {
                wall.random_range(0.32..0.86)
            } else {
                0.
            };
            Partition::sample_frontage(
                &mut wall,
                axis,
                division,
                (-along, along),
                thickness,
                sill,
                glazing,
            )
        });
        Self {
            activities: [a, b],
            axis,
            division,
            partition,
        }
    }
}

impl IndoorProgram {
    /// A teaching suite can be open plan. If it has a divider, its classroom
    /// must be able to close the passage to the adjoining public space.
    pub(crate) fn has_teaching_suite_divider(&self, layout: IndoorLayout) -> bool {
        layout == IndoorLayout::PublicSuite
            && !self.partitions.is_empty()
            && self
                .zones
                .iter()
                .any(|zone| zone.activity == IndoorLayout::Classroom)
    }
}

fn floor_allocation(activity: IndoorLayout) -> (f32, f32) {
    use IndoorLayout::*;
    match activity {
        ElevatorLanding => (6.25, 1.0),
        Cafe => (6.4, 1.24),
        Classroom | Cafeteria => (7.25, 1.72),
        Gallery | Showroom => (6.75, 1.46),
        _ => unreachable!("public suite activities"),
    }
}

// Lecture halls keep their own undivided tier and stair domain.
fn suite_activities(rng: &mut ChaCha8Rng) -> (IndoorLayout, IndoorLayout) {
    use IndoorLayout::*;
    let public = [
        ElevatorLanding,
        Cafe,
        Cafeteria,
        Classroom,
        Showroom,
        Gallery,
    ];
    let a = public[rng.random_range(0..public.len())];
    let peers: &[IndoorLayout] = match a {
        ElevatorLanding => &[Cafe, Cafeteria, Classroom, Showroom, Gallery],
        Cafe => &[ElevatorLanding, Classroom, Showroom, Gallery],
        Cafeteria => &[ElevatorLanding, Classroom, Gallery],
        Classroom => &[ElevatorLanding, Cafe, Cafeteria, Showroom, Gallery],
        Showroom => &[ElevatorLanding, Cafe, Classroom, Gallery],
        Gallery => &[ElevatorLanding, Cafe, Cafeteria, Classroom, Showroom],
        _ => unreachable!("suite anchor catalog"),
    };
    (a, peers[rng.random_range(0..peers.len())])
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::prelude::*;
    #[test]
    fn working_widths_follow_use_with_variation_on_either_axis_and_side() {
        let mut landings = [0.; 2];
        let mut axes = [0; 2];
        let mut range = [1_f32, 0.];
        let mut open_teaching = 0;
        let mut enclosed_teaching = 0;
        for seed in 0..1024 {
            let mut size = Vec3::ONE;
            super::super::super::layout::functional::size_room(
                seed,
                IndoorLayout::PublicSuite,
                &mut size,
            );
            let s = PublicSuite::sample(seed, size.xz());
            axes[s.axis] += 1;
            let span = size.xz()[s.axis];
            let left = span * 0.5 + s.division;
            for (i, width) in [left, span - left].into_iter().enumerate() {
                assert!(width + 1e-5 >= floor_allocation(s.activities[i]).0);
                let share = width / span;
                range[0] = range[0].min(share);
                range[1] = range[1].max(share);
                if s.activities[i] == IndoorLayout::ElevatorLanding {
                    landings[0] += share;
                    landings[1] += 1.;
                }
            }
            if s.activities.contains(&IndoorLayout::Classroom) {
                if s.partition.is_some() {
                    enclosed_teaching += 1
                } else {
                    open_teaching += 1
                }
            }
        }
        assert!(axes.into_iter().all(|n| n > 400));
        assert!(range[0] < 0.33 && range[1] > 0.67, "{range:?}");
        assert!(
            landings[1] > 200. && landings[0] / landings[1] < 0.48,
            "{landings:?}"
        );
        assert!(open_teaching > 25 && enclosed_teaching > 2 * open_teaching);
    }
}
