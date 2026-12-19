//! Metric returns and setbacks on the exposed perimeter. The adjoining +Z wall stays whole.
use super::*;
use crate::scene::procedural_indoor::layout::stream;
use crate::scene::procedural_indoor::program::Partition;
use rand::Rng;

/// The executive seating reservation bounds both components of a corner cut.
fn front_corners(limit: f32, r: &mut impl Rng) -> [Vec2; 2] {
    let square = Vec2::splat(limit);
    if limit == 0. || r.random_bool(0.33) {
        return [square; 2];
    }
    let mut cut = || {
        let v = square * Vec2::new(r.random_range(0.40..=1.0), r.random_range(0.40..=1.0));
        if v.length() > polygon::MIN_WALL_EDGE_M + 1e-5 {
            v
        } else {
            Vec2::ZERO
        }
    };
    let mut corners = [cut(), cut()];
    if r.random_bool(0.50) {
        corners[r.random_range(0..2)] = Vec2::ZERO;
    }
    corners
}

struct Recess {
    width_fraction: f32,
    central_offset: f32,
    depth: f32,
}

pub(super) struct Front {
    left: f32,
    right: f32,
    chamfer: f32,
    recess: Option<Recess>,
}

impl Front {
    /// Draw the bulk dimensions separately so specialized plans can keep their
    /// roof and partition streams without constructing a disposable polygon.
    pub(super) fn sample(size: Vec3, facade_allowance: Option<Vec2>, r: &mut impl Rng) -> Self {
        let taper = if r.random_bool(0.68) {
            r.random_range(0.02..0.18) * facade_allowance.map_or(size.x, |a| size.x.min(a.x / 0.18))
        } else {
            0.
        };
        let left = taper * r.random_range(0.1..0.9);
        let right = taper - left;
        let chamfer = if r.random_bool(0.62) {
            let limit = 1.25_f32.min(size.x.min(size.z) * 0.16);
            let cut = r.random_range(0.25..limit)
                * facade_allowance.map_or(1., |a| (a.y / limit).min(1.));
            if cut * std::f32::consts::SQRT_2 > polygon::MIN_WALL_EDGE_M + 1e-5 {
                cut
            } else {
                0.
            }
        } else {
            0.
        };
        let recess = if size.x - taper - 2. * chamfer > 3.0 && r.random_bool(0.42) {
            let width_fraction = r.random_range(0.13..0.30);
            let central_offset = r.random_range(-0.10..0.10);
            let limit = (size.z * 0.15).min(2.2);
            let depth = r.random_range(0.45..limit)
                * facade_allowance.map_or(1., |a| (a.y / limit).min(1.));
            (depth > polygon::MIN_WALL_EDGE_M + 1e-5).then_some(Recess {
                width_fraction,
                central_offset,
                depth,
            })
        } else {
            None
        };
        Self {
            left,
            right,
            chamfer,
            recess,
        }
    }

    pub(super) fn footprint(&self, seed: u64, size: Vec3) -> Vec<Vec2> {
        let half = size.xz() * 0.5;
        let (left, right) = (self.left, self.right);
        let mut detail = stream(seed, u64::from_le_bytes(*b"frontbay"));
        let [left_cut, right_cut] = front_corners(self.chamfer, &mut detail);
        let a = Vec2::new(-half.x + left + left_cut.x, -half.y);
        let b = Vec2::new(half.x - right - right_cut.x, -half.y);
        let mut footprint = vec![a];
        if let Some(recess) = &self.recess {
            let span = b.x - a.x;
            let width = span * recess.width_fraction;
            let central = span * recess.central_offset;
            let end_pier = (0.10 * span).clamp(0.45, 1.10);
            let travel = ((span - width) * 0.5 - end_pier).max(0.);
            let offset = if detail.random_bool(0.50) {
                central.clamp(-travel, travel)
            } else {
                travel * detail.random_range(-1.0..1.0)
            };
            let center = (a.x + b.x) * 0.5 + offset;
            let depth = recess.depth;
            footprint.extend([
                Vec2::new(center - width * 0.5, -half.y),
                Vec2::new(center - width * 0.5, -half.y + depth),
                Vec2::new(center + width * 0.5, -half.y + depth),
                Vec2::new(center + width * 0.5, -half.y),
            ]);
        }
        footprint.push(b);
        if right_cut != Vec2::ZERO {
            footprint.push(Vec2::new(half.x - right, -half.y + right_cut.y));
        }
        footprint.extend([Vec2::new(half.x, half.y), Vec2::new(-half.x, half.y)]);
        if left_cut != Vec2::ZERO {
            footprint.push(Vec2::new(-half.x + left, -half.y + left_cut.y));
        }
        footprint
    }
}

/// Add connected, offset returns on multiple eligible exterior edges. Accepted
/// outlines retain the complete shared +Z wall and at least 78% of their area.
pub(super) fn articulate(
    seed: u64,
    original: Vec<Vec2>,
    size: Vec3,
    boardroom: Option<super::super::program::boardroom::BoardroomPlan>,
    partitions: &[Partition],
) -> Vec<Vec2> {
    let mut r = stream(seed, 4116);
    let mut result = original.clone();
    let mut accepted = 0;
    for (a, b) in polygon::edges(&original) {
        let d = b - a;
        if accepted >= 2
            || d.length() < 4.5
            || (a.y - b.y).abs() < 0.01
            || a.y.min(b.y) > size.z * 0.5 - 0.1
            || !r.random_bool(0.42)
        {
            continue;
        }
        let Some(index) = result.iter().position(|p| *p == a) else {
            continue;
        };
        let normal = Vec2::new(-d.y, d.x).normalize();
        let start = r.random_range(0.15..0.30);
        let end = r.random_range(0.55..0.79);
        let depth = r.random_range(0.3..(size.x.min(size.z) * 0.12).min(1.6));
        let bevel = r.random_range(0.03..0.10);
        let mut proposal = result.clone();
        proposal.splice(
            index + 1..index + 1,
            [
                a + d * start,
                a + d * (start + bevel),
                a + d * (end - bevel),
                a + d * end,
            ],
        );
        // A deep exterior return can pinch an interior connection down
        // to a slit. Keep the bevel and shorten just this return before
        // fitting portals, selecting room finishes or placing any props.
        for scale in [1., 0.67, 0.4] {
            proposal[index + 2] = a + d * (start + bevel) + normal * (depth * scale);
            proposal[index + 3] = a + d * (end - bevel) + normal * (depth * scale);
            if polygon::validate(&proposal).is_err()
                || polygon::area(&proposal) <= polygon::area(&original) * 0.78
                || boardroom.is_some_and(|p| {
                    !polygon::box_inside(
                        &proposal,
                        p.center() - p.reserved_half(),
                        p.center() + p.reserved_half(),
                        0.,
                    )
                })
            {
                break;
            }
            let cut = &proposal[index + 1..=index + 4];
            if partitions
                .iter()
                .any(|wall| pinched(wall, cut, &result, &proposal))
            {
                continue;
            }
            result = proposal;
            accepted += 1;
            break;
        }
    }
    result
}

fn pinched(wall: &Partition, cut: &[Vec2], before: &[Vec2], after: &[Vec2]) -> bool {
    let axis = wall.axis;
    let along = 1 - axis;
    if !wall.has_portal()
        || cut.iter().all(|p| p[axis] < wall.coordinate)
        || cut.iter().all(|p| p[axis] > wall.coordinate)
        || cut.iter().all(|p| p[along] < wall.start)
        || cut.iter().all(|p| p[along] > wall.end)
    {
        return false;
    }
    // Below the minimum partition span the divider is omitted, but the
    // open floor must still connect the zones. Allow for both wall ends.
    let width = |outline| {
        polygon::line_intervals(outline, wall.axis, wall.coordinate)
            .into_iter()
            .map(|(lo, hi)| hi.min(wall.end) - lo.max(wall.start))
            .fold(0.0_f32, f32::max)
    };
    let span = width(after);
    span < 1.25 && span < width(before)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposed_corners_and_recesses_vary_on_either_side_with_buildable_returns() {
        let size = Vec3::new(14., 4., 9.);
        let mut corner_kinds = [0; 4];
        let mut distant_recesses = [0; 2];
        for seed in 0..512 {
            let sample =
                || Front::sample(size, None, &mut stream(seed, 4101)).footprint(seed, size);
            let p = sample();
            assert_eq!(p, sample());
            polygon::validate(&p).unwrap();
            assert!(polygon::edges(&p)
                .any(|(a, b)| a == size.xz() * 0.5 && b == Vec2::new(-size.x, size.z) * 0.5));
            let front: Vec<_> = p
                .iter()
                .enumerate()
                .filter(|(_, v)| v.y == -size.z * 0.5)
                .collect();
            let &(last, b) = front.last().unwrap();
            let a = p[0];
            let left = p.last().unwrap().y < 0.;
            let right = p[last + 1].y < 0.;
            corner_kinds[usize::from(left) + 2 * usize::from(right)] += 1;
            if front.len() == 4 {
                let min = front[1].1.x;
                let max = front[2].1.x;
                assert!(min - a.x >= 0.45 - 1e-5 && b.x - max >= 0.45 - 1e-5);
                let offset = ((min + max) - (a.x + b.x)) * 0.5 / (b.x - a.x);
                if offset.abs() > 0.13 {
                    distant_recesses[usize::from(offset > 0.)] += 1;
                }
            }
        }
        assert!(
            corner_kinds.into_iter().all(|n| n >= 20),
            "{corner_kinds:?}"
        );
        assert!(
            distant_recesses.into_iter().all(|n| n >= 8),
            "{distant_recesses:?}"
        );
    }
}
