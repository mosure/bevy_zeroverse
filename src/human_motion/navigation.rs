//! Continuous travel programs and checked corner fillets on the placed scene.
//! Every returned segment is tested; a rejected fillet retains its original corner.
use super::planning::segment_clear;
use bevy::prelude::*;
use burn_human_motion::Waypoint;
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NavigationRecipe {
    pub kind: String,
    pub lateral_fraction: f32,
    pub return_fraction: f32,
    pub corner_radius_m: f32,
    pub path_length_m: f32,
}

pub(super) fn sample(
    a: Vec3,
    b: Vec3,
    height: f32,
    radius: f32,
    boxes: &[(Vec3, Vec3)],
    rng: &mut impl Rng,
) -> Option<(Vec<Vec3>, NavigationRecipe)> {
    let delta = b - a;
    let lateral = Vec3::new(-delta.z, 0.0, delta.x);
    let bend = rng.random_range(-0.38..0.38);
    let corner_radius_m = rng.random_range(0.18..0.55);
    let return_fraction = if rng.random_bool(0.22) {
        rng.random_range(0.0..0.35)
    } else {
        1.0
    };
    let mut anchors = vec![a];
    let kind = if return_fraction < 1.0 {
        anchors = turnaround(a, b, return_fraction, bend, corner_radius_m);
        "return"
    } else if bend.abs() > 0.08 {
        anchors.extend([a.lerp(b, rng.random_range(0.35..0.65)) + lateral * bend, b]);
        "bend"
    } else {
        anchors.push(b);
        "direct"
    };
    if anchors
        .windows(2)
        .any(|p| !segment_clear(p[0], p[1], height, radius, boxes))
    {
        return None;
    }
    let path = fillet(&anchors, corner_radius_m, height, radius, boxes);
    let length = path.windows(2).map(|p| p[0].distance(p[1])).sum();
    Some((
        path,
        NavigationRecipe {
            kind: kind.into(),
            lateral_fraction: bend,
            return_fraction,
            corner_radius_m,
            path_length_m: length,
        },
    ))
}

/// Horizontal section of the room's swept obstacles for a standing walker.
/// Prepared once per actor. A short free leg can become a turn into an aisle.
pub(super) struct WalkingSpace {
    obstacles: Vec<(Vec2, Vec2)>,
}
impl WalkingSpace {
    pub fn new(boxes: &[(Vec3, Vec3)], height: f32, radius: f32) -> Self {
        let pad = Vec2::splat(radius);
        Self {
            obstacles: boxes
                .iter()
                .filter(|(lo, hi)| hi.y > 0.04 && lo.y < height)
                .map(|(lo, hi)| (lo.xz() - pad, hi.xz() + pad))
                .collect(),
        }
    }

    fn clearance(&self, start: Vec2, direction: Vec2, limit: f32) -> f32 {
        let mut distance = limit;
        let end = start + direction * limit;
        let (lo, hi) = (start.min(end), start.max(end));
        for &(near, far) in &self.obstacles {
            if hi.cmplt(near).any() || lo.cmpgt(far).any() {
                continue;
            }
            let mut entry = 0.0_f32;
            let mut exit = distance;
            for axis in 0..2 {
                if direction[axis].abs() < 1e-7 {
                    if start[axis] < near[axis] || start[axis] > far[axis] {
                        exit = -1.;
                        break;
                    }
                } else {
                    let a = (near[axis] - start[axis]) / direction[axis];
                    let b = (far[axis] - start[axis]) / direction[axis];
                    entry = entry.max(a.min(b));
                    exit = exit.min(a.max(b));
                }
            }
            if entry <= exit {
                distance = (entry - 0.08).max(0.);
            }
        }
        distance
    }

    /// Probe standing locations before placing the actor and resampling cameras.
    /// Stop as soon as a useful open aisle is found.
    pub fn staging_reach(&self, point: Vec3, limit: f32) -> f32 {
        let mut longest = 0.0_f32;
        for i in 0..16 {
            let (z, x) = (i as f32 * std::f32::consts::TAU / 16.).sin_cos();
            longest = longest.max(self.clearance(point.xz(), Vec2::new(x, z), limit));
            if longest >= limit {
                break;
            }
        }
        longest
    }

    pub fn travel(
        &self,
        start: Vec3,
        target: f32,
        height: f32,
        radius: f32,
        boxes: &[(Vec3, Vec3)],
        rng: &mut impl Rng,
    ) -> Option<(Vec<Vec3>, NavigationRecipe)> {
        let mut path = vec![start];
        let mut heading = rng.random_range(-std::f32::consts::PI..std::f32::consts::PI);
        let mut walked = 0.;
        let corner = rng.random_range(0.32..0.75);
        // Cover the small distance removed by corner rounding, then finish at
        // the requested arc length. The cap also bounds work in cramped rooms.
        for _ in 0..32 {
            let from = *path.last()?;
            let remaining = target * 1.10 - walked;
            if remaining < 0.08 {
                break;
            }
            let leg = rng.random_range(2.0_f32..5.8).min(remaining);
            let steer = heading + rng.random_range(-0.65..0.65);
            let mut best = None;
            for i in 0..13 {
                let angle = steer + (i as f32 - 6.) * 0.40 + rng.random_range(-0.14..0.14);
                // A near-reversal fitted as one corner makes a hairpin with an
                // almost zero turning radius. Turn over several legs instead.
                if path.len() > 1 && (angle - heading).cos() < -0.5 {
                    continue;
                }
                let (s, c) = angle.sin_cos();
                let direction = Vec2::new(s, c);
                let length = self.clearance(from.xz(), direction, leg);
                if length < leg.min(0.70) {
                    continue;
                }
                let end = from + Vec3::new(s, 0., c) * length;
                // Prefer visible destinations and a continuous heading; avoid
                // bouncing between the same two places when an aisle branches.
                let separation = path
                    .iter()
                    .rev()
                    .skip(1)
                    .take(4)
                    .map(|p| p.distance(end))
                    .fold(leg, f32::min);
                let score = length
                    + 0.45 * separation
                    + 0.80 * (angle - steer).cos()
                    + rng.random_range(0.0..0.5);
                if best.as_ref().is_none_or(|&(old, _, _, _)| score > old) {
                    best = Some((score, angle, end, length));
                }
            }
            let Some((_, angle, end, length)) = best else {
                break;
            };
            path.push(end);
            walked += length;
            heading = angle;
        }
        if path.len() < 2 {
            return None;
        }
        let mut path = fillet(&path, corner, height, radius, boxes);
        let mut length = 0.;
        for i in 1..path.len() {
            let step = path[i - 1].distance(path[i]);
            if length + step >= target {
                path[i] = path[i - 1].lerp(path[i], (target - length) / step);
                path.truncate(i + 1);
                length = target;
                break;
            }
            length += step;
        }
        let kind = if path.len() == 2 {
            "direct"
        } else {
            "room_walk"
        };
        Some((
            path,
            NavigationRecipe {
                kind: kind.into(),
                lateral_fraction: 0.,
                return_fraction: 1.,
                corner_radius_m: corner,
                path_length_m: length,
            },
        ))
    }
}

// Walking can slow at a corner while keeping the specified route and duration.
// Speeds are per *moving* span. Actions at fixed positions own their timing.
fn minimum_moving_frames(a: &Waypoint, b: &Waypoint) -> usize {
    let distance = a.position.xz().distance(b.position.xz());
    if distance < 0.0001 {
        return 1;
    }
    let yaw = a.heading.zip(b.heading).map_or(0., |(a, b)| {
        let angle = b - a;
        angle.sin().atan2(angle.cos()).abs()
    });
    ((distance / 1.55).max(yaw / 150_f32.to_radians()) * 20.)
        .ceil()
        .max(1.) as usize
}

pub(super) fn walking_timing_fits(path: &[Waypoint]) -> bool {
    path.windows(2)
        .all(|p| p[1].frame - p[0].frame >= minimum_moving_frames(&p[0], &p[1]))
}

pub(super) fn walking_intervals(path: &[Waypoint]) -> usize {
    path.windows(2)
        .map(|p| minimum_moving_frames(&p[0], &p[1]))
        .sum()
}

pub(super) fn pace_turns(path: &mut [Waypoint]) -> bool {
    if walking_timing_fits(path) {
        return true;
    }
    let first = path[0].frame;
    let available = path.last().unwrap().frame - first;
    let minimum = walking_intervals(path);
    if minimum > available {
        return false;
    }
    let total: f32 = path
        .windows(2)
        .map(|p| p[0].position.xz().distance(p[1].position.xz()))
        .sum();
    let mut distance = 0.;
    let mut reserved = 0;
    for i in 1..path.len() {
        reserved += minimum_moving_frames(&path[i - 1], &path[i]);
        distance += path[i - 1].position.xz().distance(path[i].position.xz());
        path[i].frame =
            first + reserved + ((available - minimum) as f32 * (distance / total)).round() as usize;
    }
    true
}

/// A reversal needs physical turning space. A quadratic fillet of an out-and-
/// back line has a zero tangent at its cusp and creates an abrupt 180° heading.
/// An explicit semicircle keeps travel direction finite; routing checks every
/// chord afterward and rejects turns that cannot fit the furnished room.
fn turnaround(a: Vec3, b: Vec3, fraction: f32, bend: f32, radius: f32) -> Vec<Vec3> {
    let forward = (b - a).normalize_or(Vec3::Z);
    let side = Vec3::new(-forward.z, 0., forward.x) * if bend < 0. { -1. } else { 1. };
    let radius = radius.min(a.distance(b) * 0.22);
    let centre = b - forward * radius;
    let mut path = vec![a, a.lerp(b, 0.32) - side * radius];
    for i in 0..=12 {
        let angle = i as f32 * std::f32::consts::PI / 12.;
        path.push(centre - side * (radius * angle.cos()) + forward * (radius * angle.sin()));
    }
    path.push(a.lerp(b, fraction) + side * radius);
    path
}

fn fillet(
    path: &[Vec3],
    corner: f32,
    height: f32,
    radius: f32,
    boxes: &[(Vec3, Vec3)],
) -> Vec<Vec3> {
    let mut rounded = vec![path[0]];
    for points in path.windows(3) {
        let [a, b, c] = [points[0], points[1], points[2]];
        let cut = corner.min(a.distance(b) * 0.35).min(c.distance(b) * 0.35);
        // Already-sampled arcs need one timed key per chord. Adding another
        // five keys to each shallow, centimetre-sized turn slows the gait once
        // keys are quantized to 20 Hz.
        if cut < 0.065 && (b - a).normalize_or_zero().dot((c - b).normalize_or_zero()) > 0.90 {
            rounded.push(b);
            continue;
        }
        let enter = b + (a - b).normalize_or_zero() * cut;
        let leave = b + (c - b).normalize_or_zero() * cut;
        let curve: [Vec3; 5] = std::array::from_fn(|i| {
            let t = i as f32 * 0.25;
            enter.lerp(b, t).lerp(b.lerp(leave, t), t)
        });
        let clear = segment_clear(*rounded.last().unwrap(), enter, height, radius, boxes)
            && curve
                .windows(2)
                .all(|p| segment_clear(p[0], p[1], height, radius, boxes));
        if clear {
            rounded.extend(curve);
        } else {
            rounded.push(b);
        }
    }
    rounded.push(*path.last().unwrap());
    rounded.dedup_by(|a, b| a.distance_squared(*b) < 1e-8);
    rounded
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn return_walks_have_no_cusp_or_instantaneous_heading_reversal() {
        for direction in [-1., 1.] {
            for length in [1.1, 2.0, 4.5] {
                let p = turnaround(Vec3::ZERO, Vec3::Z * length, 0.2, direction, 0.45);
                let p = fillet(&p, 0.3, 1.8, 0.1, &[]);
                let headings: Vec<_> = p.windows(2).map(|p| (p[1] - p[0]).normalize()).collect();
                assert!(headings.iter().all(|h| h.is_finite()));
                assert!(
                    headings.windows(2).all(|h| h[0].dot(h[1]) > 0.8),
                    "abrupt reversal"
                );
                assert!(headings.first().unwrap().z > 0.8 && headings.last().unwrap().z < -0.8);
            }
        }
    }
    #[test]
    fn corners_are_smoothed_only_when_the_swept_curve_is_clear() {
        let path = [Vec3::new(-1.0, 0.0, 0.0), Vec3::ZERO, Vec3::Z];
        let clear = fillet(&path, 0.4, 1.8, 0.1, &[]);
        assert!(clear.len() > 3);
        assert!(clear.iter().all(|p| p.is_finite()));
        let block = [(Vec3::new(-0.5, 0.0, 0.2), Vec3::new(-0.2, 1.0, 0.5))];
        let checked = fillet(&path, 0.4, 1.8, 0.1, &block);
        assert!(checked
            .windows(2)
            .all(|p| segment_clear(p[0], p[1], 1.8, 0.1, &block)));
        assert_eq!(checked.first(), path.first());
        assert_eq!(checked.last(), path.last());
    }
}
