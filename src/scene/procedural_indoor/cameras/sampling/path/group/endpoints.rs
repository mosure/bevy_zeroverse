//! Prequalify both ends using one calibration. Endpoint checks prune pairs,
//! never replace the swept and synchronized checks on the complete track.
use super::*;

const EYES: usize = 512;
const STATIONS: usize = 28;

#[derive(Clone, Copy)]
pub(super) struct Station {
    pub eye: Vec3,
    pub aim: Vec3,
}

impl Search<'_> {
    pub(super) fn sample_eyes(&self, rng: &mut ChaCha8Rng) -> Vec<Vec3> {
        let mut eyes = Vec::with_capacity(EYES);
        for _ in 0..POINTS {
            let p = self.uniform_point(rng);
            let (low, high) = self.height_range(p);
            if high <= low {
                continue;
            }
            // In a furnished room two views can often share a surface
            // just above a partition, even when the eye-level rays fail.
            let y = if rng.random_bool(0.33) {
                rng.random_range(low.max(high - 0.15)..=high)
            } else {
                rng.random_range(low..=high)
            };
            let eye = Vec3::new(p.x, y, p.y);
            if self.coverage.clearance.point_clear(self.room, eye) {
                eyes.push(eye);
                if eyes.len() == EYES {
                    break;
                }
            }
        }
        eyes
    }
}

impl Search<'_> {
    // Sample a shell just outside the required reference baseline. Use
    // vertical separation as well as lateral separation when the aisle
    // cannot accommodate a wide horizontal arc.
    fn nearby(
        &self,
        origin: Vec3,
        policy: &MultiViewSettings,
        rng: &mut ChaCha8Rng,
    ) -> Option<Vec3> {
        let angle = rng.random_range(-std::f32::consts::PI..std::f32::consts::PI);
        let radius =
            policy.min_reference_baseline.max(policy.min_baseline) + rng.random_range(0.03..0.22);
        let (low, high) = self.height_range(origin.xz());
        if low + 0.04 >= high {
            return None;
        }
        let y = rng.random_range(low..high);
        let limit = radius * rng.random_range(0.8..0.99);
        let y = y.clamp(origin.y - limit, origin.y + limit);
        let horizontal = (radius * radius - (origin.y - y).powi(2)).max(0.).sqrt();
        let p = origin.xz() + Vec2::new(angle.cos(), angle.sin()) * horizontal;
        if p.cmplt(self.lo).any() || p.cmpgt(self.lo + self.span).any() {
            return None;
        }
        let (low, high) = self.height_range(p);
        let eye = Vec3::new(p.x, y, p.y);
        ((low..=high).contains(&y) && self.coverage.clearance.point_clear(self.room, eye))
            .then_some(eye)
    }
}

impl Group<'_> {
    fn separated(&self, group: &Prefix, eye: Vec3, end: bool) -> bool {
        let point = |c: &IndoorCamera| if end { c.end } else { c.start };
        let d = eye.distance(point(&group.cameras[0]));
        if d + 1e-5 < self.policy.min_reference_baseline || d > self.policy.max_baseline + 1e-5 {
            return false;
        }
        if group
            .cameras
            .iter()
            .any(|c| eye.distance(point(c)) + 1e-5 < self.policy.min_baseline)
        {
            return false;
        }
        // Adding a later view can restore spread. Only test a complete set.
        self.count < 3
            || group.cameras.len() + 1 != self.count
            || horizontal_spread(group.cameras.iter().map(point).chain(Some(eye))) + 1e-5
                >= self.policy.min_spread
    }

    pub(super) fn stations(
        &mut self,
        search: &Search,
        group: &Prefix,
        camera: &mut IndoorCamera,
        rule: EdgeRule,
        end: bool,
        rng: &mut ChaCha8Rng,
    ) -> Vec<Station> {
        let reference = &group.cameras[0];
        let view = &group.views[if end { group.views.len() - 1 } else { 0 }];
        let origin = view.pose.translation;
        let focus = if end {
            reference
                .motion
                .as_ref()
                .map_or(reference.target, |m| m.target_end)
        } else {
            reference.target
        };
        let surfaces: Vec<_> = view.surfaces().collect();
        let mut stations = Vec::with_capacity(STATIONS);
        let attempts = if self.pass == Pass::MoreEndpoints {
            3 * EYES
        } else {
            EYES
        };
        let follow = self.pass == Pass::Follow;
        for _ in 0..attempts {
            if self.view_tests >= VIEW_TESTS / self.divisor || stations.len() == STATIONS {
                break;
            }
            let eye = if self.pass == Pass::Nearby || (follow && self.mixed.is_some()) {
                let Some(p) = search.nearby(origin, self.policy, rng) else {
                    continue;
                };
                p
            } else {
                self.eyes[rng.random_range(0..self.eyes.len())]
            };
            if !self.separated(group, eye, end) {
                continue;
            }
            self.view_tests += 1;
            let point = if follow && self.mixed.is_some() {
                // Center an angular peer near a point on the reference ray.
                origin
                    + (view.pose.rotation * Vec3::NEG_Z) * rng.random_range(0.6..4.4)
                    + (eye - origin) * rng.random_range(-0.35..0.6)
            } else if follow {
                focus + (eye - origin) * rng.random_range(-0.25..0.65)
            } else {
                match rng.random_range(0..5) {
                    1 => focus + (eye - origin) * rng.random_range(-0.3..0.7),
                    2 => origin + view.pose.rotation * Vec3::NEG_Z * rng.random_range(1.6..5.),
                    3 | 4 if !surfaces.is_empty() => surfaces[rng.random_range(0..surfaces.len())],
                    _ => focus,
                }
            };
            // Only the direction matters for look-at rotations. Keep the
            // focus well beyond the near-field guard for short dolly moves.
            let aim = eye + (point - eye).normalize_or_zero() * 4.8;
            camera.start = eye;
            camera.end = eye;
            camera.target = aim;
            if self.coverage.clearance.view_clear(self.room, eye, aim)
                && self.coverage.suitable(camera, false)
                && rule.accepts(
                    self.coverage,
                    view,
                    &self
                        .coverage
                        .view(camera, self.room.camera_aspect_ratio, 0.),
                )
            {
                stations.push(Station { eye, aim });
            }
        }
        stations
    }
}
