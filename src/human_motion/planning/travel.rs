//! Choose a duration-appropriate trip, preserving hard distance limits across retries.
use super::{route, waypoints, HumanMotionConfig, IndoorHuman, IndoorManifest, Rng, Vec3};
use crate::human_motion::{navigation, ActionPhase, NavigationRecipe};
use burn_human_motion::Waypoint;

pub(super) const WALK_RADIUS: f32 = 0.40;

pub(super) struct Travel {
    space: navigation::WalkingSpace,
    target: f32,
    pace: f32,
    pub(super) minimum: f32,
    pub(super) maximum: f32,
}
impl Travel {
    pub(super) fn new(
        config: &HumanMotionConfig,
        person: &IndoorHuman,
        boxes: &[(Vec3, Vec3)],
        rng: &mut impl Rng,
    ) -> Self {
        let duration = (config.frames - 1) as f32 / crate::human_motion::POSE_HZ;
        let maximum = config.maximum_travel();
        let minimum = config.travel_distance_m[0];
        let pace = rng.random_range(0.65..1.05);
        let target = if duration * pace > maximum {
            // A long recording need not send every walker to the distance cap.
            rng.random_range(minimum.max(maximum * 0.55)..=maximum)
        } else {
            (duration * pace).max(minimum)
        };
        Self {
            space: navigation::WalkingSpace::new(boxes, person.stature + 0.05, WALK_RADIUS),
            target,
            pace,
            minimum,
            maximum,
        }
    }

    pub(super) fn timed_waypoints(
        &self,
        path: &[Vec3],
        distance: f32,
        frames: usize,
        rng: &mut impl Rng,
    ) -> Option<(Vec<Waypoint>, usize)> {
        if path.len() > frames {
            return None;
        }
        let intervals = if distance * 20. < 0.55 * (frames - 1) as f32 {
            // Reserve excess recording time for rest instead of slowing the gait.
            (distance * 20. / self.pace).round() as usize
        } else {
            frames - 1
        };
        let mut keys = waypoints(path, (intervals + 1).clamp(path.len(), frames));
        if !navigation::pace_turns(&mut keys) {
            let needed = navigation::walking_intervals(&keys);
            if needed >= frames {
                return None;
            }
            keys.last_mut().unwrap().frame = needed;
            if !navigation::pace_turns(&mut keys) {
                return None;
            }
        }
        let spare = frames - 1 - keys.last().unwrap().frame;
        let start = if spare == 0 {
            0
        } else {
            rng.random_range(0..=spare)
        };
        Some((keys, start))
    }

    pub(super) fn propose(
        &self,
        scene: &IndoorManifest,
        person: &IndoorHuman,
        boxes: &[(Vec3, Vec3)],
        attempt: usize,
        rng: &mut impl Rng,
    ) -> Option<(Vec<Vec3>, NavigationRecipe, &'static str)> {
        let start = person.position;
        let height = person.stature + 0.05;
        // First try the sampled pace. Only shorten after independent headings,
        // maintaining both the metric minimum and a usable fraction of the route.
        let scale = match attempt {
            0..=15 => 1.,
            16..=31 => 0.80,
            _ => 0.60,
        };
        let target = (self.target * scale).max(self.minimum);
        let low = (target * 0.85).max(self.minimum);
        let high = (target * 1.15).min(self.maximum);
        if attempt == 0 && rng.random_bool(0.20) {
            if let Some(trip) = Self::doorway(scene, start, height, boxes, low..=high, rng) {
                return Some(trip);
            }
        }
        // Short destination-led trips retain bends and turnarounds. Longer trips
        // can turn down several aisles without a single distant straight endpoint.
        if target <= 7. && rng.random_bool(0.42) {
            let angle = rng.random_range(0.0..std::f32::consts::TAU);
            let reach = target * rng.random_range(0.48..1.02);
            let end = start + Vec3::new(angle.cos(), 0., angle.sin()) * reach;
            if let Some((path, recipe)) =
                navigation::sample(start, end, height, WALK_RADIUS, boxes, rng)
            {
                if (low..=high).contains(&recipe.path_length_m) {
                    return Some((path, recipe, "walk"));
                }
            }
        }
        let (path, recipe) = self
            .space
            .travel(start, target, height, WALK_RADIUS, boxes, rng)?;
        // Avoid filling a long clip by repeatedly circling a tiny free pocket.
        // In a compact room, accept a tour covering a smaller share of its extent.
        let excursion = path.iter().map(|p| p.distance(start)).fold(0., f32::max);
        let desired_extent = (target * 0.35)
            .min(0.45 * scene.room_size.x.max(scene.room_size.z))
            .min(6.);
        if excursion < desired_extent * scale {
            return None;
        }
        (recipe.path_length_m + 0.00001 >= low && recipe.path_length_m <= high + 0.00001)
            .then_some((path, recipe, "walk"))
    }
    fn doorway(
        scene: &IndoorManifest,
        start: Vec3,
        height: f32,
        boxes: &[(Vec3, Vec3)],
        distances: std::ops::RangeInclusive<f32>,
        rng: &mut impl Rng,
    ) -> Option<(Vec<Vec3>, NavigationRecipe, &'static str)> {
        let doorway = Vec3::new(scene.door_x, 0., scene.room_size.z * 0.5 + 1.60);
        if !(*distances.start() * 0.5..=*distances.end()).contains(&start.distance(doorway)) {
            return None;
        }
        let mut path = route(scene, start, doorway, height, WALK_RADIUS, boxes)?;
        let length = path.windows(2).map(|p| p[0].distance(p[1])).sum::<f32>();
        if !distances.contains(&length) {
            return None;
        }
        let kind = if rng.random_bool(0.5) {
            path.reverse();
            "enter"
        } else {
            "leave"
        };
        Some((
            path,
            NavigationRecipe {
                kind: kind.into(),
                lateral_fraction: 0.,
                return_fraction: 1.,
                corner_radius_m: 0.,
                path_length_m: length,
            },
            kind,
        ))
    }
}

/// Move the travel and any action stops together on the shared scene timeline.
pub(super) fn place_in_take(
    keys: &mut Vec<Waypoint>,
    actions: &mut [ActionPhase],
    start: usize,
    frames: usize,
) {
    if start > 0 {
        for key in keys.iter_mut() {
            key.frame += start;
        }
        for action in actions {
            action.start_frame += start;
            action.end_frame += start;
        }
        keys[0].constrain_height = true;
        keys.insert(
            0,
            Waypoint {
                frame: 0,
                ..keys[0].clone()
            },
        );
    }
    let end = keys.last_mut().unwrap();
    if end.frame < frames - 1 {
        end.constrain_height = true;
        let hold = Waypoint {
            frame: frames - 1,
            ..end.clone()
        };
        keys.push(hold);
    }
}

impl Travel {
    pub(super) fn fast_path(
        &self,
        h: &IndoorHuman,
        boxes: &[(Vec3, Vec3)],
        attempt: usize,
        rng: &mut impl Rng,
    ) -> Option<(Vec<Vec3>, f32)> {
        let target = (self.target * (1. - 0.09 * attempt as f32)).clamp(self.minimum, self.maximum);
        let (path, recipe) = self.space.travel(
            h.position,
            target,
            h.stature + 0.05,
            WALK_RADIUS,
            boxes,
            rng,
        )?;
        (recipe.path_length_m + 1e-5 >= self.minimum && recipe.path_length_m <= self.maximum + 1e-5)
            .then_some((path, recipe.path_length_m))
    }
}
