//! Reproducible affordance-aware requests and swept navigation through real doors.
use super::{prompts, HumanMotionConfig, MotionPlan, MotionRejection};
use crate::scene::procedural_indoor::humans::IndoorHuman;
use crate::scene::procedural_indoor::layout::{
    segment_hits_box, stream, IndoorManifest, IndoorObject, ObjectKind,
};
use bevy::prelude::*;
use burn_human_motion::Waypoint;
use rand::{seq::SliceRandom, Rng};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
};

mod space;
pub(crate) use space::reserve_model_routes;
pub use space::ModelMotionSpace;
mod travel;
use travel::Travel;

pub const BODY_CLEARANCE: f32 = 0.34;

fn supports_actor(object: &IndoorObject, person: &IndoorHuman) -> bool {
    object.kind == ObjectKind::Chair
        || (person.chair == Some(object.id)
            && person.waiting_seat().is_some()
            && (matches!(
                object.kind,
                ObjectKind::BeamSeating | ObjectKind::Banquette | ObjectKind::Sofa
            ) || (object.kind == ObjectKind::Bench
                && object.variant
                    == crate::scene::procedural_indoor::objects::tables::garden::VARIANT)))
}

/// Independent ARDY noise for a scene/actor pair, separate from appearance and
/// prompt sampling. Replaying the pair repeats the seed; regenerating the scene
/// changes it even when the same person and prompt are reused. Random access
/// keeps actor selection, batch order and preceding planning failures irrelevant.
pub fn motion_seed(scene_seed: u64, actor_id: usize) -> u64 {
    let mut rng = stream(scene_seed, 0x4d4f544e4f495345); // MOTNOISE
    rng.set_word_pos(actor_id as u128 * 2);
    rng.random()
}

/// Condition in a person-centred frame rather than asking the model to denoise
/// large absolute room offsets. This is a rigid coordinate change, not path
/// snapping: generated errors remain visible to the admission checks.
pub fn canonical_request(
    plan: &MotionPlan,
    fallback_heading: f32,
) -> (burn_human_motion::MotionRequest, Transform) {
    let first = &plan.request.waypoints[0];
    let yaw = first.heading.unwrap_or(fallback_heading);
    let world = Transform::from_translation(first.position.with_y(0.0))
        .with_rotation(Quat::from_rotation_y(yaw));
    let inverse = world.to_matrix().inverse();
    let mut request = plan.request.clone();
    for w in &mut request.waypoints {
        w.position = inverse.transform_point3(w.position);
        w.heading = w.heading.map(|h| (h - yaw).sin().atan2((h - yaw).cos()));
    }
    (request, world)
}

pub fn scene_clip(
    mut clip: burn_human_motion::MotionClip,
    transform: Transform,
) -> burn_human_motion::MotionClip {
    for frame in &mut clip.frames {
        frame.root_translation = transform.transform_point(frame.root_translation);
        frame.local_rotations[0] = (transform.rotation * frame.local_rotations[0]).normalize();
    }
    clip.provenance.push_str(&format!(
        "; scene_from_motion={:?}",
        transform.to_matrix().to_cols_array()
    ));
    clip
}

/// Glass partitions and the open leaf are solid navigation obstacles. The
/// main doorway is open only between its actual frame edges.
pub fn obstacles(
    scene: &IndoorManifest,
    actor: usize,
    support: Option<usize>,
) -> Vec<(Vec3, Vec3)> {
    room_obstacles(scene, actor, support, false)
}

fn room_obstacles(
    scene: &IndoorManifest,
    actor: usize,
    support: Option<usize>,
    ground_route: bool,
) -> Vec<(Vec3, Vec3)> {
    let mut boxes = fixed_obstacles(scene, actor, support, ground_route);
    add_people(&mut boxes, scene, actor);
    boxes
}

fn add_people(boxes: &mut Vec<(Vec3, Vec3)>, scene: &IndoorManifest, actor: usize) {
    boxes.extend(
        scene
            .humans
            .iter()
            .filter(|h| h.id != actor)
            .map(|h| h.bounds()),
    );
}

/// Scratch space for a single staging or route-selection pass. Only actors
/// move during staging. Keep the original ordering, including fresh peer bounds
/// after each reposition, and never cache across rooms or furniture changes.
#[derive(Default)]
pub(crate) struct WalkingObstacles {
    boxes: Vec<(Vec3, Vec3)>,
    fixed: usize,
}

impl WalkingObstacles {
    pub(crate) fn for_actor(&mut self, scene: &IndoorManifest, actor: usize) -> &[(Vec3, Vec3)] {
        // An already fitted activity has an actor-specific exclusion.
        if self.fixed == 0
            || scene
                .supported_activities
                .iter()
                .any(|a| a.swept_bounds.is_some())
        {
            self.boxes = fixed_obstacles(scene, actor, None, true);
            self.fixed = self.boxes.len();
        }
        self.boxes.truncate(self.fixed);
        add_people(&mut self.boxes, scene, actor);
        &self.boxes
    }
}

fn fixed_obstacles(
    scene: &IndoorManifest,
    actor: usize,
    support: Option<usize>,
    ground_route: bool,
) -> Vec<(Vec3, Vec3)> {
    let half = scene.room_size * 0.5;
    let mut boxes = scene.camera_obstacles();
    // ARDY routing currently assumes a single ground plane. Keep paths away
    // from raised rug supports instead of letting footwear pass through them.
    boxes.extend(scene.rug_supports.iter().map(|r| {
        // Even thin rugs change the support height. Keep the physical surface
        // for skin validation and reserve its footprint for ground-plane routes.
        let top = if ground_route && r.top > 0.002 {
            r.top.max(0.05)
        } else {
            r.top
        };
        (
            Vec3::new(r.min.x, r.bottom, r.min.y),
            Vec3::new(r.max.x, top, r.max.y),
        )
    }));
    boxes.extend(
        scene
            .supported_activities
            .iter()
            .filter(|a| a.actor_id != actor)
            .filter_map(|a| a.swept_bounds),
    );
    if let Some(motion) = &scene.indoor_motion {
        boxes.extend(
            motion
                .reservations()
                .map(|(a, b)| (a - Vec3::splat(0.025), b + Vec3::splat(0.025))),
        );
    }
    if let Some(e) = &scene.envelope {
        boxes.extend(e.motion_barriers(scene.room_size));
    }
    let adjoining = scene.adjoining_space();
    for (lo, hi) in adjoining.recesses(scene.room_size) {
        // The full missing corner is outside the envelope, including its two walls.
        boxes.push((
            Vec3::new(lo.x - 0.08, 0., lo.y - 0.08),
            Vec3::new(hi.x + 0.08, scene.room_size.y, hi.y + 0.08),
        ));
    }
    let wall = |a: Vec3, b: Vec3| (a, b);
    boxes.extend([
        wall(
            Vec3::new(-half.x - 0.2, 0.0, -half.z - 0.2),
            Vec3::new(
                -half.x + 0.08,
                scene.room_size.y,
                half.z + adjoining.max_depth(),
            ),
        ),
        wall(
            Vec3::new(half.x - 0.08, 0.0, -half.z - 0.2),
            Vec3::new(
                half.x + 0.2,
                scene.room_size.y,
                half.z + adjoining.max_depth(),
            ),
        ),
        wall(
            Vec3::new(-half.x, 0.0, -half.z - 0.2),
            Vec3::new(half.x, scene.room_size.y, -half.z + 0.08),
        ),
        wall(
            Vec3::new(-half.x, 0.0, half.z + adjoining.max_depth() - 0.08),
            Vec3::new(
                half.x,
                scene.room_size.y,
                half.z + adjoining.max_depth() + 0.2,
            ),
        ),
        wall(
            Vec3::new(-half.x, 0.0, half.z - 0.06),
            Vec3::new(
                scene.door_x - scene.entry_width() * 0.5 + 0.022,
                scene.room_size.y,
                half.z + 0.06,
            ),
        ),
        wall(
            Vec3::new(
                scene.door_x + scene.entry_width() * 0.5 - 0.022,
                0.0,
                half.z - 0.06,
            ),
            Vec3::new(half.x, scene.room_size.y, half.z + 0.06),
        ),
    ]);
    boxes.extend(
        scene
            .objects
            .iter()
            .filter(|o| Some(o.id) != support)
            .flat_map(|o| o.obstacle_bounds()),
    );
    boxes
}

pub fn segment_clear(a: Vec3, b: Vec3, height: f32, radius: f32, boxes: &[(Vec3, Vec3)]) -> bool {
    let pad = Vec3::new(radius, 0.0, radius);
    boxes
        .iter()
        .filter(|(lo, hi)| hi.y > 0.04 && lo.y < height)
        .all(|(lo, hi)| {
            !segment_hits_box(
                a.with_y(height * 0.5),
                b.with_y(height * 0.5),
                (*lo - pad).with_y(-1.0),
                (*hi + pad).with_y(height + 1.0),
            )
        })
}

/// A* uses swept edges (including diagonals), then visibility simplifies the
/// polyline. The final endpoints never snap to a grid cell inside furniture.
pub fn route(
    scene: &IndoorManifest,
    a: Vec3,
    b: Vec3,
    height: f32,
    radius: f32,
    boxes: &[(Vec3, Vec3)],
) -> Option<Vec<Vec3>> {
    if !segment_clear(a, a, height, radius, boxes) || !segment_clear(b, b, height, radius, boxes) {
        return None;
    }
    if segment_clear(a, b, height, radius, boxes) {
        return Some(vec![a, b]);
    }
    let step = 0.25;
    let hx = scene.room_size.x * 0.5;
    let hz = scene.room_size.z * 0.5;
    let pos = |(x, z): (i32, i32)| Vec3::new(x as f32 * step, 0.0, z as f32 * step);
    let cell = |p: Vec3| ((p.x / step).round() as i32, (p.z / step).round() as i32);
    let start = cell(a);
    let end = cell(b);
    if !segment_clear(a, pos(start), height, radius, boxes)
        || !segment_clear(pos(end), b, height, radius, boxes)
    {
        return None;
    }
    let heuristic = |p: (i32, i32)| (p.0 - end.0).abs().max((p.1 - end.1).abs()) * 10;
    let mut queue = BinaryHeap::from([Reverse((heuristic(start), 0, start))]);
    let mut cost = HashMap::from([(start, 0)]);
    let mut parents = HashMap::new();
    while let Some(Reverse((_, g, current))) = queue.pop() {
        if current == end {
            let mut path = vec![b, pos(end)];
            let mut c = end;
            while c != start {
                c = parents[&c];
                path.push(pos(c));
            }
            path.push(a);
            path.reverse();
            let mut simplified = vec![a];
            let mut i = 0;
            while i + 1 < path.len() {
                let j = (i + 1..path.len())
                    .rev()
                    .find(|&j| segment_clear(path[i], path[j], height, radius, boxes))?;
                simplified.push(path[j]);
                i = j;
            }
            return Some(simplified);
        }
        if cost.len() > 12000 {
            return None;
        }
        if g != cost[&current] {
            continue;
        }
        for dx in -1..=1 {
            for dz in -1..=1 {
                if dx == 0 && dz == 0 {
                    continue;
                }
                let next = (current.0 + dx, current.1 + dz);
                let p = pos(next);
                if p.x.abs() > hx - radius
                    || p.z < -hz + radius
                    || p.z
                        > hz + scene
                            .adjoining_space()
                            .depth_over(p.x - radius, p.x + radius)
                            - radius
                    || !segment_clear(pos(current), p, height, radius, boxes)
                {
                    continue;
                }
                let next_cost = g + if dx == 0 || dz == 0 { 10 } else { 14 };
                if cost.get(&next).is_none_or(|old| next_cost < *old) {
                    parents.insert(next, current);
                    cost.insert(next, next_cost);
                    queue.push(Reverse((next_cost + heuristic(next), next_cost, next)));
                }
            }
        }
    }
    None
}

fn waypoints(path: &[Vec3], frames: usize) -> Vec<Waypoint> {
    debug_assert!(path.len() >= 2 && path.len() <= frames);
    let total: f32 = path.windows(2).map(|p| p[0].distance(p[1])).sum();
    let mut distance = 0.0;
    let mut points: Vec<Waypoint> = Vec::new();
    for (i, &p) in path.iter().enumerate() {
        if i > 0 {
            distance += p.distance(path[i - 1]);
        }
        let frame = if i == 0 {
            0
        } else if i + 1 == path.len() {
            frames - 1
        } else {
            let ideal = (distance / total.max(1e-8) * (frames - 1) as f32).round() as usize;
            ideal.clamp(points[i - 1].frame + 1, frames - (path.len() - i))
        };
        let delta = if i > 0 && i + 1 < path.len() {
            (p - path[i - 1]).normalize_or_zero() + (path[i + 1] - p).normalize_or_zero()
        } else if i + 1 < path.len() {
            path[i + 1] - p
        } else {
            // A tiny terminal grid connector must not demand a 180-degree
            // turn in the last two frames. Face along the approach corridor.
            let mut j = i - 1;
            while j > 0 && p.distance(path[j]) < 0.5 {
                j -= 1;
            }
            p - path[j]
        };
        let heading = (delta.length_squared() > 1e-6).then(|| delta.x.atan2(delta.z));
        points.push(Waypoint {
            frame,
            position: p,
            heading,
            constrain_height: false,
        });
    }
    points
}

/// Selection is independent of behavior search and model rejection. A high
/// fraction cannot silently become a second Bernoulli sampling after staging.
fn selected_actors(scene: &IndoorManifest, config: &HumanMotionConfig) -> Vec<usize> {
    let mut ids: Vec<_> = scene
        .humans
        .iter()
        .filter(|h| h.exercise_support().is_none())
        .map(|h| h.id)
        .filter(|id| !config.trajectories.iter().any(|t| t.actor_id == *id))
        .collect();
    ids.shuffle(&mut stream(scene.seed, 0x53454c454354));
    let eligible = ids.len() + config.trajectories.len();
    let count = ((eligible as f32 * config.fraction).ceil() as usize)
        .min(config.max_actors.saturating_sub(config.trajectories.len()));
    ids.truncate(count);
    ids
}

fn travel_count(scene_seed: u64, config: &HumanMotionConfig, selected: usize) -> usize {
    let expected = selected as f32
        * config
            .prompt_sampling
            .travel_share(config.locomotion_fraction);
    expected.floor() as usize
        + usize::from(stream(scene_seed, 0x54524156454c).random_bool(expected.fract() as f64))
}

/// Furnish first, then stage moving actors in walkable free space. Seated people
/// are not forced through their desks. This happens before mesh, GI and camera
/// preparation, so a rejected clip still leaves a valid static person in place.
pub fn prepare_scene(scene: &mut IndoorManifest, config: &HumanMotionConfig) -> Result<(), String> {
    config.validate()?;
    let mut staged_scene = scene.clone();
    staged_scene.model_motion_space = None;
    staged_scene.fast_human_motion = None;
    let staged = match config.engine {
        super::HumanMotionEngine::Ardy => stage_walkers(&mut staged_scene, config),
        super::HumanMotionEngine::Procedural => {
            crate::scene::procedural_indoor::humans::activity::fast::stage(
                &mut staged_scene,
                config,
            )
        }
    };
    let reserve =
        config.engine == super::HumanMotionEngine::Ardy && staged_scene.fits_world_before_rig();
    if reserve {
        reserve_model_routes(&mut staged_scene, config)?;
    }
    if config.engine == super::HumanMotionEngine::Procedural {
        crate::scene::procedural_indoor::humans::activity::fast::select(&mut staged_scene, config);
    }
    if staged || reserve {
        staged_scene.resample_cameras(
            scene.cameras.len(),
            scene.camera_settings.clone(),
            scene.camera_aspect_ratio,
        )?;
        crate::scene::procedural_indoor::humans::validate(&staged_scene)?;
    }
    *scene = staged_scene;
    Ok(())
}

/// Place walkers independently of the cameras. Fresh generation calls this
/// with a validated policy before the first camera solve.
pub(crate) fn stage_walkers(scene: &mut IndoorManifest, config: &HumanMotionConfig) -> bool {
    let selected = selected_actors(scene, config);
    let count = travel_count(scene.seed, config, selected.len());
    stage_people(scene, config, selected.into_iter().take(count), 128)
}

pub(crate) fn stage_people(
    scene: &mut IndoorManifest,
    config: &HumanMotionConfig,
    actors: impl IntoIterator<Item = usize>,
    attempts: usize,
) -> bool {
    let mut staged = false;
    let columns = std::cell::OnceCell::new();
    let mut obstacles = WalkingObstacles::default();
    for id in actors {
        let index = scene.humans.iter().position(|h| h.id == id).unwrap();
        let original = &scene.humans[index];
        let mut pose = None;
        let mut rng = stream(original.seed, 0x5354414745);
        let boxes = obstacles.for_actor(scene, id);
        let radius = BODY_CLEARANCE.max(original.shoulder_width * 0.75);
        let space = super::navigation::WalkingSpace::new(
            boxes,
            original.stature + 0.05,
            radius.max(travel::WALK_RADIUS),
        );
        let reach = (config.maximum_travel() * 0.35).clamp(1.4, 4.5);
        let half = scene.room_size * 0.5;
        let interior = (half.xz() - Vec2::splat(0.65)).max(Vec2::splat(0.01));
        let mut best = None;
        for attempt in 0..attempts {
            let p = if attempt == 0 && original.chair.is_none() {
                original.position
            } else {
                let x = rng.random_range(-interior.x..interior.x);
                let depth = scene.adjoining_space().depth_over(x - 0.65, x + 0.65);
                let z = if depth > 1.4
                    && (original.neighbor || attempt >= attempts / 2)
                    && rng.random_bool(0.22)
                {
                    rng.random_range((half.z + 0.65)..(half.z + depth - 0.65))
                } else {
                    rng.random_range(-interior.y..interior.y)
                };
                Vec3::new(x, 0., z)
            };
            if p.y.abs() > 0.002
                || scene.floor_height(p.xz()).abs() > 0.002
                || !segment_clear(p, p, original.stature, radius + 0.12, boxes)
            {
                continue;
            }
            let yaw = rng.random_range(-std::f32::consts::PI..std::f32::consts::PI);
            let candidate = pose
                .get_or_insert_with(|| {
                    crate::scene::procedural_indoor::humans::WalkingPose::new(
                        original,
                        scene.generator_version,
                    )
                })
                .at(p, yaw, p.z > half.z);
            if !crate::scene::procedural_indoor::humans::placement_clear_with_columns(
                scene, candidate, &columns,
            ) {
                continue;
            }
            let span = space.staging_reach(p, reach);
            if span >= 1.4 && best.as_ref().is_none_or(|(old, _)| span > *old) {
                best = Some((span, candidate.clone()));
                if span >= reach {
                    break;
                }
            }
        }
        if let Some((_, candidate)) = best {
            scene.humans[index] = candidate;
            staged = true;
        }
    }
    staged
}

/// Minimum simultaneous separation along piecewise linear timed paths. This
/// allows two people to use an aisle at different times, unlike a full-path AABB.
fn paths_conflict(a: &[Waypoint], b: &[Waypoint]) -> bool {
    // Before the first and after the last authored key the occupant holds
    // position, as in playback. Walk both lists of events in chronological order.
    let at = |points: &[Waypoint], next: usize, frame: usize| {
        if next == 0 {
            return points[0].position.xz();
        }
        if next == points.len() {
            return points[next - 1].position.xz();
        }
        let (first, last) = (&points[next - 1], &points[next]);
        first.position.xz().lerp(
            last.position.xz(),
            (frame - first.frame) as f32 / (last.frame - first.frame) as f32,
        )
    };
    let (mut ai, mut bi, mut start) = (0, 0, 0);
    while let Some(end) = a
        .get(ai)
        .map(|w| w.frame)
        .into_iter()
        .chain(b.get(bi).map(|w| w.frame))
        .min()
    {
        let delta = at(a, ai, start) - at(b, bi, start);
        let change = at(a, ai, end) - at(b, bi, end) - delta;
        let t = (-delta.dot(change) / change.length_squared().max(1e-8)).clamp(0., 1.);
        if (delta + change * t).length_squared() < 0.80 * 0.80 {
            return true;
        }
        ai += usize::from(a.get(ai).is_some_and(|w| w.frame == end));
        bi += usize::from(b.get(bi).is_some_and(|w| w.frame == end));
        start = end;
    }
    false
}

enum CameraClearance {
    Ceiling(Vec3, Vec3),
    Room(Vec<Vec3>),
}
impl CameraClearance {
    fn sample(scene: &IndoorManifest, frames: usize) -> Vec<Self> {
        scene
            .cameras
            .iter()
            .map(|camera| {
                if let Some((lo, hi)) = camera.ceiling_sweep_bounds() {
                    Self::Ceiling(lo, hi)
                } else {
                    let mut trajectory = camera.runtime_trajectory();
                    Self::Room(
                        (0..frames)
                            .map(|frame| {
                                trajectory
                                    .sample(frame as f32 / (frames - 1) as f32)
                                    .translation
                            })
                            .collect(),
                    )
                }
            })
            .collect()
    }
}
fn camera_path_clear(
    cameras: &[CameraClearance],
    scene: &IndoorManifest,
    plan: &MotionPlan,
    stature: f32,
) -> bool {
    if cameras.is_empty() {
        return true;
    }
    (0..plan.request.frames).all(|frame| {
        let position = super::validation::expected_position(plan, frame).with_y(0.0);
        cameras.iter().all(|camera| match camera {
            CameraClearance::Ceiling(lo, hi) => {
                lo.y > scene.floor_height(position.xz()) + stature + 0.15
                    || position.xz().cmplt(lo.xz() - Vec2::splat(0.65)).any()
                    || position.xz().cmpgt(hi.xz() + Vec2::splat(0.65)).any()
            }
            CameraClearance::Room(samples) => {
                let p = samples[frame];
                p.y > stature + 0.15 || p.with_y(0.0).distance(position) > 0.65
            }
        })
    })
}

pub fn plan(
    scene: &IndoorManifest,
    config: &HumanMotionConfig,
) -> Result<(Vec<MotionPlan>, Vec<MotionRejection>), String> {
    config.validate()?;
    if config.engine != super::HumanMotionEngine::Ardy {
        return Err(
            "procedural motion uses the fitted room manifest; model plans require the ardy engine"
                .into(),
        );
    }
    let half = scene.room_size * 0.5;
    for explicit in &config.trajectories {
        if explicit.waypoints.iter().any(|w| {
            w.position.x.abs() > half.x - BODY_CLEARANCE
                || w.position.z < -half.z + BODY_CLEARANCE
                || w.position.z
                    > half.z
                        + scene.adjoining_space().depth_over(
                            w.position.x - BODY_CLEARANCE,
                            w.position.x + BODY_CLEARANCE,
                        )
                        - BODY_CLEARANCE
        }) {
            return Err(format!(
                "motion actor {} leaves the generated floor",
                explicit.actor_id
            ));
        }
    }

    let cameras = std::cell::OnceCell::new();
    let cameras = || {
        cameras
            .get_or_init(|| {
                if !scene.fits_world_before_rig() {
                    CameraClearance::sample(scene, config.frames)
                } else {
                    Vec::new()
                }
            })
            .as_slice()
    };
    let mut plans = Vec::new();
    let mut rejected = Vec::new();
    let mut reserved: Vec<Vec<Waypoint>> = Vec::new();
    for explicit in &config.trajectories {
        let Some(person) = scene.humans.iter().find(|h| h.id == explicit.actor_id) else {
            return Err(format!("motion actor {} does not exist", explicit.actor_id));
        };
        if person.exercise_support().is_some() {
            return Err(format!(
                "motion actor {} is fitted to an exercise station",
                person.id
            ));
        }
        if person.position.y.abs() > 0.002 {
            return Err(format!(
                "motion actor {} is on a nonzero floor; stair/level motion is not supported",
                person.id
            ));
        }
        let support = explicit.support_chair.or(person.chair);
        if let Some(id) = support {
            if !scene
                .objects
                .get(id)
                .is_some_and(|o| o.id == id && supports_actor(o, person))
            {
                return Err(format!(
                    "motion actor {} references a missing support chair",
                    person.id
                ));
            }
        }
        let boxes = room_obstacles(scene, person.id, support, true);
        if explicit.waypoints.windows(2).any(|w| {
            !segment_clear(
                w[0].position,
                w[1].position,
                person.stature,
                if support.is_some() {
                    0.30
                } else {
                    BODY_CLEARANCE
                },
                &boxes,
            )
        }) {
            return Err(format!(
                "motion actor {} trajectory intersects an obstacle",
                person.id
            ));
        }
        let request = config.request(
            explicit.prompt.clone(),
            motion_seed(scene.seed, person.id),
            explicit.waypoints.clone(),
        );
        if reserved
            .iter()
            .any(|p| paths_conflict(&request.waypoints, p))
        {
            return Err(format!(
                "motion actor {} conflicts with another timed path",
                person.id
            ));
        }
        let plan = MotionPlan {
            actor_id: person.id,
            behavior: "explicit".into(),
            request,
            support_chair: support,
            prompt_recipe: None,
        };
        if !camera_path_clear(cameras(), scene, &plan, person.stature) {
            return Err(format!(
                "motion actor {} trajectory intersects a camera path",
                person.id
            ));
        }
        reserved.push(plan.request.waypoints.clone());
        plans.push(plan);
    }
    let selected = selected_actors(scene, config);
    let travelers = travel_count(scene.seed, config, selected.len());
    for (index, id) in selected.into_iter().enumerate() {
        if scene.supported_activities.iter().any(|a| a.actor_id == id) {
            continue;
        }
        let wants_travel = index < travelers;
        let mut rng = stream(motion_seed(scene.seed, id), 0x4d4f54494f4e);
        let person = scene.humans.iter().find(|h| h.id == id).unwrap();
        if person.position.y.abs() > 0.002 {
            rejected.push(MotionRejection {
                actor_id: person.id,
                reason:
                    "actor on nonzero floor retained static; stair/level motion is not supported"
                        .into(),
            });
            continue;
        }
        let mut found = None;
        let support = person.chair;
        let choose_family = |rng: &mut _| {
            if wants_travel {
                Some(prompts::Family::Locomotion)
            } else if support.is_some() {
                Some(config.prompt_sampling.sample_family(rng))
            } else {
                config.prompt_sampling.sample_in_place(rng)
            }
        };
        let Some(preferred_family) = choose_family(&mut rng) else {
            rejected.push(MotionRejection {
                actor_id: id,
                reason: "no enabled in-place action for a standing actor with room travel disabled"
                    .into(),
            });
            continue;
        };
        if wants_travel && support.is_some() {
            rejected.push(MotionRejection {
                actor_id: id,
                reason: "could not stage a standing actor for requested room travel".into(),
            });
            continue;
        }
        if let Some(id) = support {
            if !scene
                .objects
                .get(id)
                .is_some_and(|o| o.id == id && supports_actor(o, person))
            {
                return Err("missing support chair".into());
            }
        }
        let boxes = room_obstacles(scene, person.id, support, true);
        let walking = (wants_travel && support.is_none())
            .then(|| Travel::new(config, person, &boxes, &mut rng));
        for attempt in 0..48 {
            // Dense furnishings deserve most of the fixed search budget for
            // the requested family before trying easier fallback behaviors.
            let family = if attempt < 40 {
                preferred_family
            } else {
                choose_family(&mut rng).unwrap_or(preferred_family)
            };
            let headroom =
                (scene.ceiling_height(person.position.xz()) - person.stature - 0.05).max(0.0);
            let mut points;
            let mut navigation = None;
            let mut draft = if support.is_some() {
                let seated_pelvis = if person.fitted_pan_height().is_some() {
                    person.joints[0].y
                } else {
                    person
                        .pose_program
                        .as_ref()
                        .and_then(|p| p.stool_support)
                        .map_or(0.61, |p| p.seat_height_m + 0.14)
                };
                if family == prompts::Family::Locomotion {
                    // A stool at a table often has no space directly ahead.
                    // Try side approaches in the existing search budget; keep
                    // the backrest behind the actor and validate the full sweep.
                    let turn = if attempt > 0
                        && person
                            .pose_program
                            .as_ref()
                            .is_some_and(|p| p.stool_support.is_some())
                    {
                        let side = if (attempt + person.id).is_multiple_of(2) {
                            -1.
                        } else {
                            1.
                        };
                        side * rng.random_range(0.75..1.70)
                    } else {
                        0.
                    };
                    let front = person.position
                        + Quat::from_rotation_y(person.yaw + turn) * Vec3::new(0.0, 0.0, -0.72);
                    let sit = rng.random_bool(0.5);
                    let path = if sit {
                        [front, person.position]
                    } else {
                        [person.position, front]
                    };
                    points = waypoints(&path, config.frames);
                    for (i, w) in points.iter_mut().enumerate() {
                        w.heading = Some(person.yaw + std::f32::consts::PI);
                        w.constrain_height = true;
                        w.position.y = if sit == (i == 0) { 0.94 } else { seated_pelvis };
                    }
                    prompts::chair(if sit { "sit" } else { "stand" }, config, &mut rng)
                } else {
                    let Some(action) = prompts::sample_action(
                        &config.prompt_sampling,
                        Some(family),
                        config.frames - 1,
                        headroom,
                        true,
                        &mut rng,
                    ) else {
                        continue;
                    };
                    points = waypoints(&[person.position, person.position], config.frames);
                    for w in &mut points {
                        w.heading = Some(person.yaw + std::f32::consts::PI);
                    }
                    prompts::stationary(action, &mut points, config, Some(seated_pelvis), &mut rng)
                }
            } else if family == prompts::Family::Locomotion {
                let Some(travel) = &walking else {
                    continue;
                };
                let Some((path, recipe, behavior)) =
                    travel.propose(scene, person, &boxes, attempt, &mut rng)
                else {
                    continue;
                };
                let Some((keys, start)) =
                    travel.timed_waypoints(&path, recipe.path_length_m, config.frames, &mut rng)
                else {
                    continue;
                };
                points = keys;
                navigation = Some(recipe);
                let returning = navigation.as_ref().is_some_and(|n| n.kind == "return");
                let holds = prompts::EndpointHolds::for_take(
                    start,
                    points.last().unwrap().frame,
                    config.frames,
                );
                let sequence = (behavior == "walk" && !returning)
                    .then(|| {
                        prompts::walking_sequence(
                            &mut points,
                            config,
                            start,
                            person.stature,
                            headroom,
                            &boxes,
                            &mut rng,
                        )
                    })
                    .flatten();
                let mut draft = sequence.unwrap_or_else(|| {
                    prompts::locomotion(
                        if returning { "return" } else { behavior },
                        &mut points,
                        config,
                        headroom,
                        holds,
                        &mut rng,
                    )
                });
                travel::place_in_take(&mut points, &mut draft.recipe.actions, start, config.frames);
                draft
            } else {
                let Some(action) = prompts::sample_action(
                    &config.prompt_sampling,
                    Some(family),
                    config.frames - 1,
                    headroom,
                    false,
                    &mut rng,
                ) else {
                    continue;
                };
                points = waypoints(&[person.position, person.position], config.frames);
                for w in &mut points {
                    // Anny's forward is -Z; ARDY heading zero is +Z.
                    w.heading = Some(person.yaw + std::f32::consts::PI);
                }
                prompts::stationary(action, &mut points, config, None, &mut rng)
            };
            if let Some(navigation) = navigation {
                // Keep the core gait/action prompt short. The dense waypoints
                // supply turns; metadata records the travel program separately.
                draft.recipe.navigation = Some(navigation);
            }
            let radius = if support.is_some() {
                if draft.behavior == "seated_gesture" {
                    0.25
                } else {
                    0.30
                }
            } else {
                draft.radius.max(BODY_CLEARANCE)
            };
            // Check the final timed polyline too: integer frame allocation must
            // not delete a navigation corner and cut across an obstacle.
            if points.windows(2).any(|p| {
                !segment_clear(
                    p[0].position,
                    p[1].position,
                    person.stature + draft.headroom + 0.05,
                    radius,
                    &boxes,
                )
            }) {
                continue;
            }
            if draft.behavior == "seated_gesture" {
                // The supported lower body is already placed. Upper-body gestures
                // need clearance above desktops, rather than a floor-to-head disk.
                let upper_body = points[0].position.y + 0.34;
                let upper: Vec<_> = boxes
                    .iter()
                    .copied()
                    .filter(|(_, hi)| hi.y > upper_body)
                    .collect();
                if !segment_clear(
                    person.position,
                    person.position,
                    person.stature + 0.05,
                    draft.radius,
                    &upper,
                ) {
                    continue;
                }
            }
            prompts::anchor_elastic_gait(
                &mut points,
                draft.recipe.gait.as_deref(),
                config.dense_trajectory,
            );
            let request = config.request(draft.text, motion_seed(scene.seed, person.id), points);
            if reserved
                .iter()
                .any(|p| paths_conflict(&request.waypoints, p))
            {
                continue;
            }
            let plan = MotionPlan {
                actor_id: person.id,
                behavior: draft.behavior,
                request,
                support_chair: support,
                prompt_recipe: Some(draft.recipe),
            };
            if !camera_path_clear(cameras(), scene, &plan, person.stature) {
                continue;
            }
            reserved.push(plan.request.waypoints.clone());
            found = Some(plan);
            break;
        }
        if let Some(plan) = found {
            plans.push(plan);
        } else {
            rejected.push(MotionRejection {
                actor_id: person.id,
                reason: if let Some(travel) = walking {
                    format!(
                        "walking route search exhausted for {:.2}..={:.2} m given the actor, room and camera timeline",
                        travel.minimum, travel.maximum
                    )
                } else { "no collision-free behavior fits the available space".into() },
            });
        }
    }
    Ok((plans, rejected))
}

/// Reuse the swept-floor navigation and paced corners without a text request,
/// autoregressive windows or doorway A*. Every proposal starts at the placed actor.
pub(crate) fn procedural_route(
    scene: &IndoorManifest,
    person: &IndoorHuman,
    config: &HumanMotionConfig,
    obstacles: &mut WalkingObstacles,
    rng: &mut impl Rng,
) -> Vec<crate::scene::procedural_indoor::humans::activity::fast::RouteKey> {
    use crate::scene::procedural_indoor::humans::activity::fast::RouteKey;
    let boxes = obstacles.for_actor(scene, person.id);
    let travel = Travel::new(config, person, boxes, rng);
    let height = person.stature + 0.05;
    if !segment_clear(
        person.position,
        person.position,
        height,
        travel::WALK_RADIUS,
        boxes,
    ) {
        return vec![];
    }
    for attempt in 0..6 {
        let Some((mut path, length)) = travel.fast_path(person, boxes, attempt, rng) else {
            continue;
        };
        if path.windows(2).any(|w| {
            let n = (w[0].distance(w[1]) / 0.16).ceil().max(1.) as usize;
            (0..=n).any(|i| {
                scene
                    .floor_height(w[0].lerp(w[1], i as f32 / n as f32).xz())
                    .abs()
                    > 0.002
            })
        }) {
            continue;
        }
        let spare = config
            .frames
            .saturating_sub((length * 20. / 1.12).ceil() as usize + 1);
        let pause = if spare >= 10 && rng.random_bool(config.sequence_fraction.into()) {
            rng.random_range(10..=spare.min(38))
        } else {
            0
        };
        if pause > 0 && path.len() == 2 {
            path.insert(1, path[0].lerp(path[1], rng.random_range(0.35..0.65)));
        }
        let Some((mut keys, start)) =
            travel.timed_waypoints(&path, length, config.frames - pause, rng)
        else {
            continue;
        };
        if pause > 0 {
            // Stop well inside the walk; a corner fillet can have short edges.
            let k = (1..path.len() - 1)
                .min_by(|&a, &b| {
                    let mid = (keys[0].frame + keys.last().unwrap().frame) / 2;
                    keys[a]
                        .frame
                        .abs_diff(mid)
                        .cmp(&keys[b].frame.abs_diff(mid))
                })
                .unwrap();
            for key in &mut keys[k + 1..] {
                key.frame += pause;
            }
            keys.insert(
                k + 1,
                Waypoint {
                    frame: keys[k].frame + pause,
                    ..keys[k].clone()
                },
            );
        }
        travel::place_in_take(&mut keys, &mut [], start, config.frames);
        let mut previous = keys[0].position;
        let mut distance = 0.;
        return keys
            .into_iter()
            .map(|w| {
                distance += previous.xz().distance(w.position.xz());
                previous = w.position;
                RouteKey {
                    frame: w.frame,
                    position: w.position.xz(),
                    yaw: w.heading.unwrap_or(person.yaw - std::f32::consts::PI)
                        + std::f32::consts::PI,
                    distance_m: distance,
                }
            })
            .collect();
    }
    vec![]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn motion_routes_respect_the_adjoining_return_wall() {
        use crate::scene::procedural_indoor::layout::{
            AdjoiningReturn, AdjoiningSpace, IndoorLayout,
        };
        let mut scene =
            IndoorManifest::generate_with_humans(31, IndoorLayout::Conference, 0.3, 0, 0.).unwrap();
        scene.objects.clear();
        scene.humans.clear();
        scene.adjoining = Some(AdjoiningSpace {
            depth_m: 3.2,
            side_return: Some(AdjoiningReturn {
                positive_x: true,
                split_x_m: 0.,
                extra_depth_m: 2.3,
            }),
            ..default()
        });
        let front = scene.room_size.z * 0.5;
        let left = Vec3::new(-1.6, 0., front + 2.);
        let right = Vec3::new(1.2, 0., front + 4.6);
        let outside = Vec3::new(-1.6, 0., front + 4.6);
        let boxes = obstacles(&scene, usize::MAX, None);
        assert!(!segment_clear(left, right, 1.7, BODY_CLEARANCE, &boxes));
        assert!(route(&scene, left, outside, 1.7, BODY_CLEARANCE, &boxes).is_none());
        let path = route(&scene, left, right, 1.7, BODY_CLEARANCE, &boxes).unwrap();
        assert!(path.len() > 2);
        for edge in path.windows(2) {
            for t in 0..=32 {
                let p = edge[0].lerp(edge[1], t as f32 / 32.).xz();
                assert!(scene.adjoining_space().contains_bounds(
                    scene.room_size,
                    p,
                    p,
                    BODY_CLEARANCE
                ));
            }
        }
    }

    #[test]
    fn adjoining_alcove_excludes_both_exterior_shoulders_from_walking_routes() {
        use crate::scene::procedural_indoor::layout::{
            AdjoiningAlcove, AdjoiningSpace, IndoorLayout,
        };
        let mut scene =
            IndoorManifest::generate_with_humans(31, IndoorLayout::Conference, 0.3, 0, 0.).unwrap();
        scene.objects.clear();
        scene.humans.clear();
        scene.adjoining = Some(AdjoiningSpace {
            depth_m: 3.2,
            alcove: Some(AdjoiningAlcove {
                min_x_m: -1.1,
                max_x_m: 1.3,
                extra_depth_m: 2.3,
            }),
            ..default()
        });
        let z = scene.room_size.z * 0.5;
        let entrance = Vec3::new(0., 0., z + 1.8);
        let seat = Vec3::new(0., 0., z + 4.6);
        let boxes = obstacles(&scene, usize::MAX, None);
        assert!(segment_clear(entrance, seat, 1.7, BODY_CLEARANCE, &boxes));
        for x in [-2., 2.] {
            let outside = Vec3::new(x, 0., z + 4.6);
            assert!(!segment_clear(seat, outside, 1.7, BODY_CLEARANCE, &boxes));
            assert!(route(&scene, entrance, outside, 1.7, BODY_CLEARANCE, &boxes).is_none());
        }
    }

    #[test]
    fn noise_seeds_separate_scenes_actors_and_high_bits() {
        let mut seen = std::collections::HashSet::new();
        for scene in 0..4096 {
            for actor in 0..16 {
                let seed = motion_seed(scene, actor);
                assert!(seen.insert(seed), "repeated noise seed at {scene}/{actor}");
                assert_eq!(seed, motion_seed(scene, actor));
                assert_ne!(seed, motion_seed(scene ^ (1 << 63), actor));
            }
        }
        let forward: Vec<_> = (0..16).map(|id| motion_seed(42, id)).collect();
        let reverse: Vec<_> = (0..16).rev().map(|id| motion_seed(42, id)).collect();
        assert!(forward.iter().eq(reverse.iter().rev()));
    }

    #[test]
    fn repeated_prompt_and_person_get_scene_specific_noise_without_changing_conditioning() {
        use super::super::HumanTrajectory;
        use crate::scene::procedural_indoor::layout::IndoorLayout;
        let mut scene =
            IndoorManifest::generate_with_humans(0, IndoorLayout::Mixed, 0.35, 0, 0.7).unwrap();
        let mut config = HumanMotionConfig {
            fraction: 1.0,
            locomotion_fraction: 1.0,
            max_actors: 16,
            ..default()
        };
        prepare_scene(&mut scene, &config).unwrap();
        let (automatic, _) = plan(&scene, &config).unwrap();
        assert!(!automatic.is_empty());
        for p in &automatic {
            assert_eq!(p.request.seed, motion_seed(scene.seed, p.actor_id));
        }
        let first = &automatic[0];
        config.fraction = 0.0;
        config.trajectories = vec![HumanTrajectory {
            actor_id: first.actor_id,
            prompt: "A person waves the right hand.".into(),
            support_chair: first.support_chair,
            waypoints: first.request.waypoints.clone(),
        }];
        let request = |scene: &IndoorManifest| {
            let (plans, rejected) = plan(scene, &config).unwrap();
            assert!(rejected.is_empty());
            assert_eq!(plans.len(), 1);
            let canonical = canonical_request(&plans[0], 0.0).0;
            assert_eq!(canonical.seed, plans[0].request.seed);
            canonical
        };
        let a = request(&scene);
        // Hold geometry, identity, prompt and waypoints fixed; only the scene
        // seed changes, as it does when advancing the indoor sequence.
        scene.seed += 1;
        let b = request(&scene);
        assert_ne!(a.seed, b.seed);
        let mut same_conditioning = b.clone();
        same_conditioning.seed = a.seed;
        assert_eq!(
            serde_json::to_value(&a).unwrap(),
            serde_json::to_value(&same_conditioning).unwrap()
        );
        scene.seed -= 1;
        for h in &mut scene.humans {
            h.seed = h.seed.wrapping_add(1); // appearance is not the noise source
        }
        assert_eq!(
            serde_json::to_value(&a).unwrap(),
            serde_json::to_value(request(&scene)).unwrap()
        );
    }

    fn wp(frame: usize, x: f32, z: f32) -> Waypoint {
        Waypoint {
            frame,
            position: Vec3::new(x, 0.0, z),
            heading: None,
            constrain_height: false,
        }
    }
    #[test]
    fn reservations_use_simultaneous_paths_not_their_union_aabbs() {
        let a = [wp(0, -2.0, 0.0), wp(100, 2.0, 0.0)];
        assert!(paths_conflict(&a, &[wp(0, 0.0, -2.0), wp(100, 0.0, 2.0)]));
        assert!(!paths_conflict(&a, &[wp(0, 0.0, -4.0), wp(100, 0.0, 0.0)]));
        assert!(paths_conflict(&a, &[wp(101, -2.0, 0.0), wp(200, 2.0, 0.0)]));
    }
    #[test]
    fn shared_walking_obstacles_track_repositioned_peers_in_original_order() {
        use crate::scene::procedural_indoor::layout::IndoorLayout;
        let mut scene =
            IndoorManifest::generate_with_humans(94300, IndoorLayout::Cafeteria, 0.65, 0, 1.)
                .unwrap();
        assert!(scene.humans.len() >= 2);
        let mut cache = WalkingObstacles::default();
        for index in [0, 1, 0] {
            let id = scene.humans[index].id;
            assert_eq!(
                cache.for_actor(&scene, id),
                room_obstacles(&scene, id, None, true)
            );
            scene.humans[index].position.x += 0.43;
        }
    }

    #[test]
    fn selected_fraction_is_a_quota_and_staging_preserves_identity_and_clearance() {
        use crate::scene::procedural_indoor::layout::IndoorLayout;
        for seed in 0..12 {
            let mut scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.35, 0, 0.7)
                    .unwrap();
            let config = HumanMotionConfig {
                fraction: 1.0,
                locomotion_fraction: 1.0,
                max_actors: 16,
                ..default()
            };
            let before = scene.humans.clone();
            assert_eq!(
                selected_actors(&scene, &config).len(),
                scene.humans.len().min(16)
            );
            prepare_scene(&mut scene, &config).unwrap();
            let first = serde_json::to_string(&scene.humans).unwrap();
            scene.humans = before.clone();
            prepare_scene(&mut scene, &config).unwrap();
            assert_eq!(first, serde_json::to_string(&scene.humans).unwrap());
            for (a, b) in before.iter().zip(&scene.humans) {
                assert_eq!(
                    (a.id, a.seed, a.stature, a.outfit),
                    (b.id, b.seed, b.stature, b.outfit)
                );
                assert_eq!(a.appearance, b.appearance);
                assert!(crate::scene::procedural_indoor::humans::placement_clear(
                    &scene, b
                ));
            }
        }
    }
}

#[cfg(test)]
mod qualification;
