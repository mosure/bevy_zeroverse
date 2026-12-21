//! A mid-stride person needs free floor in front of their next footfall.
//! Stage only after the final furniture and peers have been placed. The
//! motion planner still owns all travel and support transitions over time.
use super::*;
use crate::{
    human_motion::planning::{segment_clear, WalkingObstacles},
    scene::procedural_indoor::program::{hallway, Zone},
};

pub(in crate::scene::procedural_indoor::humans) const VERSION: u32 = 549;

#[cfg(test)]
mod tests;

fn passage<'a>(scene: &'a IndoorManifest, h: &IndoorHuman) -> Option<&'a Zone> {
    let p = scene.program.as_ref()?;
    let z = p.containing_zone(h.position.xz())?;
    let zone = &p.zones[z];
    (zone.activity == IndoorLayout::Hallway
        || (scene.layout == IndoorLayout::Hallway && p.primary_zone == Some(z)))
    .then_some(zone)
}

fn has_presentation(scene: &IndoorManifest, h: &IndoorHuman) -> bool {
    scene.objects.iter().any(|o| {
        !o.neighbor
            && matches!(
                o.kind,
                ObjectKind::Lectern
                    | ObjectKind::TeachingBoard
                    | ObjectKind::Whiteboard
                    | ObjectKind::Display
            )
            && o.position.xz().distance_squared(h.position.xz()) < 2.2 * 2.2
    })
}

pub(in crate::scene::procedural_indoor) fn orient_pedestrians(
    scene: &mut IndoorManifest,
    columns: &PlacementStructure,
) {
    if scene.generator_version < VERSION {
        return;
    }
    let mut obstacles = WalkingObstacles::default();
    for index in 0..scene.humans.len() {
        let h = &scene.humans[index];
        if !matches!(
            h.pose,
            HumanPoseKind::StandingWalking
                | HumanPoseKind::StandingRelaxed
                | HumanPoseKind::StandingPresenting
                | HumanPoseKind::StandingConversation
        ) || h.neighbor
            || h.chair.is_some()
            || h.workstation.is_some()
            || h.worktop_contact.is_some()
            || h.exercise_support().is_some()
        {
            continue;
        }
        let hall = passage(scene, h);
        let walking = h.pose == HumanPoseKind::StandingWalking;
        let mut rng = stream(h.seed, u64::from_le_bytes(*b"Footpath"));
        let traffic = hall.is_some()
            && h.position.y.abs() <= 0.002
            && match h.pose {
                HumanPoseKind::StandingPresenting => {
                    rng.random_bool(0.84) && !has_presentation(scene, h)
                }
                HumanPoseKind::StandingRelaxed => rng.random_bool(0.31),
                _ => false,
            };

        let mut heading = Heading {
            scene,
            h,
            columns,
            hall,
            obstacles: if (walking || traffic) && h.position.y.abs() <= 0.002 {
                obstacles.for_actor(scene, h.id)
            } else {
                &[]
            },
            gait: Default::default(),
        };
        let next = if h.position.y.abs() > 0.002 && walking {
            // Keep the bearing on narrow raised supports.
            heading.at(h.yaw, true)
        } else if walking || traffic {
            heading.choose(&mut rng).or_else(|| {
                if walking {
                    heading
                        .at(h.yaw, !heading.clear(h.yaw, 1.25))
                        .or_else(|| heading.pause())
                } else {
                    None
                }
            })
        } else {
            None
        };
        if let Some(person) = next {
            scene.humans[index] = person;
        }
    }
}
struct Heading<'a> {
    scene: &'a IndoorManifest,
    h: &'a IndoorHuman,
    hall: Option<&'a Zone>,
    columns: &'a PlacementStructure,
    obstacles: &'a [(Vec3, Vec3)],
    gait: [Option<IndoorHuman>; 3],
}

fn fits(scene: &IndoorManifest, columns: &PlacementStructure, candidate: &IndoorHuman) -> bool {
    room_for(scene, columns, candidate, scene.attendance.is_some())
}

pub(super) fn room_for(
    scene: &IndoorManifest,
    columns: &PlacementStructure,
    candidate: &IndoorHuman,
    reserve_routes: bool,
) -> bool {
    let (lo, hi) = candidate.bounds();
    (!reserve_routes || attendance::standing_access(scene, lo, hi))
        && placement_clear_with_columns(scene, candidate, columns)
}

/// Reserve space for the dressed arms while the floor position is
/// still a proposal. There may no longer be space to move a hand off
/// a thigh after a queue fills in or a neighbour takes the next spot.
pub(super) fn admit(
    scene: &IndoorManifest,
    columns: &PlacementStructure,
    h: &mut IndoorHuman,
    reserve_routes: bool,
) -> bool {
    let clear = |candidate: &IndoorHuman| room_for(scene, columns, candidate, reserve_routes);
    if scene.generator_version < VERSION
        || !matches!(
            h.pose,
            HumanPoseKind::StandingWalking
                | HumanPoseKind::StandingRelaxed
                | HumanPoseKind::StandingPresenting
                | HumanPoseKind::StandingConversation
        )
    {
        return clear(h);
    }
    let Some(initial) = &h.pose_program else {
        return clear(h);
    };
    use poses::RestLane;
    // Check the silhouette we will actually keep. Try a forearm in
    // front of the waist only if the natural resting pose won't fit.
    let mut trial = None;
    for lane in [RestLane::Beside, RestLane::Ahead, RestLane::Gather] {
        let mut program = initial.clone();
        if !program.fit_hands(h, &h.joints, lane) {
            if trial.is_none() {
                return clear(h);
            }
            continue;
        }
        let candidate = trial.get_or_insert_with(|| h.clone());
        candidate.joints = program.solve(h.stature, h.build, h.shoulder_width, false);
        candidate.pose_program = Some(program);
        update_bounds(candidate);
        if clear(candidate) {
            std::mem::swap(h, candidate);
            return true;
        }
    }
    false
}

impl Heading<'_> {
    fn clear(&self, yaw: f32, length: f32) -> bool {
        let (s, c) = yaw.sin_cos();
        let from = self.h.position;
        segment_clear(
            from,
            from - Vec3::new(s, 0., c) * length,
            self.h.stature + 0.015,
            0.27,
            self.obstacles,
        )
    }
    fn try_step(&mut self, yaw: f32, length: f32) -> Option<IndoorHuman> {
        if !self.clear(yaw, length) {
            return None;
        }
        let yaw = (yaw + PI).rem_euclid(TAU) - PI;
        self.at(yaw, length < 1.25 && !self.clear(yaw, 1.25))
    }
    // Fit the actual stride, including the low part of the arm swing,
    // before accepting a bearing. Different bearings can reuse the local
    // joints. An old narrow pose fitting here does not imply this one fits.
    fn at(&mut self, yaw: f32, short: bool) -> Option<IndoorHuman> {
        for n in usize::from(short)..self.gait.len() {
            let base = self.gait[n].get_or_insert_with(|| {
                let (mut person, mut program) = walking_template(self.h);
                program.set_step(&person, n != 0);
                // If even the short stride is too broad, bring a free
                // hand in front of the belt before giving up on travel.
                let lane = if n == 2 {
                    poses::RestLane::Gather
                } else {
                    poses::RestLane::Beside
                };
                person.joints = program.free_joints(&person, lane);
                person.pose_program = Some(program);
                update_bounds(&mut person);
                person
            });
            base.yaw = yaw;
            if fits(self.scene, self.columns, base) {
                return self.gait[n].take();
            }
        }
        None
    }
    // Sometimes someone is going to a particular side bay. Aim for a
    // point inside the aperture and verify the whole approach, including
    // the wall thickness, open door leaf, and the far side of the threshold.
    fn doorway(&mut self, hall: &Zone, rng: &mut ChaCha8Rng) -> Option<IndoorHuman> {
        let partition = self
            .scene
            .program
            .as_ref()?
            .partitions
            .iter()
            .filter(|p| {
                hallway::front_normal(hall, p).is_some()
                    && p.door_width > 0.8
                    && p.position(p.door_center, 0.)
                        .distance_squared(self.h.position)
                        < 5.5 * 5.5
            })
            .choose(rng)?;
        let center =
            partition.door_center + rng.random_range(-0.21..0.21) * (partition.door_width - 0.68);
        let d = partition.position(center, 0.) - self.h.position;
        self.try_step((-d.x).atan2(-d.z), d.length() + 0.40)
    }
    // An approach can end just in front of a door. A walker going
    // there is already purposeful, even when an open leaf interrupts
    // the longer stride check.
    fn approaching(&self) -> bool {
        let (s, c) = self.h.yaw.sin_cos();
        let heading = Vec2::new(-s, -c);
        let p = self.h.position.xz();
        let faces = |axis: usize, center: f32, along: f32, width: f32| {
            let along_axis = 1 - axis;
            if heading[axis].abs() < 0.42 || width < 0.72 {
                return false;
            }
            let distance = (center - p[axis]) / heading[axis];
            (0.4..=4.).contains(&distance)
                && (p[along_axis] + heading[along_axis] * distance - along).abs()
                    < width * 0.5 - 0.17
                && self.clear(self.h.yaw, (distance - 0.85).max(0.65))
        };
        self.scene
            .entry_door
            .as_ref()
            .is_some_and(|d| faces(1, d.center.z, d.center.x, d.width))
            || self.scene.program.as_ref().is_some_and(|p| {
                p.partitions.iter().any(|wall| {
                    faces(
                        wall.axis,
                        wall.coordinate,
                        wall.door_center,
                        wall.door_width,
                    )
                })
            })
    }
    fn choose(&mut self, rng: &mut ChaCha8Rng) -> Option<IndoorHuman> {
        let walk = self.h.pose == HumanPoseKind::StandingWalking;
        let yaw = self.h.yaw;
        if walk && self.approaching() {
            return None;
        }
        let span = rng.random_range(1.20..1.80);
        if let Some(hall) = self.hall.filter(|_| !walk || rng.random_bool(0.63)) {
            if rng.random_bool(0.32) {
                if let Some(person) = self.doorway(hall, rng) {
                    return Some(person);
                }
            }
            let mut axis = if hallway::across(hall) == 0 {
                0.
            } else {
                PI * 0.5
            };
            if rng.random_bool(0.5) {
                axis += PI;
            }
            for heading in [axis, axis + PI] {
                let turn = rng.random_range(-0.27..0.27);
                if let Some(h) = self.try_step(heading + turn, rng.random_range(1.7..3.2)) {
                    return Some(h);
                }
            }
        }
        if self.clear(yaw, span) {
            return if walk { None } else { self.try_step(yaw, span) };
        }
        // Start near the original direction. Offset each sector continuously
        // and randomize the turn sign so a dead end has no preferred exit.
        let sign = if rng.random_bool(0.5) { 1. } else { -1. };
        let mut short = None;
        for band in 0..6 {
            for side in [sign, -sign] {
                let theta = yaw + side * (band as f32 + rng.random_range(0.14..1.02)) * PI / 6.;
                if let Some(h) = self.try_step(theta, span) {
                    return Some(h);
                }
                if walk && short.is_none() {
                    short = self.try_step(theta, 0.78);
                }
            }
        }
        if !walk || self.clear(yaw, 0.7) {
            return None;
        }
        if short.is_some() {
            return short;
        }
        self.pause()
    }
    fn pause(&self) -> Option<IndoorHuman> {
        // At a congested stop preserve the visitor and their clothes.
        // A pause is preferable to striding into a chair.
        let mut h = self.h.clone();
        h.pose = HumanPoseKind::StandingRelaxed;
        let mut p = poses::PoseProgram::sample(h.seed, h.pose);
        if let Some(earlier) = &h.pose_program {
            p.limb_proportions = earlier.limb_proportions;
        }
        h.joints = p.free_joints(&h, poses::RestLane::Beside);
        h.pose_program = Some(p);
        update_bounds(&mut h);
        fits(self.scene, self.columns, &h).then_some(h)
    }
}
