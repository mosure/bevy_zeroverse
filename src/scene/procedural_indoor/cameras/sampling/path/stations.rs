//! Match views through narrow openings. A view that works at one eye
//! often gives both a good direction and a useful aim for the other end.
use super::*;
use std::collections::VecDeque;

mod arcs;

const STRAIGHT_HISTORY: usize = 48;
const HISTORY: usize = STRAIGHT_HISTORY * 2;

fn straight_limit(person: bool, fisheye: bool) -> usize {
    // Many clear straight tracks lose the occupant. Reserve trials for
    // pairing visible endpoints, especially with a wide field of view
    // where more endpoints can see the subject from different angles.
    match (person, fisheye) {
        (true, true) => SWEEPS / 2,
        (true, false) => SWEEPS * 3 / 4,
        (false, _) => SWEEPS,
    }
}

#[derive(Clone, Copy)]
struct Station {
    eye: Vec3,
    aim: Vec3,
    fov: f32,
}

impl From<&IndoorCamera> for Station {
    fn from(camera: &IndoorCamera) -> Self {
        Self {
            eye: camera.start,
            aim: camera.target,
            fov: camera.fov_degrees,
        }
    }
}

impl Search<'_> {
    pub(super) fn connect(&mut self, rng: &mut ChaCha8Rng, person: bool) -> Option<IndoorCamera> {
        let mut people = Vec::new();
        if person {
            for human in &self.room.humans {
                if human.neighbor
                    || (self.room.camera_settings.primary_room
                        && !self.room.in_primary_room(human.position, 0.))
                {
                    continue;
                }
                let transform = human.transform();
                people.push([2, 4].map(|joint| transform.transform_point(human.joints[joint])));
            }
            if people.is_empty() {
                return None;
            }
        }
        let center = self.lo + self.span * 0.5;
        let center = Vec3::new(center.x, self.room.floor_height(center) + 1., center.y);
        let mut previous = VecDeque::with_capacity(HISTORY);
        let limit = straight_limit(
            person,
            self.room
                .camera_settings
                .lens_for(self.room.seed, self.slot)
                .is_some(),
        );
        for i in 0..POINTS {
            if self.proposals >= limit {
                break;
            }
            let subject = person.then(|| people[i % people.len()]);
            let angle = rng.random_range(0.0..std::f32::consts::TAU);
            let unit = Vec2::from_angle(angle);
            // Prefer the immediate surroundings of the person. Keep one in
            // four draws room-wide for views down an aisle or past a partition.
            let p = if let Some([body, _]) = subject.filter(|_| i % 4 != 0) {
                body.xz() + unit * rng.random_range(0.5..4.7)
            } else {
                self.uniform_point(rng)
            };
            let Some(eye) = self.eye(p, rng) else {
                continue;
            };
            let random = Vec3::new(unit.x, 0., unit.y);
            // A small framing adjustment can reveal a seated person. Find a
            // viable start before spending any full path trials on this point.
            let Some(camera) = (0..if person { 4 } else { 1 }).find_map(|attempt| {
                let aim = if let Some([body, head]) = subject {
                    let target = body.lerp(head, rng.random());
                    match (i + attempt * 2) % 7 {
                        0 => frame_person(eye, target, center, 1.),
                        1 | 2 => {
                            target
                                + Vec3::new(
                                    rng.random_range(-0.42..0.42),
                                    rng.random_range(-0.34..0.34),
                                    rng.random_range(-0.42..0.42),
                                )
                        }
                        3 => body,
                        _ => target,
                    }
                } else {
                    let look = if i % 3 == 0 {
                        center - eye
                    } else {
                        random.with_y(rng.random_range(-1.25..0.55))
                    };
                    eye + look.normalize_or(Vec3::X) * (self.distance + 1.75)
                };
                if !self.coverage.clearance.view_clear(self.room, eye, aim) {
                    return None;
                }
                let camera = self.camera(eye, aim, rng);
                self.coverage.suitable(&camera, person).then_some(camera)
            }) else {
                continue;
            };

            let station = Station::from(&camera);
            if let Some(camera) = self.sweep(camera, subject, center, random, &previous, rng) {
                return Some(camera);
            }
            if previous.len() == HISTORY {
                previous.pop_front();
            }
            previous.push_back(station);
        }
        if self.proposals >= SWEEPS {
            return None;
        }
        if !person {
            return self.arcs(previous.make_contiguous(), &people, rng, Bend::Bow);
        }
        if previous.is_empty() {
            return self.off_axis(&people, Bend::SCurve);
        }
        // A narrow opening can need the same focal length at both ends.
        // Start from the same stations to reproduce the local offsets, using
        // only what remains of the original full-trajectory budget.
        let mut matching = previous.clone();
        let mut replay = rng.clone();
        self.refine(&mut previous, &people, rng, false);
        self.arcs(previous.make_contiguous(), &people, rng, Bend::Bow)
            .or_else(|| {
                if self.proposals >= SWEEPS {
                    return None;
                }
                self.refine(&mut matching, &people, &mut replay, true);
                self.arcs(matching.make_contiguous(), &people, &mut replay, Bend::Bow)
            })
            .or_else(|| {
                (self.proposals < SWEEPS)
                    .then(|| self.off_axis(&people, Bend::CompactBow))
                    .flatten()
            })
    }

    // Aiming at a person in a corner can fill the frame with bare wall.
    // Aim past their shoulder to include the rest of the room. Without any
    // previous pinhole observations use the widest permitted lens. For a
    // short chord preserve the sampled lens throughout the local search.
    fn off_axis(&mut self, people: &[[Vec3; 2]], bend: Bend) -> Option<IndoorCamera> {
        use crate::scene::procedural_indoor::layout::stream;
        let settings = &self.room.camera_settings;
        let compact = matches!(bend, Bend::CompactBow);
        let pinhole = settings.lens_for(self.room.seed, self.slot).is_none();
        let wide = settings
            .intrinsics
            .recovery(settings.intrinsics.fov_y_max_degrees);
        let mut rng = stream(self.room.seed, u64::from_le_bytes(*b"WideView"));
        let mut stations = VecDeque::with_capacity(HISTORY);
        for i in 0..POINTS / 2 {
            let [body, head] = people[i % people.len()];
            let unit = Vec2::from_angle(rng.random_range(0.0..std::f32::consts::TAU));
            let p = body.xz() + unit * rng.random_range(0.44..1.94);
            let Some(eye) = self.eye(p, &mut rng) else {
                continue;
            };
            let look = (head - eye).with_y(0.).normalize_or(Vec3::X);
            for _ in 0..4 {
                let yaw = (rng.random_range(-1.0..1.0) * 75f32).to_radians();
                let pitch = rng.random_range(-0.18..0.10);
                let direction = (Quat::from_rotation_y(yaw) * look).with_y(pitch);
                let aim = eye + direction.normalize() * 4.;
                if !self.coverage.clearance.view_clear(self.room, eye, aim) {
                    continue;
                }
                let camera = if pinhole && !compact {
                    self.camera_at(eye, aim, wide)
                } else {
                    self.camera(eye, aim, &mut rng)
                };
                if self.coverage.suitable(&camera, true) {
                    stations.push_back(Station::from(&camera));
                    break;
                }
            }
            if stations.len() == 16 {
                break;
            }
        }
        if stations.is_empty() {
            return None;
        }
        for _ in 0..2 {
            self.refine(&mut stations, people, &mut rng, pinhole || compact);
            if let Some(camera) = self.arcs(stations.make_contiguous(), people, &mut rng, bend) {
                return Some(camera);
            }
            if self.proposals >= SWEEPS {
                break;
            }
        }
        None
    }

    fn sweep(
        &mut self,
        mut camera: IndoorCamera,
        subject: Option<[Vec3; 2]>,
        center: Vec3,
        random: Vec3,
        previous: &VecDeque<Station>,
        rng: &mut ChaCha8Rng,
    ) -> Option<IndoorCamera> {
        let (start, target) = (camera.start, camera.target);
        let distance = self.distance;
        let limit = straight_limit(subject.is_some(), camera.fisheye.is_some());
        let mut try_track = |direction: Vec3, aim: Vec3| {
            let end = start + direction * distance;
            if self.proposals >= limit || !self.segment_clear(start, end) {
                return false;
            }
            self.proposals += 1;
            camera.end = end;
            camera.motion = Some(straight(start, end, aim, [0.; 2]));
            if !self.prepare_track(&mut camera, rng) {
                return false;
            }
            let [a, b] = subject.unwrap_or([target + direction * distance, center]);
            for target_end in [aim, a, b] {
                let Some(motion) = &mut camera.motion else {
                    return false;
                };
                motion.target_end = target_end;
                if self.coverage.suitable(&camera, subject.is_some())
                    && self.coverage.clearance.curve_clear(self.room, &camera)
                {
                    return true;
                }
            }
            false
        };

        // Project nearby endpoints to the requested metric distance. Always
        // check the adjusted endpoint and the entire camera trajectory again.
        // Retain the original order and size of the straight-track search.
        for other in previous
            .iter()
            .skip(previous.len().saturating_sub(STRAIGHT_HISTORY))
        {
            let delta = other.eye - start;
            if (delta.length() - distance).abs() < distance * 0.33
                && try_track(delta.normalize(), other.aim)
            {
                return Some(camera);
            }
        }
        let forward = (target - start).with_y(0.).normalize_or(Vec3::X);
        for axis in [forward, forward.cross(Vec3::Y), Vec3::X, Vec3::Z, random] {
            for sign in [-1., 1.] {
                for slope in [0., 0.3, -0.3, 0.6, -0.6] {
                    if try_track((axis * sign).with_y(slope).normalize(), target) {
                        return Some(camera);
                    }
                }
            }
        }
        None
    }
}
