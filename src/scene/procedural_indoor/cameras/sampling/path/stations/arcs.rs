//! Last resort for a moving view in a confined space. Spend the remaining
//! path budget on pairs of known viewpoints, starting with the gentlest bends.
use super::*;
use crate::camera::trajectory::bezier_position;
use crate::scene::procedural_indoor::cameras::clearance::control_bounds;

impl Station {
    // The landmarks describe the opening pose. On a tight turn the actor
    // can move away from that pose before the camera reaches the other end.
    fn alignment(&self, people: &[[Vec3; 2]]) -> f32 {
        let forward = (self.aim - self.eye).normalize_or_zero();
        people
            .iter()
            .map(|[body, _]| forward.dot((*body - self.eye).normalize_or_zero()))
            .fold(-1., f32::max)
    }
}

impl Search<'_> {
    // A person behind a divider may be visible from only a few of the
    // room-wide samples. Walk locally from those openings before pairing.
    pub(super) fn refine(
        &self,
        stations: &mut VecDeque<Station>,
        people: &[[Vec3; 2]],
        rng: &mut ChaCha8Rng,
        match_lens: bool,
    ) {
        for i in 0..POINTS / 2 {
            let anchor = stations[rng.random_range(0..stations.len())];
            let unit = Vec2::from_angle(rng.random_range(0.0..std::f32::consts::TAU));
            let p = anchor.eye.xz() + unit * rng.random_range(0.02..2.2);
            let Some(eye) = self.eye(p, rng) else {
                continue;
            };
            let [body, head] = people[i % people.len()];
            for frame in 0..4 {
                let target = body.lerp(head, rng.random());
                let aim = match frame {
                    0 => anchor.aim,
                    1 => target,
                    2 => eye + (anchor.aim - anchor.eye),
                    _ => {
                        target
                            + Vec3::from_array(std::array::from_fn(|_| rng.random_range(-0.8..0.8)))
                    }
                };
                // Preserve the sight line to the occupant even if the body
                // landmark is too close to use as an interpolation target.
                let aim = if match_lens && (frame > 0 || eye.distance(aim) < 1.5) {
                    eye + (aim - eye).normalize_or_zero() * 3.6
                } else {
                    aim
                };
                if !self.coverage.clearance.view_clear(self.room, eye, aim) {
                    continue;
                }
                let mut camera = self.camera(eye, aim, rng);
                if match_lens {
                    camera.fov_degrees = anchor.fov;
                }
                if self.coverage.suitable(&camera, true) {
                    if stations.len() == HISTORY {
                        stations.pop_front();
                    }
                    stations.push_back(Station::from(&camera));
                    break;
                }
            }
        }
    }

    pub(super) fn arcs(
        &mut self,
        stations: &[Station],
        people: &[[Vec3; 2]],
        rng: &mut ChaCha8Rng,
        bend: Bend,
    ) -> Option<IndoorCamera> {
        if self.proposals >= SWEEPS {
            return None;
        }
        let (min_chord, max_chord, directions, limit) = match bend {
            Bend::Bow => (0.6, 1., 8, SWEEPS),
            // The controls advance by a third of the chord, so the lens
            // continues to travel forward even at the apex of a tight U.
            Bend::CompactBow => (0.25, 0.6, 8, SWEEPS),
            Bend::SCurve => (0.5, 1., 16, (self.proposals + SWEEPS / 2).min(SWEEPS)),
        };
        let mut pairs = Vec::new();
        for (i, a) in stations.iter().enumerate() {
            for b in &stations[i + 1..] {
                let chord = a.eye.distance(b.eye);
                // Exclude near-loops and tracks already longer than requested.
                if chord > self.distance * min_chord && chord < self.distance * max_chord {
                    pairs.push((a, b, chord));
                }
            }
        }
        if matches!(bend, Bend::CompactBow) {
            // Very short chords need a deep turn to reach the requested
            // travel. Start inside the compact range so a whole sweep budget
            // is not spent on near-reversals. Retain the archived order.
            let preferred = if self.room.generator_version >= FITTED_RECOVERY_VERSION {
                self.distance * 0.4
            } else {
                0.
            };
            pairs.sort_unstable_by(|a, b| {
                (a.2 - preferred).abs().total_cmp(&(b.2 - preferred).abs())
            });
        } else {
            pairs.sort_unstable_by(|a, b| b.2.total_cmp(&a.2));
        }
        // Also bound pairs rejected before any full trajectory check.
        for (a, b, _) in pairs.into_iter().take(SWEEPS / 2) {
            let reverse =
                matches!(bend, Bend::CompactBow) && b.alignment(people) > a.alignment(people);
            let mut camera = self.camera_at(a.eye, a.aim, a.fov);
            camera.end = b.eye;
            let mut motion = straight(a.eye, b.eye, b.aim, [0.; 2]);
            for control in self.controls(&mut camera, &mut motion, bend, directions) {
                let fits = match bend {
                    Bend::Bow => control.iter().all(|&p| {
                        let (min, max) = self.height_range(p.xz());
                        (min..=max).contains(&p.y)
                            && self.coverage.clearance.point_clear(self.room, p)
                    }),
                    // The lens never reaches either displaced handle. Test
                    // the room bounds here and the entire swept lens below.
                    Bend::SCurve | Bend::CompactBow => {
                        control_bounds(self.room, &camera, &control).is_some()
                    }
                };
                // The two stations can be in different aisles. Reject a
                // blocked midpoint or shoulder before spending a trajectory
                // trial in either direction. These are exact samples of the
                // rendered cubic, a subset of the full clearance check.
                let path = [a.eye, control[0], control[1], b.eye];
                if !fits
                    || [0.5, 0.25, 0.75].into_iter().any(|t| {
                        !self
                            .coverage
                            .clearance
                            .point_clear(self.room, bezier_position(&path, t))
                    })
                {
                    continue;
                }
                // A single lens must work for the entire track. Try both
                // directions with each station's original sampled intrinsics.
                let mut tracks = [(a, b, control), (b, a, [control[1], control[0]])];
                if reverse {
                    tracks.swap(0, 1);
                }
                for (start, end, knots) in tracks {
                    if end.eye.distance(start.aim) < 1.5 {
                        continue;
                    }
                    self.proposals += 1;
                    camera = self.camera_at(start.eye, start.aim, start.fov);
                    camera.end = end.eye;
                    motion.control = knots;
                    motion.target_end = end.aim;
                    camera.motion = Some(motion.clone());
                    if self.prepare_track(&mut camera, rng)
                        && self.coverage.suitable(&camera, !people.is_empty())
                        && self.coverage.clearance.curve_clear(self.room, &camera)
                    {
                        return Some(camera);
                    }
                    if self.proposals >= limit {
                        return None;
                    }
                }
            }
        }
        None
    }
}
