//! Bounded recovery for moving cameras after ordinary placement fails.
//! Try a level dolly first, then inclined tracks and pairs of clear views.
//! If the endpoints are too close, a bowed track can cover the requested
//! distance while keeping the lens inside the same opening.
//! A required occupant must remain visible under the usual coverage policy.
use super::*;
use crate::scene::procedural_indoor::cameras::{
    coverage::Coverage, viewpoint::ViewpointProgram, CameraMotion,
};
use rand_chacha::ChaCha8Rng;

mod bend;
mod group;
mod stations;
use bend::Bend;
#[cfg(test)]
mod tests;

// Cheap point samples can miss a narrow corridor. Bound those separately
// from the more expensive full path trials shared by all recovery stages.
const POINTS: usize = 8192;
const SWEEPS: usize = 1024;
const FITTED_RECOVERY_VERSION: u32 = 557;

struct Search<'a> {
    room: &'a IndoorManifest,
    slot: usize,
    coverage: &'a Coverage,
    lo: Vec2,
    span: Vec2,
    distance: f32,
    proposals: usize,
}

impl IndoorManifest {
    pub(in crate::scene::procedural_indoor::cameras) fn recover_single_path(
        &mut self,
        rng: &mut ChaCha8Rng,
        coverage: &Coverage,
    ) -> Option<IndoorCamera> {
        let mut search = Search::new(self, coverage, 0)?;
        search.proposals = self.camera_diagnostics.recovery_path_proposals;
        let person = requires_person(self, 0);
        let camera = if person {
            search.connect(rng, true)
        } else {
            search.aisles(rng).or_else(|| search.connect(rng, false))
        };
        self.camera_diagnostics.recovery_path_proposals = search.proposals;
        camera
    }
}

impl<'a> Search<'a> {
    fn new(room: &'a IndoorManifest, coverage: &'a Coverage, slot: usize) -> Option<Self> {
        let policy = &room.camera_settings;
        let distance = policy.minimum_travel(room.seed, slot);
        if distance <= 0. || policy.handheld.is_some() || policy.ceiling_mounted(room.seed, slot) {
            return None;
        }
        let (lo, hi) = if policy.primary_room {
            room.primary_room_bounds()
        } else {
            (-room.room_size.xz() * 0.5, room.room_size.xz() * 0.5)
        };
        let span = hi - lo;
        (distance <= span.length()).then_some(Self {
            room,
            slot,
            coverage,
            lo,
            span,
            distance,
            proposals: 0,
        })
    }
    fn uniform_point(&self, rng: &mut ChaCha8Rng) -> Vec2 {
        self.lo + self.span * Vec2::new(rng.random(), rng.random())
    }

    fn height_range(&self, p: Vec2) -> (f32, f32) {
        let floor = self.room.floor_height(p);
        (
            floor + 0.78,
            self.room.eye_height_limit(p).min(floor + MAX_EYE_HEIGHT_M),
        )
    }

    fn eye(&self, p: Vec2, rng: &mut ChaCha8Rng) -> Option<Vec3> {
        let (low, high) = self.height_range(p);
        if high <= low {
            return None;
        }
        let start = Vec3::new(p.x, rng.random_range(low..high), p.y);
        self.coverage
            .clearance
            .point_clear(self.room, start)
            .then_some(start)
    }

    fn segment_clear(&self, start: Vec3, end: Vec3) -> bool {
        let (low, high) = self.height_range(end.xz());
        (low..=high).contains(&end.y) && self.coverage.clearance.path_clear(self.room, start, end)
    }

    fn aisles(&mut self, rng: &mut ChaCha8Rng) -> Option<IndoorCamera> {
        // Visit all 16 x 16 cells in a seed-dependent order. The step
        // is coprime with the number of cells.
        let viewpoint = ViewpointProgram::sample(self.room.seed);
        let phase = rng.random_range(0..256);
        let center = self.lo + self.span * 0.5;
        for step in 0..256 {
            let cell = (phase + step * 151) % 256;
            let uv = (Vec2::new((cell % 16) as f32, (cell / 16) as f32) + Vec2::splat(0.5)) / 16.;
            let p = self.lo + self.span * uv;
            let Some(height) = viewpoint.height(
                self.room.floor_height(p),
                self.room.eye_height_limit(p),
                rng,
            ) else {
                continue;
            };
            let midpoint = Vec3::new(p.x, height, p.y);
            if !self.coverage.clearance.point_clear(self.room, midpoint) {
                continue;
            }
            let direction = (center - p).normalize_or(Vec2::X);
            let look = Vec3::new(direction.x, 0., direction.y);
            for axis in [look.cross(Vec3::Y), Vec3::X, Vec3::Z, look] {
                if self.proposals >= SWEEPS {
                    return None;
                }
                let offset = axis * (self.distance * 0.5);
                let (start, end) = if rng.random_bool(0.5) {
                    (midpoint - offset, midpoint + offset)
                } else {
                    (midpoint + offset, midpoint - offset)
                };
                if !self.coverage.clearance.point_clear(self.room, start)
                    || !self.coverage.clearance.point_clear(self.room, end)
                {
                    continue;
                }
                if let Some(camera) = self.look_along(start, end, look, &viewpoint, rng) {
                    return Some(camera);
                }
            }
        }
        // Slopes often clear the top of a divider. Leave at least half
        // the budget for matching qualifying views when possible.
        for _ in 0..POINTS {
            if self.proposals >= SWEEPS / 2 {
                break;
            }
            let Some(start) = self.eye(self.uniform_point(rng), rng) else {
                continue;
            };
            let angle = rng.random_range(0.0..std::f32::consts::TAU);
            let random = Vec3::new(angle.cos(), 0., angle.sin());
            let axis = match rng.random_range(0..4) {
                0 => Vec3::X,
                1 => Vec3::Z,
                _ => random,
            };
            let along = if rng.random_bool(0.5) { axis } else { -axis };
            let end = start + self.distance * along.with_y(rng.random_range(-0.6..0.6)).normalize();
            if !self.segment_clear(start, end) {
                continue;
            }
            let look = if rng.random_bool(0.5) { along } else { random };
            if let Some(camera) = self.look_along(start, end, look, &viewpoint, rng) {
                return Some(camera);
            }
        }
        None
    }

    fn look_along(
        &mut self,
        start: Vec3,
        end: Vec3,
        look: Vec3,
        viewpoint: &ViewpointProgram,
        rng: &mut ChaCha8Rng,
    ) -> Option<IndoorCamera> {
        self.proposals += 1;
        let pitch = viewpoint
            .level_pitch(rng)
            .unwrap_or_else(|| rng.random_range(-0.24..-0.06));
        let focus = (look + Vec3::Y * pitch.tan()) * 2.6;
        let target = start + focus;
        if !self.coverage.clearance.view_clear(self.room, start, target) {
            return None;
        }
        let mut camera = self.camera(start, target, rng);
        camera.end = end;
        camera.motion = Some(straight(
            start,
            end,
            end + focus,
            self.room.camera_settings.sample_roll_drift(rng),
        ));
        (self.prepare_track(&mut camera, rng)
            && self.coverage.clearance.curve_clear(self.room, &camera)
            && self.coverage.suitable(&camera, false))
        .then_some(camera)
    }

    fn camera(&self, start: Vec3, target: Vec3, rng: &mut ChaCha8Rng) -> IndoorCamera {
        self.camera_at(
            start,
            target,
            self.room.camera_settings.intrinsics.sample(rng),
        )
    }

    fn camera_at(&self, start: Vec3, target: Vec3, fov_degrees: f32) -> IndoorCamera {
        let policy = &self.room.camera_settings;
        let mut camera = IndoorCamera {
            output_extent: None,
            roll_radians: 0.,
            ceiling_mount: None,
            fisheye: policy.lens_for(self.room.seed, self.slot),
            principal_point_offset: None,
            start,
            end: start,
            target,
            fov_degrees,
            motion: None,
        };
        policy.bind_room_slot(self.room.seed, self.slot, &mut camera);
        camera
    }

    fn prepare_track(&self, camera: &mut IndoorCamera, rng: &mut ChaCha8Rng) -> bool {
        let policy = &self.room.camera_settings;
        policy.prepare_motion(self.room.seed, self.slot, camera, rng);
        policy.accepts_motion(self.room.seed, self.slot, camera)
    }
}

fn straight(start: Vec3, end: Vec3, target_end: Vec3, roll: [f32; 2]) -> CameraMotion {
    CameraMotion {
        orientations: None,
        route: Vec::new(),
        control: [start.lerp(end, 1. / 3.), start.lerp(end, 2. / 3.)],
        target_end,
        roll,
    }
}
