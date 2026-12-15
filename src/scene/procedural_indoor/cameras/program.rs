//! Count-aware proposal ranking uses the existing geometric oracle, never an
//! image model. Scores are preferences; they cannot bypass acceptance gates.
use super::{coverage::VisibilityView, IndoorCamera, IndoorManifest};
use bevy::prelude::*;
use rand::Rng;
use std::collections::BTreeSet;

fn visible_region(scene: &IndoorManifest) -> super::super::program::region::RoomRegion<'_> {
    if scene.generator_version >= super::POLICY_FRAMING_VERSION
        && scene.program.as_ref().is_some_and(|p| p.zones.len() > 1)
    {
        scene.main_envelope_region()
    } else {
        scene.primary_region()
    }
}

pub(super) struct ViewSummary {
    origin: Vec3,
    forward: Vec3,
    cells: BTreeSet<[i32; 3]>,
}
impl ViewSummary {
    pub fn new(view: &VisibilityView, scene: &IndoorManifest) -> Self {
        let pose = view.pose;
        let region = visible_region(scene);
        let cell = ((region.max - region.min).length() / 24.).max(0.15);
        Self {
            origin: pose.translation,
            forward: pose.rotation * Vec3::NEG_Z,
            cells: view
                .surfaces()
                .filter(|p| region.contains_projection_with_tolerance(p.xz(), 1e-4))
                .map(|p| (p / cell).floor().as_ivec3().to_array())
                .collect(),
        }
    }

    pub fn score(&self, peers: &[Self], count: usize, scene: &IndoorManifest) -> f32 {
        // With no peers, distance/angle/novelty all saturated to the same score.
        // Rank anchors by the distinct interior surfaces they can see.
        if peers.is_empty() {
            return self.cells.len() as f32;
        }
        let (lo, hi) = scene.primary_room_bounds();
        let spacing = ((hi - lo).length() / (count.max(2) as f32).sqrt()).max(0.5);
        let nearest = peers
            .iter()
            .map(|p| self.origin.distance(p.origin))
            .fold(f32::INFINITY, f32::min);
        let angle = peers
            .iter()
            .map(|p| self.forward.dot(p.forward).clamp(-1., 1.).acos())
            .fold(f32::INFINITY, f32::min);
        let novel = self
            .cells
            .iter()
            .filter(|cell| peers.iter().all(|p| !p.cells.contains(*cell)))
            .count() as f32
            / self.cells.len().max(1) as f32;
        0.45 * (nearest / spacing).min(1.) + 0.25 * (angle / 0.9).min(1.) + 0.30 * novel
    }
}

/// Frame shared content at a continuously varying angular offset. A fixed
/// world-space offset alone makes distant landmarks converge at image center.
/// The anchor lens defines the scale even when a mixed rig preassigns peer lenses.
pub(super) fn framing_offset(
    reference: &IndoorCamera,
    origin: Vec3,
    variation: f32,
    sample: Vec3,
) -> Vec3 {
    let jitter = sample * Vec3::new(0.03, 0.015, 0.03);
    if variation == 0. {
        return jitter;
    }
    let sightline = reference.target - origin;
    let Some(forward) = sightline.try_normalize() else {
        return jitter;
    };
    let right = forward.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::X);
    let up = right.cross(forward);
    let half_fov = reference.fisheye.map_or_else(
        || 0.5 * reference.fov_degrees.to_radians(),
        |model| model.lens.max_angle,
    );
    let scale = variation * half_fov.min(std::f32::consts::FRAC_PI_4).tan() * sightline.length();
    jitter + scale * (0.8 * sample.x * right + 0.52 * sample.y * up)
}

/// One pool per admitted parent, dropped on a group restart. The ordered
/// first hits and their membership in the room are invariant. The distance
/// from each proposed eye is not, so filter it again before drawing an index.
#[derive(Default)]
pub(super) struct AimPool {
    surfaces: Option<Vec<Vec3>>,
    eligible: Vec<Vec3>,
}

impl AimPool {
    pub(super) fn retarget(
        &mut self,
        scene: &IndoorManifest,
        camera: &mut IndoorCamera,
        reference: &VisibilityView,
        variation: f32,
        count: usize,
        rng: &mut impl Rng,
    ) {
        if variation <= 0. {
            return;
        }
        let probability = variation * (1. - 0.65 / count.max(2) as f32);
        if !rng.random_bool(probability as f64) {
            return;
        }
        // Keep duplicate ray hits: each one contributed to the original draw.
        let points = self.surfaces.get_or_insert_with(|| {
            let region = visible_region(scene);
            reference
                .surfaces()
                .filter(|p| region.contains_projection(p.xz(), 0.))
                .collect()
        });
        self.eligible.clear();
        self.eligible.extend(
            points
                .iter()
                .copied()
                .filter(|p| p.distance(camera.start) >= 1.6),
        );
        if self.eligible.is_empty() {
            return;
        }
        let surface = self.eligible[rng.random_range(0..self.eligible.len())];
        let aim = camera.target.lerp(surface, variation);
        let delta = aim - camera.target;
        camera.target = aim;
        if let Some(motion) = &mut camera.motion {
            motion.target_end += delta;
        }
    }
}

/// Reuse the full proposal budget, with a small local window after the first
/// feasible view. Narrow rigs and explicit older policies retain first-fit cost.
pub(super) fn pool_size(variation: f32, count: usize) -> usize {
    if variation <= 0. {
        1
    } else {
        2 + usize::from(count > 4) + usize::from(count > 8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn framing_is_angular_across_subject_distances_and_finite_at_poles() {
        let mut camera = IndoorCamera {
            output_extent: None,
            start: Vec3::ZERO,
            end: Vec3::ZERO,
            target: Vec3::NEG_Z,
            fov_degrees: 70.,
            fisheye: None,
            ceiling_mount: None,
            principal_point_offset: None,
            roll_radians: 0.,
            motion: None,
        };
        let sample = Vec3::new(0.7, -0.6, 0.2);
        let offset = |camera: &IndoorCamera, variation| {
            framing_offset(camera, Vec3::ZERO, variation, sample)
        };
        let small_jitter = offset(&camera, 0.);
        let nearby = offset(&camera, 0.5) - small_jitter;
        assert!(nearby.x > 0.1 && nearby.y < -0.05 && nearby.z.abs() < 1e-6);
        camera.target *= 12.;
        assert!(((offset(&camera, 0.5) - small_jitter) / 12.).distance(nearby) < 1e-6);
        camera.fov_degrees = 28.;
        assert!((offset(&camera, 0.5) - small_jitter).length() < 12. * nearby.length());
        for target in [Vec3::Y, Vec3::NEG_Y, Vec3::ZERO] {
            camera.target = target;
            assert!(offset(&camera, 1.).is_finite());
        }
    }

    #[test]
    fn count_aware_score_rewards_spacing_angle_and_new_surfaces() {
        let mut scene =
            IndoorManifest::generate(1, super::super::super::layout::IndoorLayout::Mixed, 0.65, 0)
                .unwrap();
        scene.program = None;
        scene.room_size = Vec3::new(10., 3., 10.);
        let peers = [ViewSummary {
            origin: Vec3::ZERO,
            forward: Vec3::NEG_Z,
            cells: BTreeSet::from([[0, 0, 0]]),
        }];
        let repeat = ViewSummary {
            origin: Vec3::X * 0.1,
            forward: Vec3::NEG_Z,
            cells: BTreeSet::from([[0, 0, 0]]),
        };
        let diverse = ViewSummary {
            origin: Vec3::X * 3.,
            forward: Vec3::X,
            cells: BTreeSet::from([[4, 0, 0], [5, 1, 0]]),
        };
        assert!(diverse.score(&peers, 12, &scene) > repeat.score(&peers, 12, &scene) + 0.5);
        assert!(diverse.score(&[], 8, &scene) > repeat.score(&[], 8, &scene));
        assert_eq!(pool_size(0., 12), 1);
        assert!(pool_size(1., 12) > pool_size(1., 2));
    }
}
