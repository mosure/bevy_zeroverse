//! Model inference happens after camera placement. Reserve the requested route,
//! then replace the guide with the accepted dressed animation before capture.
use super::*;
use serde::{Deserialize, Serialize};

const INTERVALS: usize = 8;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelMotionSpace {
    pub actor_id: usize,
    /// One scene-local box per eight source intervals, or one for a stationary route.
    pub bounds: Vec<(Vec3, Vec3)>,
}

impl ModelMotionSpace {
    fn new(plan: &MotionPlan, stature: f32) -> Self {
        let frames = plan.request.frames;
        // Use the requested action's reach, measured from the guided route.
        // Cameras are checked against the actual skin after inference. Adding the
        // maximum root tracking error to a fully extended arm for every walk
        // would reserve nearly the entire width of an ordinary hallway.
        let reach = plan.prompt_recipe.as_ref().map_or(1.0, |recipe| {
            recipe
                .actions
                .iter()
                .map(|a| a.clearance_radius)
                .fold(0.0_f32, f32::max)
        });
        let radius = (stature * 0.52).max(reach) + 0.15;
        let mut bounds = Vec::with_capacity((frames - 1).div_ceil(INTERVALS));
        for first in (0..frames - 1).step_by(INTERVALS) {
            let mut lo = Vec2::splat(f32::INFINITY);
            let mut hi = Vec2::splat(f32::NEG_INFINITY);
            for frame in first..=(first + INTERVALS).min(frames - 1) {
                let p = crate::human_motion::validation::expected_position(plan, frame).xz();
                lo = lo.min(p);
                hi = hi.max(p);
            }
            bounds.push((
                Vec3::new(lo.x - radius, -0.35, lo.y - radius),
                Vec3::new(hi.x + radius, stature * 1.4 + 0.2, hi.y + radius),
            ));
        }
        if bounds.iter().all(|b| b == &bounds[0]) {
            bounds.truncate(1);
        }
        Self {
            actor_id: plan.actor_id,
            bounds,
        }
    }

    #[cfg(feature = "human_motion")]
    pub(in crate::human_motion) fn include(&mut self, interval: usize, lo: Vec3, hi: Vec3) {
        let block = interval / INTERVALS;
        if let Some((min, max)) = self.bounds.get_mut(block) {
            *min = min.min(lo);
            *max = max.max(hi);
        } else {
            debug_assert_eq!(block, self.bounds.len());
            self.bounds.push((lo, hi));
        }
    }
}

pub(crate) fn reserve_model_routes(
    scene: &mut IndoorManifest,
    config: &HumanMotionConfig,
) -> Result<Vec<usize>, String> {
    // Plan against the same fitted room that the inference worker receives.
    let (plans, _) = plan(scene, config)?;
    let ids = plans.iter().map(|p| p.actor_id).collect();
    scene.model_motion_space = Some(
        plans
            .iter()
            .map(|p| {
                let person = scene
                    .humans
                    .iter()
                    .find(|h| h.id == p.actor_id)
                    .expect("planned room actor");
                ModelMotionSpace::new(p, person.stature)
            })
            .collect(),
    );
    Ok(ids)
}
