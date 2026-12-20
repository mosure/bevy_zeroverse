//! Shared stopping point for inspecting a fitted room before asset synthesis.
use super::*;
use crate::scene::procedural_indoor::preparation::geometry::FittedRoom;
use bevy::platform::time::Instant;

/// Plan a fresh room through layout, body and object fitting, motion
/// constraints and camera placement. Uses the same inputs, worker paths and
/// typed failures as [`prepare_indoor_typed`]. No asset handles are reserved.
///
/// Inspect [`IndoorPlan::manifest`] and either drop the plan or continue with
/// [`IndoorPlan::prepare`]. A successful plan does not guarantee a rendered
/// sample. In particular, material synthesis, learned motion inference, GPU
/// readiness and pixel-based qualification are still outstanding.
pub async fn plan_indoor(
    seed: u64,
    args: &BevyZeroverseConfig,
    settings: &ZeroverseSceneSettings,
    gi: gi::IndoorGiSettings,
) -> Result<IndoorPlan, CaptureError> {
    Request::new(seed, args, settings, gi).plan().await
}

/// One fitted room and the policy used to generate it. The plan owns its
/// geometry, so keep only as many in flight as can fit in your memory budget.
#[must_use]
pub struct IndoorPlan {
    plan: generated::Plan,
    fitted: FittedRoom,
    quality: IndoorQuality,
    gi: gi::IndoorGiSettings,
    gpu_materials: bool,
    planning_seconds: f64,
}

impl Request {
    pub(super) async fn plan(self) -> Result<IndoorPlan, CaptureError> {
        #[cfg(not(target_arch = "wasm32"))]
        let seed = self.seed;
        let task = self.fit();
        #[cfg(not(target_arch = "wasm32"))]
        let task = super::super::workers::prepare(seed, task);
        task.await
    }

    async fn fit(self) -> Result<IndoorPlan, CaptureError> {
        let started = Instant::now();
        #[cfg(not(target_arch = "wasm32"))]
        let mut plan = generated::plan(&self)?;
        #[cfg(target_arch = "wasm32")]
        let mut plan = browser::plan(&self).await?;
        let scene = &mut plan.scene;
        let fitted = FittedRoom::build(scene, &plan.moving_humans).await?;
        if let Some(fast) = &scene.fast_human_motion {
            fast.acceptance(scene)
                .map_err(|e| generated::failure(self.seed, "procedural motion", e.into()))?;
        }
        if let Some(rig) = plan.late_rig.take() {
            if let Some(json) = &plan.model_motion {
                let planning = Instant::now();
                let policy = crate::human_motion::HumanMotionConfig::parse(json)?;
                plan.moving_humans =
                    crate::human_motion::planning::reserve_model_routes(scene, &policy)
                        .map_err(|e| generated::failure(self.seed, "motion planning", e.into()))?;
                plan.motion_planning_seconds += planning.elapsed().as_secs_f64();
            }
            let placement = Instant::now();
            let validation = rig.place_fitted(scene).await?;
            plan.validation_seconds += validation;
            plan.cameras_seconds += (placement.elapsed().as_secs_f64() - validation).max(0.);
        }
        Ok(IndoorPlan {
            plan,
            fitted,
            quality: self.quality,
            gi: gi::IndoorGiSettings {
                enabled: self.gi_enabled,
                gpu: self.gi_gpu,
                bake: self.gi,
            },
            gpu_materials: self.gpu_materials,
            planning_seconds: started.elapsed().as_secs_f64(),
        })
    }
}

impl IndoorPlan {
    /// Includes the fitted camera trajectories, selected roles and diagnostics.
    pub fn manifest(&self) -> &IndoorManifest {
        &self.plan.scene
    }

    /// Keep the manifest for analysis and release the fitted geometry.
    pub fn into_manifest(self) -> IndoorManifest {
        self.plan.scene
    }

    /// Elapsed wall time through fitting and camera placement.
    pub fn planning_seconds(&self) -> f64 {
        self.planning_seconds
    }

    /// Camera search time within [`Self::planning_seconds`], excluding validation.
    pub fn cameras_seconds(&self) -> f64 {
        self.plan.cameras_seconds
    }

    /// Continue with the original fitted geometry, settings and seed. As with
    /// [`prepare_indoor`], each staging store must come from the target asset
    /// store, and a renderer must complete pending GPU work before capture.
    pub async fn prepare(
        self,
        images: StagedAssets<Image>,
        materials: StagedAssets<StandardMaterial>,
        meshes: StagedAssets<Mesh>,
    ) -> Result<PreparedIndoor, CaptureError> {
        #[cfg(not(target_arch = "wasm32"))]
        let seed = self.plan.scene.seed;
        let task = self.build(images, materials, meshes);
        #[cfg(not(target_arch = "wasm32"))]
        let task = super::super::workers::prepare(seed, task);
        task.await
    }

    async fn build(
        self,
        images: StagedAssets<Image>,
        materials: StagedAssets<StandardMaterial>,
        meshes: StagedAssets<Mesh>,
    ) -> Result<PreparedIndoor, CaptureError> {
        let resumed = Instant::now();
        let plan = self.plan;
        let mut prepared = PreparedIndoor::from_fitted(
            plan.scene,
            self.fitted,
            self.quality,
            self.gi,
            plan.moving_humans,
            images,
            materials,
            meshes,
            self.gpu_materials,
        )
        .await?;
        prepared.model_motion = plan.model_motion;
        prepared.timings.layout_seconds = plan.layout_seconds;
        prepared.timings.cameras_seconds = plan.cameras_seconds;
        let wall = &mut prepared.timings.wall;
        wall.layout_seconds = plan.layout_seconds;
        wall.cameras_seconds = plan.cameras_seconds;
        wall.validation_seconds = plan.validation_seconds;
        wall.motion_planning_seconds += plan.motion_planning_seconds;
        // Do not bill the caller's inspection time to preparation.
        wall.finish(self.planning_seconds + resumed.elapsed().as_secs_f64());
        debug!(target: "bevy_zeroverse::preparation", seed = prepared.manifest.seed,
            timings = %serde_json::to_string(&prepared.timings).expect("finite preparation durations"),
            "indoor preparation complete");
        Ok(prepared)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
