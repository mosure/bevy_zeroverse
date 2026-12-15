//! A requested rig observes the fixed room. Only camera fields are returned by
//! the browser worker; fitted render geometry stays in the originating process.
use super::*;

#[cfg_attr(
    any(test, target_arch = "wasm32"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub(super) struct RigRequest {
    pub count: usize,
    #[cfg_attr(
        any(test, target_arch = "wasm32"),
        serde(deserialize_with = "cameras::deserialize_archived_settings")
    )]
    pub settings: cameras::CameraSettings,
    pub aspect: f32,
}

impl RigRequest {
    pub(super) fn sample(&self, scene: &mut IndoorManifest) -> Result<(), CaptureError> {
        scene
            .resample_cameras_typed(self.count, self.settings.clone(), self.aspect)
            .map_err(|e| generated::failure(scene.seed, "camera placement", e))
    }

    pub(super) fn solve(&self, scene: &mut IndoorManifest) -> Result<f64, CaptureError> {
        self.sample(scene)?;
        let started = bevy::platform::time::Instant::now();
        validation::validate_camera_rig(scene)
            .map_err(|e| generated::failure(scene.seed, "camera validation", e.into()))?;
        Ok(started.elapsed().as_secs_f64())
    }

    pub(super) async fn place_fitted(
        self,
        scene: &mut IndoorManifest,
    ) -> Result<f64, CaptureError> {
        #[cfg(target_arch = "wasm32")]
        {
            if let Some(response) =
                browser::room_job::<browser::RigResult>("rig", &(&self, &*scene), scene.seed)
                    .await?
            {
                let (cameras, diagnostics, validation) = response?;
                scene.camera_settings = self.settings;
                scene.camera_aspect_ratio = self.aspect;
                scene.cameras = cameras;
                scene.camera_diagnostics = diagnostics;
                return Ok(validation);
            }
            super::super::cooperate().await;
        }
        self.solve(scene)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
