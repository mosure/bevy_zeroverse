//! Configuration checks shared by Studio, native readback and GPU clients.
use super::{BevyZeroverseConfig, Deserialize, ZeroverseSceneType};
use crate::scene::procedural_indoor::{
    cameras::{CameraSettings, MAX_INDOOR_CAMERAS},
    items::distribution::ClutterSettings,
};
use bevy_zeroverse_capture::formats::CameraExtent;

impl BevyZeroverseConfig {
    /// Validate the default sensor before converting legacy floating-point
    /// dimensions to pixels. Per-camera format policies are checked separately.
    pub fn base_camera_extent(&self) -> Result<CameraExtent, String> {
        if self.width.fract() != 0. || self.height.fract() != 0. {
            return Err("camera dimensions must be finite integers".into());
        }
        let extent = CameraExtent {
            width: self.width as u32,
            height: self.height as u32,
        };
        extent.validate()?;
        Ok(extent)
    }

    /// Check shared renderer settings before claiming a process, window or device.
    pub fn validate_render_config(&self) -> Result<(), String> {
        self.validate_ovoxel()?;
        self.base_camera_extent()?;
        if !(64..=16384).contains(&self.indoor_gi_rays) {
            return Err("indoor_gi_rays must be between 64 and 16384".into());
        }
        for scale in [
            self.camera_gizmo_scale,
            self.schematic_camera_gizmo_scale,
            self.rgb_gizmos.camera_scale,
        ] {
            crate::camera::gizmo::scale::validate(scale)?;
        }
        if !self.max_camera_radius.is_finite() {
            return Err("max_camera_radius must be finite".into());
        }
        if self.playback_steps == 0 {
            return Err("playback_steps must be positive".into());
        }
        if !self.playback_speed.is_finite() || !self.yaw_speed.is_finite() {
            return Err("playback_speed and yaw_speed must be finite".into());
        }
        if let Some(view) = &self.viewer_state {
            super::view_state::ViewState::parse(view).map_err(|e| format!("viewer_state: {e}"))?;
        }
        if self.scene_type == ZeroverseSceneType::ProceduralIndoor {
            self.validate_indoor_controls()?;
        }
        crate::render::ssaa::validate_factor(self.ssaa_factor)?;
        for modes in [
            self.render_modes.as_slice(),
            std::slice::from_ref(&self.render_mode),
        ] {
            crate::render::co_visibility::validate_config(modes, self.num_cameras)?;
        }
        #[cfg(target_arch = "wasm32")]
        if self.image_copiers {
            return Err("Browser dataset readback is unavailable. Set image_copiers=false or use a native capture client.".into());
        }
        Ok(())
    }

    pub(super) fn validate_indoor_controls(&self) -> Result<(), String> {
        if self.num_cameras > MAX_INDOOR_CAMERAS {
            return Err(format!("indoor num_cameras exceeds {MAX_INDOOR_CAMERAS}"));
        }
        if !(0.0..=1.).contains(&self.indoor_density)
            || !(0.0..=1.).contains(&self.indoor_human_density)
        {
            return Err("indoor_density and indoor_human_density must be in [0,1]".into());
        }
        if let Some(camera) = &self.indoor_camera {
            let settings = CameraSettings::parse(camera)?;
            if let Some(formats) = settings.formats {
                formats.max_plane_bytes(self.num_cameras.max(1))?;
            }
        }
        if let Some(clutter) = &self.indoor_clutter {
            ClutterSettings::parse(clutter)?;
        }
        self.effective_indoor_appearance()?;
        self.effective_indoor_motion()?;
        self.effective_human_motion()?;
        Ok(())
    }

    /// Check the managed CPU readback contract before starting a renderer.
    /// Manual samplers with custom exposure times use [`Self::validate_render_config`].
    pub fn validate_readback_config(&self) -> Result<(), String> {
        self.validate_render_config()?;
        if !self.image_copiers || self.num_cameras == 0 {
            return Err("capture requires image_copiers=true and at least one camera".into());
        }
        self.validate_sample_schedule().map(|_| ())
    }

    /// Validate the generated exposure times before allocating schedule storage.
    /// Explicit metric clips supersede the legacy uniform playback step.
    pub fn validate_sample_schedule(&self) -> Result<Option<f64>, String> {
        let duration = self.temporal_clip_duration()?;
        let Some(last) = self.playback_steps.checked_sub(1) else {
            return Err("playback_steps must be positive".into());
        };
        // Each uniform index must be exactly representable on the f32 clock.
        if last > 1 << f32::MANTISSA_DIGITS {
            return Err("playback_steps exceeds the precision of the exposure clock".into());
        }
        if duration.is_none()
            && (!self.playback_step.is_finite()
                || self.playback_step < 0.
                || self.playback_step * last as f32 > 1.)
        {
            return Err("playback_step must keep all exposure times in [0,1]".into());
        }
        Ok(duration)
    }

    /// Resolve the metric clock used by the indoor manifest before admitting capture work.
    pub fn temporal_clip_duration(&self) -> Result<Option<f64>, String> {
        let Some(clip) = self.temporal_clip else {
            return Ok(None);
        };
        if self.scene_type != crate::scene::ZeroverseSceneType::ProceduralIndoor {
            return Err("temporal_clip requires procedural_indoor".into());
        }
        // Range-check the configured metric duration before rounding to the f32 exposure clock.
        #[derive(Deserialize)]
        struct Timeline {
            duration_seconds: Option<f64>,
        }
        let duration = self
            .indoor_camera
            .as_deref()
            .map(serde_json::from_str::<Timeline>)
            .transpose()
            .map_err(|err| format!("indoor_camera: {err}"))?
            .and_then(|timeline| timeline.duration_seconds)
            .ok_or("temporal_clip requires indoor_camera.duration_seconds")?;
        clip.validate(self.playback_steps, duration)?;
        Ok(Some(duration))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::query;

    #[test]
    fn shared_settings_reject_invalid_values_before_startup() {
        let config = BevyZeroverseConfig::kiosk_preset();
        config.validate_render_config().unwrap();
        for (field, value) in [
            ("width", "0"),
            ("height", "3.5"),
            ("width", "16385"),
            ("indoor_density", "1.25"),
            ("indoor_human_density", "-1"),
            ("playback_steps", "0"),
            ("num_cameras", "257"),
        ] {
            assert!(
                query::parse(config.clone(), [(field.into(), value.into())]).is_err(),
                "{field}={value}"
            );
            #[cfg(not(target_arch = "wasm32"))]
            {
                let flag = format!("--{}={value}", field.replace('_', "-"));
                assert!(
                    BevyZeroverseConfig::try_from_viewer_args(["viewer", "--kiosk", &flag])
                        .is_err(),
                    "{flag}"
                );
            }
        }
        for bad in [
            BevyZeroverseConfig {
                indoor_gi_rays: 0,
                ..config.clone()
            },
            BevyZeroverseConfig {
                width: f32::NAN,
                ..config.clone()
            },
            BevyZeroverseConfig {
                playback_speed: f32::INFINITY,
                ..config.clone()
            },
            BevyZeroverseConfig {
                indoor_camera: Some("{".into()),
                ..config.clone()
            },
            BevyZeroverseConfig {
                viewer_state: Some(r#"{"version":7}"#.into()),
                ..config
            },
        ] {
            assert!(bad.validate_render_config().is_err());
            assert!(crate::app::try_viewer_app(None, bad).is_err());
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn embedded_kiosk_inherits_all_standalone_options() {
        let preset = BevyZeroverseConfig::kiosk_preset();
        let cli = BevyZeroverseConfig::try_from_viewer_args(["viewer", "--kiosk"]).unwrap();
        assert_eq!(
            serde_json::to_value(preset).unwrap(),
            serde_json::to_value(cli).unwrap()
        );
        assert_eq!(
            BevyZeroverseConfig::try_from_viewer_args(["viewer", "--help"])
                .unwrap_err()
                .kind(),
            clap::error::ErrorKind::DisplayHelp
        );
    }

    #[test]
    fn custom_and_managed_schedules_have_distinct_requirements() {
        let mut config = BevyZeroverseConfig {
            image_copiers: true,
            num_cameras: 1,
            playback_steps: 5,
            playback_step: 0.5,
            ..Default::default()
        };
        #[cfg(not(target_arch = "wasm32"))]
        config.validate_render_config().unwrap();
        assert!(config.validate_readback_config().is_err());
        for (count, step) in [(0, 0.), (u32::MAX, 0.), (4, 0.5), (2, f32::NAN), (2, -0.5)] {
            config.playback_steps = count;
            config.playback_step = step;
            assert!(crate::sample::SamplerState::for_request(&config, None).is_err());
        }
        config.playback_steps = 5;
        config.playback_step = 0.25;
        assert!(crate::sample::SamplerState::for_request(&config, None).is_ok());
    }
}
