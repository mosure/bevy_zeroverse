//! Check a requested camera bank before replacing a live room. The resolved
//! rig gets a second check for scene-dependent SSAA and fisheye face sizes
//! before any of its targets are allocated.
use super::{formats::CameraExtent, lens, BevyZeroverseConfig};
use crate::{
    io::image_copy::ImageCopier,
    render::ssaa,
    scene::{
        procedural_indoor::{cameras::CameraSettings, layout::IndoorManifest},
        ZeroverseSceneType,
    },
};
use bevy::prelude::*;

pub(super) fn check(
    size: UVec2,
    factor: u32,
    copies: bool,
    limits: &wgpu::Limits,
) -> Result<(), String> {
    ssaa::render_size(size, factor, limits.max_texture_dimension_2d)?;
    if copies {
        ImageCopier::validate_rgba_plane(size, limits)?;
    }
    Ok(())
}

impl BevyZeroverseConfig {
    /// Preflight the output sizes, base SSAA and padded readback attachments
    /// for one request against an adapter. Use after [Self::validate_render_config].
    /// Explicit indexed extents override the room's sampled format policy.
    /// Scene-dependent sampling and realized nonlinear lenses are checked
    /// separately when the room is ready. This cannot guarantee available VRAM.
    pub fn validate_camera_targets(
        &self,
        seed: u64,
        extents: Option<&[CameraExtent]>,
        limits: &wgpu::Limits,
    ) -> Result<(), String> {
        let indoor = self.scene_type == ZeroverseSceneType::ProceduralIndoor;
        let sampled;
        let bank = if let Some(bank) = extents {
            if !indoor || bank.len() != self.num_cameras {
                return Err("camera_extents requires one extent per indoor camera".into());
            }
            Some(bank)
        } else if indoor && self.num_cameras != 0 {
            sampled = self
                .indoor_camera
                .as_deref()
                .map(CameraSettings::parse)
                .transpose()?
                .and_then(|settings| settings.formats)
                .map(|policy| policy.resolve(seed, self.num_cameras))
                .transpose()?;
            sampled.as_deref()
        } else {
            None
        };
        let validate = |extent: CameraExtent| {
            extent.validate()?;
            check(
                UVec2::from_array(extent.size()),
                self.ssaa_factor,
                self.image_copiers,
                limits,
            )
        };
        if let Some(bank) = bank {
            for (index, &extent) in bank.iter().enumerate() {
                validate(extent).map_err(|reason| format!("camera {index}: {reason}"))?;
            }
        } else if self.num_cameras != 0 {
            validate(CameraExtent {
                width: self.width as u32,
                height: self.height as u32,
            })?;
        }
        Ok(())
    }
}

pub(crate) fn indoor(
    config: &BevyZeroverseConfig,
    scene: &IndoorManifest,
    cameras: usize,
    fallback: UVec2,
    limits: &wgpu::Limits,
) -> Result<(), String> {
    let mut factors = bevy::platform::collections::HashMap::new();
    for (index, camera) in scene.cameras.iter().take(cameras).enumerate() {
        let size = camera
            .output_extent
            .map_or(fallback, |e| UVec2::from_array(e.size()));
        let factor = *factors.entry(size).or_insert_with(|| {
            ssaa::capture_factor(size, config, Some(scene), limits.max_texture_dimension_2d)
        });
        let context = |msg| format!("seed {} camera {index}: {msg}", scene.seed);
        check(size, factor, config.image_copiers, limits).map_err(context)?;
        if let Some(sensor) = camera.fisheye {
            lens::FaceLayout::new(
                sensor,
                size,
                camera.principal_point_offset.unwrap_or_default(),
                factor,
                limits.max_texture_dimension_2d,
            )
            .map_err(context)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssaa_and_padded_readback_are_checked_for_every_override() {
        let mut config = BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::ProceduralIndoor,
            width: 128.,
            height: 96.,
            ssaa_factor: 2,
            num_cameras: 2,
            image_copiers: true,
            ..default()
        };
        let limits = wgpu::Limits {
            max_texture_dimension_2d: 256,
            max_buffer_size: 128 * 96 * 16,
            ..default()
        };
        config.validate_camera_targets(0, None, &limits).unwrap();
        let good = CameraExtent {
            width: 128,
            height: 96,
        };
        let bad = CameraExtent {
            width: 129,
            height: 1,
        };
        let message = config
            .validate_camera_targets(7, Some(&[good, bad]), &limits)
            .unwrap_err();
        assert!(
            message.contains("camera 1") && message.contains("SSAA"),
            "{message}"
        );
        config.indoor_camera =
            Some(r#"{"formats":{"mode":"fixed","width":97,"height":126}}"#.into());
        // 97 columns fit tightly, but the copy pitch requires 112.
        assert!(config
            .validate_camera_targets(7, None, &limits)
            .unwrap_err()
            .contains("camera 0"));
        config
            .validate_camera_targets(7, Some(&[good, good]), &limits)
            .unwrap();
        config.image_copiers = false;
        config.validate_camera_targets(7, None, &limits).unwrap();
        assert!(config
            .validate_camera_targets(7, Some(&[good]), &limits)
            .is_err());
    }

    #[test]
    fn per_camera_formats_override_the_global_default_in_both_directions() {
        let mut config=BevyZeroverseConfig {
            scene_type:ZeroverseSceneType::ProceduralIndoor, width:8192.,height:2048.,num_cameras:2,
            ssaa_factor:2, image_copiers:false,
            indoor_camera:Some(r#"{"formats":{"mode":"per_camera","extents":[{"width":80,"height":64},{"width":96,"height":128}]}}"#.into()),
            ..default()
        };
        let limits = wgpu::Limits {
            max_texture_dimension_2d: 256,
            ..default()
        };
        config.validate_render_config().unwrap();
        config.validate_camera_targets(12, None, &limits).unwrap();
        config.ssaa_factor = 3;
        assert!(config
            .validate_camera_targets(12, None, &limits)
            .unwrap_err()
            .contains("camera 1"));
        config.indoor_camera = None;
        assert!(config
            .validate_camera_targets(12, None, &limits)
            .unwrap_err()
            .contains("SSAA"));
    }
}
