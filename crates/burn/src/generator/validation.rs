//! Validate the complete capture before the CPU writer can publish it.
use super::GenConfig;
use crate::chunk::decode_rgba_bytes;
use anyhow::{Context, Result, anyhow, ensure};
use bevy_zeroverse::{
    render::{RenderMode, co_visibility},
    sample::Sample,
    scene::{
        ZeroverseSceneType, procedural_indoor::validation::validate_annotations_with_precision,
    },
};
use bevy_zeroverse_capture::formats::CameraExtent;

impl GenConfig {
    pub(super) fn validate_sample(
        &self,
        sample: &Sample,
        expected_seed: Option<u64>,
    ) -> Result<()> {
        let steps = self.playback_steps as usize;
        ensure!(
            sample.view_dim as usize == self.cameras
                && self.cameras.checked_mul(steps) == Some(sample.views.len()),
            "wrong camera/timestep dimensions"
        );
        planes(sample, &self.render_modes, [self.width, self.height])?;
        if self.scene_type != ZeroverseSceneType::ProceduralIndoor {
            return Ok(());
        }
        let room = sample
            .indoor
            .as_ref()
            .context("indoor capture missing manifest")?;
        if let Some(expected) = expected_seed {
            ensure!(
                room.seed == expected,
                "unexpected seed {}, expected {expected}",
                room.seed
            );
        }
        ensure!(
            sample
                .human_instance_ids
                .iter()
                .copied()
                .eq(room.humans.iter().map(|human| human.id as i64))
                && sample.human_pose_steps.len() == steps
                && sample
                    .human_pose_steps
                    .iter()
                    .all(|step| step.len() == room.humans.len()),
            "human IDs/counts do not match manifest and trajectory steps"
        );
        if [RenderMode::Depth, RenderMode::Normal, RenderMode::Position]
            .iter()
            .all(|mode| self.render_modes.contains(mode))
        {
            for (index, view) in sample.views.iter().enumerate() {
                let [width, height] = view.image_size([self.width, self.height]);
                validate_annotations_with_precision(
                    view,
                    sample.aabb,
                    width,
                    height,
                    sample.annotation_precision,
                )
                .map_err(|error| {
                    anyhow!("view {index} failed geometric annotation alignment: {error}")
                })?;
            }
        }
        Ok(())
    }
}

fn planes(sample: &Sample, modes: &[RenderMode], fallback: [u32; 2]) -> Result<()> {
    let cameras = sample.view_dim as usize;
    ensure!(cameras > 0 && !sample.views.is_empty(), "no captured views");
    let compare = modes.contains(&RenderMode::Color) && modes.contains(&RenderMode::Position);
    for (index, view) in sample.views.iter().enumerate() {
        let [width, height] = view.image_size(fallback);
        CameraExtent { width, height }
            .validate()
            .map_err(anyhow::Error::msg)?;
        let pixels = width as usize * height as usize;
        for mode in modes {
            let buf = view.raster(mode);
            // Background-only membership masks and terminal flow can be
            // entirely zero. Their typed validators include shape and masks.
            if mode.is_flow() {
                crate::flow::validate(buf, pixels)
                    .with_context(|| format!("view {index} invalid {mode:?}"))?;
            } else if *mode == RenderMode::CoVisibility {
                co_visibility::validate_plane(buf, pixels, cameras, index % cameras)
                    .map_err(|error| anyhow!("view {index} invalid co-visibility: {error}"))?;
            } else {
                let rgba = decode_rgba_bytes(buf, width, height)
                    .with_context(|| format!("view {index} invalid {mode:?} layout"))?;
                ensure!(
                    rgba.iter().any(|v| *v != 0.) && rgba.iter().all(|v| v.is_finite()),
                    "view {index} empty or nonfinite {mode:?}"
                );
            }
        }
        ensure!(
            !compare || view.color != view.position,
            "view {index} RGB and position planes are identical"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_has_required_modes(
        sample: &Sample,
        modes: &[RenderMode],
        width: u32,
        height: u32,
    ) -> bool {
        planes(sample, modes, [width, height]).is_ok()
    }

    #[test]
    fn terminal_or_background_only_flow_is_a_complete_sample() {
        let sample = crate::dataset::ZeroverseSample {
            view_dim: 1,
            views: vec![bevy_zeroverse::sample::View {
                optical_flow: vec![0; 2 * 3 * 16],
                motion_vectors: vec![0; 2 * 3 * 16],
                ..Default::default()
            }],
            ..Default::default()
        };
        let modes = [RenderMode::OpticalFlow, RenderMode::MotionVectors];
        assert!(sample_has_required_modes(&sample, &modes, 2, 3));
    }

    #[test]
    fn every_requested_geometry_plane_rejects_nonfinite_or_truncated_values() {
        use bevy_zeroverse::sample::{Sample, View};
        let plane = |value: f32| bytemuck::cast_slice(&[value; 16]).to_vec();
        let sample = Sample {
            view_dim: 1,
            views: vec![View {
                color: plane(0.2),
                depth: plane(1.0),
                normal: plane(0.5),
                semantic: plane(0.3),
                position: plane(0.4),
                ..Default::default()
            }],
            ..Default::default()
        };
        let modes = [
            RenderMode::Color,
            RenderMode::Depth,
            RenderMode::Normal,
            RenderMode::Semantic,
            RenderMode::Position,
        ];
        assert!(sample_has_required_modes(&sample, &modes, 2, 2));
        for mode in &modes {
            for corrupt_length in [false, true] {
                let mut invalid = sample.clone();
                let view = &mut invalid.views[0];
                let bytes = match mode {
                    RenderMode::Color => &mut view.color,
                    RenderMode::Depth => &mut view.depth,
                    RenderMode::Normal => &mut view.normal,
                    RenderMode::Semantic => &mut view.semantic,
                    RenderMode::Position => &mut view.position,
                    _ => unreachable!(),
                };
                if corrupt_length {
                    bytes.pop();
                } else {
                    bytes[60..].copy_from_slice(&f32::NAN.to_ne_bytes());
                }
                assert!(
                    !sample_has_required_modes(&invalid, &modes, 2, 2),
                    "{mode:?}, truncated={corrupt_length}"
                );
            }
        }
    }

    #[test]
    fn specialized_numeric_validation_remains_strict() {
        use bevy_zeroverse::sample::{Sample, View};
        for (mode, valid, invalid) in [
            (
                RenderMode::OpticalFlow,
                [0., 0., 1., 1.],
                [0., f32::NAN, 1., 1.],
            ),
            (
                RenderMode::MotionVectors,
                [0., 0., 1., 1.],
                [0., 0., 0., 1.],
            ),
            (RenderMode::CoVisibility, [0., 0., 1., 0.], [1., 1., 1., 0.]),
        ] {
            let sample_with = |values: [f32; 4]| {
                let bytes = bytemuck::cast_slice(&values).to_vec();
                let mut view = View::default();
                match mode {
                    RenderMode::OpticalFlow => view.optical_flow = bytes,
                    RenderMode::MotionVectors => view.motion_vectors = bytes,
                    RenderMode::CoVisibility => view.co_visibility = bytes,
                    _ => unreachable!(),
                }
                Sample {
                    view_dim: 1,
                    views: vec![view],
                    ..Default::default()
                }
            };
            assert!(sample_has_required_modes(
                &sample_with(valid),
                std::slice::from_ref(&mode),
                1,
                1
            ));
            assert!(!sample_has_required_modes(
                &sample_with(invalid),
                std::slice::from_ref(&mode),
                1,
                1
            ));
        }
    }
}
