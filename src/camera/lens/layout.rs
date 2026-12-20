//! One sizing rule for room admission and for the final calibrated sensor.
//! Applications can change the lens between those two points.
use super::{raster, CameraCalibration, FisheyeSensor};
use bevy::prelude::*;

pub(crate) struct FaceLayout {
    pub calibration: CameraCalibration,
    pub core: u32,
    pub side: u32,
    pub face_count: usize,
}

impl FaceLayout {
    pub fn new(
        sensor: FisheyeSensor,
        size: UVec2,
        offset: Vec2,
        factor: u32,
        limit: u32,
    ) -> Result<Self, String> {
        let calibration = sensor.calibration(size.to_array(), offset.to_array())?;
        let density = raster::density(&calibration, sensor.lens);
        let requested =
            (2. * calibration.k[0][0].max(calibration.k[1][1]) * density * factor as f32).ceil();
        // Check before converting to integers. Even a single face needs
        // two guard pixels on both sides for bilinear sampling.
        if !requested.is_finite() || requested < 1. || requested > limit.saturating_sub(4) as f32 {
            return Err(format!(
                "fisheye face requires {requested} core pixels plus guard bands; device limit {limit}; reduce resolution, SSAA or lens magnification"
            ));
        }
        let core = requested as u32;
        let face_count = if sensor.lens.max_angle <= std::f32::consts::FRAC_PI_4 {
            1
        } else {
            5
        };
        // Multiple faces also need bounded overlap for screen-space effects.
        let guard = if face_count == 1 {
            2
        } else {
            core.div_ceil(32).clamp(4, 32)
        };
        let side = core
            .checked_add(2 * guard)
            .ok_or("fisheye face size overflow")?;
        if side > limit {
            return Err(format!(
                "fisheye face with overlap needs {side} pixels; device limit {limit}"
            ));
        }
        Ok(Self {
            calibration,
            core,
            side,
            face_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::lens::{Fisheye, FisheyeFit};

    #[test]
    fn actual_guard_bands_must_fit_even_when_the_logical_target_fits() {
        for (angle, faces) in [(0.6, 1), (1.55, 5)] {
            let lens = FisheyeSensor {
                lens: Fisheye {
                    coefficients: [0.; 4],
                    max_angle: angle,
                },
                fit: FisheyeFit::Diagonal,
                anisotropy: 1.,
            };
            let build = |limit| FaceLayout::new(lens, UVec2::new(128, 112), Vec2::ZERO, 2, limit);
            let plan = build(8192).unwrap();
            assert_eq!(plan.face_count, faces);
            assert!(plan.side >= plan.core + 4);
            assert!(build(plan.side - 1).is_err());
            assert_eq!(build(plan.side).unwrap().side, plan.side);
        }
    }
}
