//! Pixel-level checks for calibrated depth, position and normal planes.
use bevy::prelude::*;
use serde::Serialize;
use std::borrow::Cow;

#[cfg(test)]
mod tests;

#[derive(Debug, Serialize)]
pub struct AnnotationAlignment {
    pub checked_pixels: usize,
    pub depth_position_p99_metres: f32,
    pub depth_position_max_metres: f32,
    pub reprojection_p99_pixels: f32,
    pub reprojection_max_pixels: f32,
    pub normal_length_max_error: f32,
    pub position_quantization_budget_p99_ratio: f32,
}

/// Independent check that geometric modalities and camera calibration describe
/// the same rendered frame. Position is decoded with the captured scene AABB.
pub fn validate_annotations(
    view: &crate::sample::View,
    aabb: [[f32; 3]; 2],
    width: u32,
    height: u32,
) -> Result<AnnotationAlignment, String> {
    validate_annotations_with_precision(
        view,
        aabb,
        width,
        height,
        crate::sample::AnnotationPrecision::Float16Hdr,
    )
}

// Native tightly packed render planes already contain f32 values. Borrow when
// aligned; archives and user-provided buffers may require an unaligned fallback.
// Both paths retain every channel's bits and scan all values, including misses.
fn annotation_values(bytes: &[u8], expected: usize) -> Result<Cow<'_, [f32]>, String> {
    if bytes.len() != expected || !bytes.len().is_multiple_of(4) {
        return Err("wrong annotation buffer length".into());
    }
    let values = match bytemuck::try_cast_slice::<u8, f32>(bytes) {
        Ok(values) => Cow::Borrowed(values),
        Err(_) => Cow::Owned(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_ne_bytes(*b))
                .collect(),
        ),
    };
    if values.iter().any(|v| !v.is_finite()) {
        return Err("non-finite annotation".into());
    }
    Ok(values)
}

// Only the exact historical order statistic is exported. Selection preserves
// total ordering (including signed zero) without sorting the other samples.
fn percentile99(values: &mut [f32]) -> f32 {
    let index = (values.len() as f32 * 0.99) as usize;
    *values.select_nth_unstable_by(index, f32::total_cmp).1
}

/// Check linear depth, normalized world position and encoded world normal.
/// Float32 geometry comes from a single hit and requires a shared binary
/// validity mask, including semantics and co-visibility when supplied.
/// Legacy HDR planes are rasterized independently and keep their sampled
/// intersection check.
pub fn validate_annotations_with_precision(
    view: &crate::sample::View,
    aabb: [[f32; 3]; 2],
    width: u32,
    height: u32,
    precision: crate::sample::AnnotationPrecision,
) -> Result<AnnotationAlignment, String> {
    let full_precision = precision == crate::sample::AnnotationPrecision::Float32Geometry;
    let expected_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(16))
        .ok_or("wrong annotation buffer length")?;
    let depth = annotation_values(&view.depth, expected_bytes)?;
    let position = annotation_values(&view.position, expected_bytes)?;
    let normal = annotation_values(&view.normal, expected_bytes)?;
    let semantic = (full_precision && !view.semantic.is_empty())
        .then(|| annotation_values(&view.semantic, expected_bytes))
        .transpose()?;
    let visibility = (full_precision && !view.co_visibility.is_empty())
        .then(|| annotation_values(&view.co_visibility, expected_bytes))
        .transpose()?;
    let aspect = width as f32 / height as f32;
    let calibration = match &view.calibration {
        Some(calibration) => Cow::Borrowed(calibration),
        None => Cow::Owned(crate::calibration::CameraCalibration::centered_pinhole(
            width, height, view.fovy, aspect,
        )?),
    };
    calibration.validate()?;
    if calibration.image_size != [width, height] {
        return Err("calibration/image dimensions disagree".into());
    }
    // The historical percentile grid has a two-pixel border. Small valid
    // captures cannot qualify that grid; reject them without unsigned underflow.
    // Buffer/finite/calibration checks above retain their original error order.
    if width < 5 || height < 5 {
        return Err("insufficient visible annotation pixels".into());
    }
    if !view.near.is_finite() || !view.far.is_finite() || view.near < 0. || view.far <= view.near {
        return Err("invalid camera clipping range".into());
    }
    let lo = Vec3::from_array(aabb[0]);
    let range = Vec3::from_array(aabb[1]) - lo;
    if !lo.is_finite() || !range.is_finite() || range.min_element() <= 0. {
        return Err("invalid annotation bounds".into());
    }
    let world_from_view = Mat4::from_cols_array_2d(&view.world_from_view);
    let determinant = world_from_view.determinant();
    if !world_from_view.is_finite()
        || world_from_view.row(3) != Vec4::W
        || !determinant.is_finite()
        || determinant == 0.
    {
        return Err("invalid camera transform".into());
    }
    let view_from_world = world_from_view.inverse();
    if !view_from_world.is_finite() {
        return Err("invalid camera inverse".into());
    }
    let k = calibration.k;
    let pixel_footprint = world_from_view.transform_vector3(Vec3::X / k[0][0]).abs()
        + world_from_view
            .transform_vector3(Vec3::new(-k[0][1] / (k[0][0] * k[1][1]), -1. / k[1][1], 0.))
            .abs();
    let mut errors = Vec::new();
    let mut reproject = Vec::new();
    let mut checked_pixels = 0;
    let mut depth_error_max = 0.0_f32;
    let mut reprojection_error_max = 0.0_f32;
    let mut normal_error = 0.0_f32;
    let mut quantization_ratios = Vec::new();
    // Float32 qualification checks every foreground pixel: a single thin
    // triangle can fail while both a regular grid and p99 remain excellent.
    // Keep percentile samples bounded to the historical grid; maxima are exact.
    let (start, end_margin, stride) = if full_precision { (0, 0, 1) } else { (2, 2, 3) };
    for y in (start..height - end_margin).step_by(stride) {
        for x in (start..width - end_margin).step_by(stride) {
            let index = (y as usize * width as usize + x as usize) * 4;
            // Validate before skipping misses. Otherwise a single flipped bit
            // can remove a bad foreground pixel from *all* error statistics.
            let hit = depth[index + 3];
            if full_precision {
                let label = semantic.as_ref().map(|labels| labels[index + 3]);
                // Co-visibility stores source validity in B, not A.
                let source = visibility.as_ref().map(|masks| masks[index + 2]);
                if (hit != 0. && hit != 1.)
                    || position[index + 3] != hit
                    || normal[index + 3] != hit
                    || label.is_some_and(|valid| valid != hit)
                    || source.is_some_and(|valid| valid != hit)
                {
                    return Err(format!(
                        "invalid annotation hit mask at ({x}, {y}): depth {hit}, position {}, normal {}, semantic {label:?}, co-visibility {source:?}",
                        position[index + 3], normal[index + 3]
                    ));
                }
            }
            if hit < 0.5 || position[index + 3] < 0.5 {
                continue;
            }
            let p =
                lo + Vec3::new(position[index], position[index + 1], position[index + 2]) * range;
            let v = view_from_world.transform_point3(p);
            let model_depth = calibration.depth(v.to_array());
            if !model_depth.is_finite()
                || model_depth < view.near - 1e-4
                || model_depth > view.far + 1e-4
            {
                return Err("position outside calibrated clipping domain".into());
            }
            checked_pixels += 1;
            let depth_error = (depth[index] - model_depth).abs();
            depth_error_max = depth_error_max.max(depth_error);
            let [px, py] = calibration
                .project(v.to_array())
                .ok_or("invalid reprojected point")?;
            let reprojection_error = Vec2::new(px - x as f32 - 0.5, py - y as f32 - 0.5).length();
            reprojection_error_max = reprojection_error_max.max(reprojection_error);
            let n =
                Vec3::new(normal[index], normal[index + 1], normal[index + 2]) * 2.0 - Vec3::ONE;
            normal_error = normal_error.max((n.length() - 1.0).abs());
            if full_precision
                && !(x >= 2
                    && x < width - 2
                    && y >= 2
                    && y < height - 2
                    && x % 3 == 2
                    && y % 3 == 2)
            {
                continue;
            }
            errors.push(depth_error);
            reproject.push(reprojection_error);
            let ray = Vec3::from_array(
                calibration
                    .unproject([x as f32 + 0.5, y as f32 + 0.5], 1.)
                    .ok_or("invalid calibrated ray")?,
            );
            let expected = world_from_view.transform_point3(ray * depth[index]);
            // Conservative one-ULP error bounds for two independently quantized
            // float16 render targets, propagated into world coordinates.
            let budget = if full_precision {
                range * (8.0 * f32::EPSILON)
                    + world_from_view.transform_vector3(ray).abs()
                        * (depth[index] * 8.0 * f32::EPSILON)
                    + Vec3::splat(1e-5)
                    // Rasterized vertex positions use subpixel fixed-point precision.
                    // Bound a 0.01-pixel ray-footprint separately from f32 storage ULPs.
                    + pixel_footprint * (depth[index] * 0.01)
            } else {
                range / 2048.0
                    + world_from_view.transform_vector3(ray).abs() * (depth[index] / 1024.0)
                    + Vec3::splat(0.0005)
            };
            let ratio = (p - expected).abs() / budget;
            if !budget.is_finite() || !ratio.is_finite() {
                return Err("non-finite annotation quantization".into());
            }
            quantization_ratios.push(ratio.max_element());
        }
    }
    if errors.len() < 100 {
        return Err("insufficient visible annotation pixels".into());
    }
    let report = AnnotationAlignment {
        checked_pixels,
        depth_position_p99_metres: percentile99(&mut errors),
        depth_position_max_metres: depth_error_max,
        reprojection_p99_pixels: percentile99(&mut reproject),
        reprojection_max_pixels: reprojection_error_max,
        normal_length_max_error: normal_error,
        position_quantization_budget_p99_ratio: percentile99(&mut quantization_ratios),
    };
    // The existing HDR path quantizes intermediate values to float16. Bounds
    // include the exterior, so world-position precision is centimetres here.
    if report.position_quantization_budget_p99_ratio > 1.0
        || report.normal_length_max_error > if full_precision { 2e-5 } else { 0.012 }
        || (full_precision
            && (report.depth_position_max_metres > 0.00005
                || report.reprojection_max_pixels > 0.05))
    {
        return Err(format!("annotation alignment failed: {report:?}"));
    }
    Ok(report)
}
