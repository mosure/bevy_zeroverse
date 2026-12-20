//! Pack homogeneous live rasters straight into writable Python storage. This
//! avoids materializing RGBA PyBytes and a PyTorch tensor per view before the
//! final stack. Mixed sensor sizes and auxiliary correspondences keep their
//! existing per-view representation.
use super::View;
use bevy_zeroverse::{calibration::CameraCalibration, sample::checked_position_hit};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyByteArray, PyDict},
};

type Plane = fn(&View) -> &[u8];

fn size(view: &View, fallback: [u32; 2]) -> PyResult<[u32; 2]> {
    match &view.calibration {
        None => Ok(fallback),
        Some(json) => serde_json::from_str::<CameraCalibration>(json)
            .map(|c| c.image_size)
            .map_err(|e| PyValueError::new_err(e.to_string())),
    }
}

/// Match sensor dimensions, not just byte counts. A landscape and a portrait
/// sensor can have the same number of pixels.
fn layout(views: &[View], fallback: [u32; 2]) -> PyResult<Option<usize>> {
    let Some(first) = views.first() else {
        return Ok(None);
    };
    let extent = size(first, fallback)?;
    for view in &views[1..] {
        if size(view, fallback)? != extent {
            return Ok(None);
        }
    }
    let pixels = (extent[0] as usize)
        .checked_mul(extent[1] as usize)
        .filter(|n| *n > 0)
        .ok_or_else(|| PyValueError::new_err("invalid live raster size"))?;
    if pixels > isize::MAX as usize / 16 / views.len() {
        return Err(PyValueError::new_err("live raster size overflow"));
    }
    Ok(Some(pixels))
}

fn pack<const N: usize>(source: &[u8], destination: &mut [u8]) {
    for (rgba, out) in source
        .as_chunks::<16>()
        .0
        .iter()
        .zip(destination.as_chunks_mut::<N>().0)
    {
        out.copy_from_slice(&rgba[..N]);
    }
}

fn pack_position(source: &[u8], destination: &mut [u8], valid: &mut [u8]) -> Option<()> {
    for ((pixel, out), hit) in source
        .as_chunks::<16>()
        .0
        .iter()
        .zip(destination.as_chunks_mut::<12>().0)
        .zip(valid)
    {
        *hit = checked_position_hit(bytemuck::cast(*pixel))?;
        out.copy_from_slice(&pixel[..12]);
    }
    Some(())
}

fn positions<'py>(
    py: Python<'py>,
    views: &[View],
    pixels: usize,
    dst: &mut [u8],
) -> PyResult<Bound<'py, PyByteArray>> {
    PyByteArray::new_with(py, pixels * views.len(), |mask| {
        py.detach(|| {
            for ((view, target), hit) in views
                .iter()
                .zip(dst.chunks_exact_mut(12 * pixels))
                .zip(mask.chunks_exact_mut(pixels))
            {
                pack_position(&view.position, target, hit)?;
            }
            Some(())
        })
        .ok_or_else(|| PyValueError::new_err("invalid position or hit alpha"))
    })
}

pub(super) fn take<'py>(
    py: Python<'py>,
    views: &mut [View],
    fallback: [u32; 2],
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(pixels) = layout(views, fallback)? else {
        return Ok(None);
    };
    let fields: [(&str, Plane, usize); 5] = [
        ("color", |v| &v.color, 12),
        ("depth", |v| &v.depth, 4),
        ("normal", |v| &v.normal, 12),
        ("semantic", |v| &v.semantic, 12),
        ("position", |v| &v.position, 12),
    ];
    let output = PyDict::new(py);
    for (name, plane, bytes) in fields {
        if views.iter().all(|v| plane(v).is_empty()) {
            continue;
        }
        if views.iter().any(|v| plane(v).len() != pixels * 16) {
            return Err(PyValueError::new_err(format!(
                "incomplete {name} camera/timestep group"
            )));
        }
        let stride = bytes * pixels;
        // The bytearrays are private until new_with returns. Release the GIL
        // during the bulk copy without exposing a borrowed renderer buffer.
        let data = PyByteArray::new_with(py, stride * views.len(), |dst| {
            if name == "position" {
                output.set_item("position_valid", positions(py, views, pixels, dst)?)?;
            } else {
                py.detach(|| {
                    for (view, target) in views.iter().zip(dst.chunks_exact_mut(stride)) {
                        if bytes == 4 {
                            pack::<4>(plane(view), target);
                        } else {
                            pack::<12>(plane(view), target);
                        }
                    }
                });
            }
            Ok(())
        })?;
        output.set_item(name, data)?;
    }
    // Only consume input after all allocations, checks and dictionary inserts
    // succeeded. Failed calls and mixed captures keep every original plane.
    for view in views {
        view.color = Vec::new();
        view.depth = Vec::new();
        view.normal = Vec::new();
        view.semantic = Vec::new();
        view.position = Vec::new();
    }
    Ok(Some(output))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_position_retains_exact_xyz_and_checks_alpha() {
        let mut source = [[-1.5_f32, 1.0, 0., 0.], [0., -0., 0., 1.]];
        let mut out = [0_u8; 24];
        let mut hit = [9; 2];
        pack_position(bytemuck::bytes_of(&source), &mut out, &mut hit).unwrap();
        assert_eq!(hit, [0, 1]);
        assert_eq!(&out[..12], &bytemuck::bytes_of(&source[0])[..12]);
        assert_eq!(&out[12..], &bytemuck::bytes_of(&source[1])[..12]);
        for invalid in [[1., 2., 3., 0.5], [0., f32::NAN, 0., 0.]] {
            source[1] = invalid;
            assert!(pack_position(bytemuck::bytes_of(&source), &mut out, &mut hit).is_none());
        }
    }
}
