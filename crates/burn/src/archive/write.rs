//! Validate both exporters before creating a staging file or allocating an
//! expanded camera bank. Keep the flags in native_camera_shape_v1 order.
use crate::dataset::ZeroverseSample;
use anyhow::{Context, Result, ensure};
use bevy_zeroverse::sample::View;
use bevy_zeroverse_capture::formats::CameraExtent;

pub(crate) fn planes(view: &View) -> [&[u8]; 8] {
    View::RASTER_MODES.map(|(_, mode)| view.raster(&mode))
}

pub(crate) struct Grid {
    pub cameras: usize,
    pub steps: usize,
    pub size: [u32; 2],
    pub mixed: bool,
}

pub(crate) fn validate(
    samples: &[ZeroverseSample],
    fallback: [u32; 2],
    export_ovoxel: bool,
) -> Result<Grid> {
    let first = samples.first().context("cannot write an empty chunk")?;
    let cameras = first.view_dim as usize;
    ensure!(
        cameras > 0 && !first.views.is_empty() && first.views.len().is_multiple_of(cameras),
        "sample views must contain complete camera/timestep groups"
    );
    let steps = first.views.len() / cameras;
    let native = crate::calibration::native_formats(samples);
    let size = if native {
        first.views[0].image_size(fallback)
    } else {
        fallback
    };
    let mask = planes(&first.views[0]).map(|data| !data.is_empty());
    let mut mixed = false;
    for sample in samples {
        ensure!(
            sample.view_dim == first.view_dim && sample.views.len() == first.views.len(),
            "every sample in a chunk must have identical camera/timestep dimensions"
        );
        if export_ovoxel && let Some(ov) = &sample.ovoxel {
            let n = ov.coords.len();
            ensure!(
                ov.dual_vertices.len() == n
                    && ov.intersected.len() == n
                    && ov.base_color.len() == n
                    && ov.semantics.len() == n,
                "O-voxel attribute counts differ from coordinates"
            );
        }
        for view in &sample.views {
            let [width, height] = view.image_size(fallback);
            CameraExtent { width, height }
                .validate()
                .map_err(anyhow::Error::msg)?;
            ensure!(
                native || size == [width, height],
                "camera dimensions differ from calibrated raster"
            );
            mixed |= size != [width, height];
            let min_bytes = width as usize * height as usize * 4;
            for (i, data) in planes(view).into_iter().enumerate() {
                let name = View::RASTER_MODES[i].0;
                ensure!(
                    data.is_empty() != mask[i],
                    "{name} must be present for every view or absent for every view"
                );
                ensure!(
                    data.is_empty()
                        || data.len() >= min_bytes && data.len().is_multiple_of(height as usize),
                    "invalid {name} plane for {width}×{height}"
                );
            }
        }
    }
    if !mixed {
        let count = samples
            .len()
            .checked_mul(first.views.len())
            .and_then(|views| views.checked_mul(size[0] as usize * size[1] as usize))
            .context("raster element count overflow")?;
        ensure!(
            count <= isize::MAX as usize / 16,
            "raster byte count overflow"
        );
    }
    Ok(Grid {
        cameras,
        steps,
        size,
        mixed,
    })
}
