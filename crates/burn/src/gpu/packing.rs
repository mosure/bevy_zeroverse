//! Tensor layout of a completed, single-allocation device-to-device room transfer.
use super::*;

pub(super) fn from_contiguous_room(
    spec: &ResolvedCaptureSpec,
    device: &Device,
    metadata: bevy_zeroverse::sample::Sample,
    extents: &[CameraExtent],
    storage: Tensor<1>,
) -> Result<GpuSample> {
    ensure!(
        extents.len() == spec.scene().num_cameras && !extents.is_empty(),
        "missing camera extents"
    );
    let words_per_step: u64 = extents.iter().map(|e| e.plane_bytes() / 4).sum();
    ensure!(
        words_per_step * spec.scene().playback_steps as u64 * spec.plan.copied.len() as u64
            == storage.dims()[0] as u64,
        "contiguous room size differs from its native planes"
    );
    let planes = spec.plan.copied.len();
    let first = extents[0];
    if extents.iter().all(|e| *e == first) {
        let storage = storage.reshape([
            spec.views * planes,
            first.height as usize,
            first.padded_width() as usize,
            4,
        ]);
        let color_batch = spec
            .plan
            .index(Plane::Color)
            .map(|plane| {
                color::convert_room(
                    storage.clone(),
                    plane,
                    first.width as usize,
                    planes,
                    spec.color_output(),
                )
            })
            .transpose()?;
        pack_sample(
            spec,
            device,
            metadata,
            (0..spec.views).map(|i| (&storage, i * planes)),
            color_batch,
        )
    } else {
        let mut start = 0;
        let tensors = (0..spec.views).map(|i| {
            let e = extents[i % extents.len()];
            let end = start + (e.plane_bytes() / 4) as usize * planes;
            let tensor = storage.clone().slice([start..end]).reshape([
                planes,
                e.height as usize,
                e.padded_width() as usize,
                4,
            ]);
            start = end;
            (tensor, 0)
        });
        pack_sample(spec, device, metadata, tensors, None)
    }
}
