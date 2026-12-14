//! Tensor layout of a completed, single-allocation device-to-device room transfer.
use super::*;

pub(super) fn from_contiguous_room(
    spec: &ResolvedCaptureSpec,
    device: &Device,
    metadata: bevy_zeroverse::sample::Sample,
    extents: &[CameraExtent],
    storage: Tensor<1>,
    outputs: Option<&OutputPlan>,
) -> Result<GpuSample> {
    ensure!(
        extents.len() == spec.scene().num_cameras && !extents.is_empty(),
        "missing camera extents"
    );
    let count = outputs.map_or(spec.views, OutputPlan::view_count);
    let extent = |k| extents[outputs.map_or(k, |p| p.dense_index(k)) % extents.len()];
    let words = (0..count).map(|i| extent(i).plane_bytes() / 4).sum::<u64>();
    ensure!(
        words * spec.plan.copied.len() as u64 == storage.dims()[0] as u64,
        "contiguous room size differs from its native planes"
    );
    let planes = spec.plan.copied.len();
    let first = extent(0);
    if (0..count).all(|i| extent(i) == first) {
        let storage = storage.reshape([
            count * planes,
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
            (0..count).map(|i| (&storage, i * planes)),
            color_batch,
            outputs,
        )
    } else {
        let mut start = 0;
        let tensors = (0..count).map(|i| {
            let e = extent(i);
            let end = start + (e.plane_bytes() / 4) as usize * planes;
            let tensor = storage.clone().slice(start..end).reshape([
                planes,
                e.height as usize,
                e.padded_width() as usize,
                4,
            ]);
            start = end;
            (tensor, 0)
        });
        pack_sample(spec, device, metadata, tensors, None, outputs)
    }
}
