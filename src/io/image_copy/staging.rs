//! Resolve the ordered copy destination once per epoch. CPU captures allocate
//! only the required padded planes. GPU targets keep their own offsets and order.
use super::*;

#[derive(Default)]
pub(super) struct HostStorage(Mutex<Arc<[Buffer]>>);

impl HostStorage {
    fn acquire(&self, device: &RenderDevice, stride: usize, planes: usize) -> Arc<[Buffer]> {
        let shared = if cfg!(target_arch = "wasm32") {
            None
        } else {
            combined_buffer_size(stride, planes, device.limits().max_buffer_size)
        };
        let count = if shared.is_some() { 1 } else { planes };
        let bytes = shared.unwrap_or(stride) as u64;
        let mut buffers = self.0.lock().unwrap();
        // A new request can change modality without replacing its camera.
        // Retain one compatible bank, never a cache per possible subset.
        if buffers.len() != count || buffers[0].size() != bytes {
            *buffers = (0..count)
                .map(|_| {
                    device.create_buffer(&BufferDescriptor {
                        label: Some("zeroverse_async_readback"),
                        size: bytes,
                        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                })
                .collect();
        }
        buffers.clone()
    }

    pub(super) fn allocated_bytes(&self) -> u64 {
        self.0.lock().unwrap().iter().map(|b| b.size()).sum()
    }
}

pub(super) enum Destination {
    Host {
        buffers: Arc<[Buffer]>,
        indices: Vec<usize>,
    },
    #[cfg(not(target_arch = "wasm32"))]
    Gpu(GpuCaptureTarget),
}

impl Destination {
    pub(super) fn new(copier: &ImageCopier, device: &RenderDevice) -> Self {
        let indices = std::mem::take(&mut *copier.state.cpu_sources.lock().unwrap());
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(target) = copier.state.gpu_target.lock().unwrap().clone() {
            return Self::Gpu(target);
        }
        let planes = if indices.is_empty() {
            copier.sources.len()
        } else {
            indices.len()
        };
        let stride = copier.layout.padded_row_bytes * copier.layout.rows;
        Self::Host {
            buffers: copier.buffers.acquire(device, stride, planes),
            indices,
        }
    }

    pub(super) fn sources(&self, available: usize) -> impl Iterator<Item = usize> + '_ {
        let indices = match self {
            Self::Host { indices, .. } => indices,
            #[cfg(not(target_arch = "wasm32"))]
            Self::Gpu(target) => &target.source_indices,
        };
        let count = if indices.is_empty() {
            available
        } else {
            indices.len()
        };
        (0..count).map(|slot| indices.get(slot).copied().unwrap_or(slot))
    }

    pub(super) fn placement(&self, slot: usize, stride: u64) -> (&wgpu::Buffer, u64) {
        let offset = slot as u64 * stride;
        match self {
            Self::Host { buffers, .. } if buffers.len() == 1 => (&buffers[0], offset),
            Self::Host { buffers, .. } => (&buffers[slot], 0),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Gpu(target) => (&target.buffer, target.offset + offset),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn host_buffers(&self) -> &[Buffer] {
        match self {
            Self::Host { buffers, .. } => buffers,
            Self::Gpu(_) => &[],
        }
    }
}

/// After render-system submission, publish one packet only after every
/// selected plane has been copied out of its mapping and unmapped.
pub(super) fn map(buffers: Arc<[Buffer]>, count: usize, copier: &ImageCopier, id: u64) {
    let layout = copier.layout;
    let separate = (buffers.len() > 1).then(|| {
        debug_assert_eq!(count, buffers.len());
        Arc::new(Mutex::new((0usize, vec![Vec::<u8>::new(); count])))
    });
    for (slot, buffer) in buffers.iter().enumerate() {
        let callback_buffer = buffer.clone();
        let state = copier.state.clone();
        let separate = separate.clone();
        buffer.slice(..).map_async(MapMode::Read, move |result| {
            if let Err(error) = result {
                *state.failure.lock().unwrap() =
                    Some(format!("capture {id} GPU map failed: {error}"));
                return;
            }
            let view = match callback_buffer.slice(..).get_mapped_range() {
                Ok(view) => view,
                Err(error) => {
                    *state.failure.lock().unwrap() =
                        Some(format!("capture {id} mapped range failed: {error}"));
                    callback_buffer.unmap();
                    return;
                }
            };
            let planes = if let Some(pending) = separate {
                let data = super::super::packed_readback_rows(
                    &view,
                    layout.row_bytes,
                    layout.padded_row_bytes,
                    layout.rows,
                );
                drop(view);
                callback_buffer.unmap();
                let mut completed = pending.lock().unwrap();
                completed.1[slot] = data;
                completed.0 += 1;
                if completed.0 != count {
                    return;
                }
                std::mem::take(&mut completed.1)
            } else {
                let planes = packed_planes(
                    &view,
                    layout.row_bytes,
                    layout.padded_row_bytes,
                    layout.rows,
                    count,
                );
                drop(view);
                callback_buffer.unmap();
                planes
            };
            *state.completed.lock().unwrap() = Some(CapturedImages {
                request_id: id,
                planes,
            });
        });
    }
    // The runner can now poll the device without further render schedules.
    #[cfg(not(target_arch = "wasm32"))]
    copier.state.mapping.store(id, Ordering::Release);
}

pub(super) fn combined_buffer_size(
    plane_bytes: usize,
    planes: usize,
    device_limit: u64,
) -> Option<usize> {
    if planes < 2 || plane_bytes == 0 {
        return None;
    }
    let bytes = plane_bytes.checked_mul(planes)?;
    (u64::try_from(bytes).ok()? <= device_limit).then_some(bytes)
}

pub(super) fn packed_planes(
    mapped: &[u8],
    row_bytes: usize,
    padded_row_bytes: usize,
    rows: usize,
    planes: usize,
) -> Vec<Vec<u8>> {
    let plane_bytes = padded_row_bytes * rows;
    (0..planes)
        .map(|index| {
            let offset = index * plane_bytes;
            super::super::packed_readback_rows(
                &mapped[offset..offset + plane_bytes],
                row_bytes,
                padded_row_bytes,
                rows,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combined_staging_is_bounded_by_actual_device_buffer_limit() {
        assert_eq!(combined_buffer_size(4096, 6, 24576), Some(24576));
        assert_eq!(combined_buffer_size(4096, 6, 24575), None);
        assert_eq!(combined_buffer_size(0, 6, 24576), None);
        assert_eq!(combined_buffer_size(4096, 1, 24576), None);
        assert_eq!(combined_buffer_size(4096, 0, 24576), None);
        assert_eq!(combined_buffer_size(usize::MAX, 2, u64::MAX), None);
        // Six 4K float attachments must retain separate per-plane buffers on
        // an adapter with a 256MiB max-buffer limit rather than overallocate.
        assert_eq!(combined_buffer_size(4096 * 4096 * 16, 6, 1 << 28), None);
    }

    #[test]
    fn one_mapping_replays_ordered_original_plane_and_row_bytes() {
        for (row, pitch, rows, planes) in [
            (16, 256, 3, 6),
            (256, 256, 7, 5),
            (641 * 16, 10496, 479, 6),
            (512 * 16, 512 * 16, 512, 6),
        ] {
            let stride = pitch * rows;
            let mapped: Vec<_> = (0..stride * planes)
                .map(|i| ((i / stride * 31 + i * 17 + i / pitch) % 251) as u8)
                .collect();
            let expected: Vec<Vec<u8>> = (0..planes)
                .map(|index| {
                    // Independent literal original row-stripping loop.
                    let mut bytes = Vec::with_capacity(row * rows);
                    for y in 0..rows {
                        let offset = index * stride + y * pitch;
                        bytes.extend_from_slice(&mapped[offset..offset + row]);
                    }
                    bytes
                })
                .collect();
            assert_eq!(packed_planes(&mapped, row, pitch, rows, planes), expected);
        }
    }
}
