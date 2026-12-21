//! WebGPU writes from wasm cross the browser boundary and can stall when
//! the queue fills mid-pose. Pack a large pose once, then scatter it to the
//! existing slab slots. Small casts still use the direct queue writes.
use super::*;
use bevy::render::renderer::RenderDevice;

// At 8–10 MiB a second mapping and an extra submit cost more than the
// direct writes in the measured WebGPU rooms. The larger casts exceed
// the browser's convenient per-frame upload budget.
pub(super) const DIRECT_LIMIT: u64 = 12 * 1024 * 1024;
const STAGING_LIMIT: u64 = 24 * 1024 * 1024;

pub(super) fn upload(
    device: &RenderDevice,
    queue: &RenderQueue,
    mut targets: &[Destination<'_>],
    mut updates: &[(AssetId<Mesh>, Mesh)],
) -> Option<()> {
    debug_assert_eq!(targets.len(), updates.len());
    let mut encoder = None;
    while !targets.is_empty() {
        let (count, size) = group(targets.iter().map(|target| target.size.get()));
        let (batch, rest) = targets.split_at(count);
        let (meshes, pending) = updates.split_at(count);
        if count == 1 || size <= DIRECT_LIMIT {
            for (target, (_, mesh)) in batch.iter().zip(meshes) {
                target.write(mesh, queue)?;
            }
        } else {
            let encoder = encoder.get_or_insert_with(|| {
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("zeroverse_pose_upload"),
                })
            });
            scatter(device, encoder, batch, meshes, size)?;
        }
        targets = rest;
        updates = pending;
    }
    if let Some(encoder) = encoder {
        // Submit before allocate_and_free_meshes can migrate a growing slab.
        queue.submit([encoder.finish()]);
    }
    Some(())
}

// An oversized individual surface takes the direct path. Do not size a
// temporary mapping from unbounded, possibly user-supplied geometry.
fn group(sizes: impl Iterator<Item = u64>) -> (usize, u64) {
    let mut bytes = 0;
    let mut count = 0;
    for size in sizes {
        if count > 0 && size > STAGING_LIMIT.saturating_sub(bytes) {
            break;
        }
        count += 1;
        bytes += size;
    }
    (count, bytes)
}

fn scatter(
    device: &RenderDevice,
    encoder: &mut wgpu::CommandEncoder,
    targets: &[Destination<'_>],
    updates: &[(AssetId<Mesh>, Mesh)],
    size: u64,
) -> Option<()> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("zeroverse_pose_vertices"),
        size,
        usage: wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    let mut mapped = staging.slice(..).get_mapped_range_mut().ok()?;
    let mut start = 0;
    for (target, (_, mesh)) in targets.iter().zip(updates) {
        let end = start + target.size.get() as usize;
        vertices::pack(mesh, mapped.slice(start..end));
        start = end;
    }
    drop(mapped);
    staging.unmap();
    let mut start = 0;
    for target in targets {
        encoder.copy_buffer_to_buffer(
            &staging,
            start,
            target.buffer,
            target.offset,
            target.size.get(),
        );
        start += target.size.get();
    }
    Some(())
}

#[test]
fn staging_is_bounded_even_for_an_oversized_mesh() {
    assert_eq!(
        group([STAGING_LIMIT - 4, 4, 4].into_iter()),
        (2, STAGING_LIMIT)
    );
    assert_eq!(group([4, STAGING_LIMIT].into_iter()), (1, 4));
    assert_eq!(group([u64::MAX, 4].into_iter()), (1, u64::MAX));
}
