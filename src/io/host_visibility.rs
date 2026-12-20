//! Publish completed transfer writes to the CPU before any mapping callbacks.

/// Record this in the copy encoder after the last write to each staging buffer.
/// On Vulkan a queue completion signal alone did not consistently make writes
/// visible to host reads on unified memory (GB10). We observed cache lines from
/// the previous frame inside a successful map callback. Requesting MAP_READ
/// here gives Vulkan a TRANSFER_WRITE -> HOST_READ memory dependency without
/// a CPU wait, a second queue submission or a second copy of the image.
///
/// Only host staging buffers belong here. A consumer-owned GPU target stays
/// queue ordered and must never be transitioned to a host mapping state.
pub(crate) fn after_copy<'a>(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    buffers: impl IntoIterator<Item = &'a wgpu::Buffer>,
) {
    let mut buffers = buffers.into_iter().peekable();
    if cfg!(target_arch = "wasm32")
        || buffers.peek().is_none()
        || device.adapter_info().backend != wgpu::Backend::Vulkan
    {
        return;
    }
    // wgpu-core 30.0.1 Buffer::try_map_async updates the usage tracker
    // without emitting the transfer-to-host barrier for the submitted copy.
    encoder.transition_resources(
        buffers.map(|buffer| wgpu::BufferTransition {
            buffer,
            state: wgpu::BufferUses::MAP_READ,
        }),
        std::iter::empty(),
    );
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
