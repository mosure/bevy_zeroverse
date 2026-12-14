//! Diagnostic samples only. These metrics can overlap on unified memory.
use bevy::render::renderer::RenderDevice;
use mach2::{
    kern_return::KERN_SUCCESS,
    task::task_info,
    task_info::{task_vm_info, TASK_VM_INFO},
    traps::mach_task_self,
};
use objc2_metal::MTLDevice;
use serde_json::Value;
use std::mem::{offset_of, size_of};

pub(super) fn sample(record: &mut Value, device: &RenderDevice) {
    let mut task = task_vm_info::default();
    let mut words = (size_of::<task_vm_info>() / size_of::<i32>()) as u32;
    // SAFETY: request this process's VM information into the corresponding
    // four-byte-aligned Mach struct. The in/out count is in integer_t units.
    let status = unsafe {
        task_info(
            mach_task_self(),
            TASK_VM_INFO,
            (&raw mut task).cast(),
            &mut words,
        )
    };
    if status == KERN_SUCCESS
        && words as usize * size_of::<i32>()
            >= offset_of!(task_vm_info, phys_footprint) + size_of::<u64>()
    {
        record["resident_bytes"] = task.resident_size.into();
        record["footprint_bytes"] = task.phys_footprint.into();
    }
    // SAFETY: only read counters through the borrowed device during the
    // lifetime of the guard. Do not retain a native handle or wait for work.
    if let Some(metal) = unsafe { device.wgpu_device().as_hal::<wgpu::hal::api::Metal>() } {
        let device = metal.raw_device();
        record["metal_allocated_bytes"] = device.currentAllocatedSize().into();
        record["metal_recommended_bytes"] = device.recommendedMaxWorkingSetSize().into();
    }
}
