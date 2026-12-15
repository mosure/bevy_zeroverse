// Linux/glibc diagnostics distinguish allocator-retained pages from live allocations.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub fn heap_memory() -> serde_json::Value {
    #[repr(C)]
    struct MallInfo {
        arena: usize,
        ordblks: usize,
        smblks: usize,
        hblks: usize,
        hblkhd: usize,
        usmblks: usize,
        fsmblks: usize,
        uordblks: usize,
        fordblks: usize,
        keepcost: usize,
    }
    unsafe extern "C" {
        fn mallinfo2() -> MallInfo;
    }
    // SAFETY: glibc's no-argument snapshot returns this documented ten-size_t ABI.
    let m = unsafe { mallinfo2() };
    serde_json::json!({"arena_bytes":m.arena,"live_heap_bytes":m.uordblks,
        "free_heap_bytes":m.fordblks,"mapped_bytes":m.hblkhd})
}
#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
pub fn heap_memory() -> serde_json::Value {
    serde_json::Value::Null
}
