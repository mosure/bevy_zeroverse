# bevy_zeroverse_burn

Full-quality procedural indoor datasets for Burn 0.22.1 and Bevy 0.20.
The GPU bridge uses published CubeCL 0.11.3 and WGPU 30.0.1, without patches.
Enable the same Burn version in the training application so tensors and runtime
devices cross the API boundary without type or allocator mismatches.

## Live captures and archive reads

Use `LiveDataset::try_new(config)` to check readback settings before starting
workers. The first request starts the background renderer. To start it earlier
and handle adapter errors before issuing work, call `dataset.initialize()?`.
This acquires one lease and leaves the first sample untouched. Keep the dataset
alive between batches. Clients with a matching configuration and asset root
can share it. Requests are serialized through response delivery.
`LiveDatasetConfig::timeout` covers queueing, draining any late reply and
waiting for the requested frame. A caller that expires in the queue sends
no request. A capture already sent can finish late and is drained before
the next request. Renderer startup has its own budget of the same duration.

```rust,no_run
use bevy_zeroverse_burn::{LiveDataset, LiveDatasetConfig};

let dataset = LiveDataset::try_new(LiveDatasetConfig {
    num_samples: 2,
    ..Default::default()
})?;
let first = dataset.next_sample()?;
let second = dataset.next_sample()?;
dataset.close()?;
# Ok::<(), anyhow::Error>(())
```

The last active client stops and joins its background renderer. Explicit
`close()` reports shutdown errors. Dropping the dataset also waits for
cleanup. A renderer supplied by a main-thread host stays under that host's
control. Use a fresh process to change the renderer configuration or restart
after a terminal controlled shutdown.

For repeated archive reads, `ChunkDataset::get_shared(index)` returns a
fallible `Arc<ZeroverseSample>`. Readers share decoded samples from a
two-chunk cache. Holding an `Arc` keeps that sample valid after eviction.
The ordinary Burn `Dataset::get` method still returns an owned sample.

## GPU training

For native JIT training, retain one `gpu::GpuLiveDataset` and construct your
model and optimizer on its `device()`. A persistent worker prepares one future
sample automatically while training runs. Scenes retain shadows, indirect
lighting, procedural materials and float32 geometric annotations.

Low-resolution RGB defaults to 2× SSAA: Auto (`ssaa_factor = 0`) applies below
1280×720 pixels, including the three-view 512×512 preset. The GPU area resolve
preserves final tensor shapes and transfer size. Numeric geometric labels remain
at the exact final pixel-center rays. Set `ssaa_factor = 1` to disable it, or
2/3/4 to force a factor. `sample.metadata.sampling` records the resolved policy.

| Backend | Feature | Three-view 512x512 preset | Transfer |
| --- | --- | --- | --- |
| WGPU | `gpu_tensor` | `GpuLiveDataset::indoor()` | One texture-to-buffer GPU copy on Bevy's existing device and queue |
| CUDA (Linux NVIDIA) | `cuda_interop` | `GpuLiveDataset::indoor_cuda()` | Vulkan external GPU memory, then one additional copy into Burn CUDA storage |

Neither path transfers image bytes through the CPU. CUDA currently fences
producer streams before returning; it is experimental, not zero-copy, and does
not guarantee a throughput improvement over WGPU. It verifies GPU UUIDs and
allocation contexts and fails on unsupported hardware instead of using a host
fallback. All dependencies are published; no patches or vendored forks are needed.

```toml
[dependencies]
bevy_zeroverse_burn = { version = "0.75", features = ["gpu_tensor"] }
```

```rust,no_run
use bevy_zeroverse_burn::gpu::GpuLiveDataset;

let mut rooms = GpuLiveDataset::indoor()?;
let training_device = rooms.device().clone();
let sample = rooms.next_sample()?;
// sample.views[0].color: Option<Tensor<3>>, float32 [height, width, 4], tonemapped linear RGBA.
// Construct model and optimizer on training_device; keep tensors on that device.
# Ok::<(), anyhow::Error>(())
```

For archive-equivalent training RGB, resolve a `CaptureSpec` with
`ColorOutput::SrgbRgbF32` and use `GpuLiveDataset::builder(spec)`. Conversion and
RGBA-to-RGB packing run on the GPU after linear SSAA. `render_modes` determines
optional outputs; RGB-only captures no longer force depth/normal annotations.
See the [configuration and process API](../../docs/gpu_process_capture.md) for
explicit-demand sessions, bounded lookahead, and supervised CUDA workers behind
`cuda_ipc` (plus `gpu_tensor_fusion` for a fused Burn consumer). Retained GPU
checks and downstream training measurements apply to their recorded source
snapshots; qualify throughput and stability on the actual training configuration
when upgrading the generator.

For CUDA, enable `cuda_interop` and replace `indoor()` with `indoor_cuda()`.
`new(config)` and `new_cuda(config)` accept explicit camera, scene and annotation
settings. `into_dataset(samples_per_epoch)` adapts either stream to Burn's
dataset interface. If the model uses Burn fusion, also enable
`gpu_tensor_fusion`. Static people do not initialize motion inference models.

For moving people in JIT training, set `GenConfig.human_motion` or
`CaptureSpec.scene.human_motion` to a policy such as
`{"engine":"procedural","fraction":0.8,"frames":160,"locomotion_fraction":0.65}`.
Use positive `indoor_human_density` and multiple playback instants. This CPU
solver works with fused WGPU and CUDA IPC capture with the ordinary worker
features. The optional `human_motion` Cargo feature selects support for
text-conditioned ARDY inference, which requires an unfused Burn WGPU backend.
See [human motion options and capture metadata](../../docs/human_motion.md).

Fisheye cameras are opt-in through `indoor_camera.lenses` in the generator
configuration. Each view exports its full calibration and versioned lens model;
mixed rigs retain per-view pinhole Z-depth or fisheye ray range. Use calibration
`ray`/`project`/`unproject` rather than a pinhole matrix for angular views. The
[lens contract](../../docs/fisheye_cameras.md) describes masks, coefficients,
co-visibility, flow and the GPU color-space conversion. Camera intrinsics stay
fixed through a trajectory. Existing pinhole configuration remains unchanged.

For dynamic indoor data, set `GenConfig.dynamic_scene = true` or pass `--dynamic-scene` to `zeroverse_gen`. Archive and GPU capture share the fast people, furnishing, lighting, screen and RGB sensor policies. The CLI selects procedural indoor rooms and disables the static O-voxel export when this preset is selected. Use multiple playback instants to capture movement. Per-camera artifact eligibility still applies.

Occupied rooms use the embedded AnnyBody reference. To use a local reference,
set `BEVY_ASSET_ROOT` to the project containing your `assets/burn_human` pair. CPU archives, filesystem
datasets, O-voxels and browser captures use the existing export APIs.

The [tensor contract and benchmarks](https://github.com/mosure/bevy_zeroverse/blob/main/docs/gpu_jit.md)
describe channel layouts, glass policy, flow, co-visibility, retained tensor
lifetimes, copy counts and measurement limitations. Check completed training
steps and input starvation when evaluating throughput; GPU capture submission
time alone does not measure completed generation or model training.

For inventory-controlled archive generation, use
`generator::run_chunk_generation_controlled(config, Arc<CaptureControl>)`.
Cumulative credits admit whole rooms; hold/cancel use interruptible waits outside
the capture mutex. Controlled waits allow dispatched CPU work and export to finish
without idle GPU preflight. The ordinary live path automatically preflights one
known successor while the consumer is busy. See the
[capture scheduling contract](../../docs/capture_admission.md) for migration,
terminal receipts, diagnostics and optional process CPU budgets.
