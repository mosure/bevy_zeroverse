# Capture scheduling and demand

The ordinary `LiveDataset::next_sample` path automatically prepares at most three
known consecutive successors (four is the diagnostic maximum). CPU work is shared
by a bounded preparation pool. Future assets may upload during current readback; future material/GI dispatch
still waits until all current capture copies are submitted. Current-room readiness excludes future assets.

After delivering a sample, the native headless runner can preflight one declared
successor while the consumer trains or encodes. Capture cameras remain disabled:
this prepares assets, lighting and requested motion, without rendering an extra
sample. It consumes a lookahead slot and stops at a ready room. One-shot, indexed,
interactive and browser requests do not run this idle preflight. The final sample
of an epoch has no successor budget. Capture readiness, shadows, GI, geometry and
annotation precision remain unchanged. Native indoor captures with stable shading
use an exact completed-render acknowledgement instead of redundant settling
frames. With SSAA this validates both the high-resolution source and resolved
output, their dimensions and scale, plus the scene/camera/timestep identity.
The copy path still requires the current resolve/readback epoch. Unsupported
camera effects retain the conservative settling policy.

Camera activation precedes Bevy's camera, visibility and directional-shadow
preparation. After capture scheduling, a camera may only be deactivated until
the next update. This preserves complete per-view cascades when individual
views finish their copies at different times, while still suppressing duplicate
draws during readback.

Native headless captures also suspend Bevy's independent point/spot shadow
root schedules when no extracted camera is active. Disabling a camera alone
does not suspend these retained light views: they otherwise continue dispatching
mesh preprocessing while scene preparation or readback is pending. The gate
restores the roots immediately after the camera driver, preserving their GPU
resources and full shadows for the next capture. Asset uploads, shader
preparation, material synthesis, GI, annotation and copy systems remain enabled.
Kiosk also suspends these roots when only the 2D grid is presenting the
last complete room. Mixed 3D views keep their normal lighting.
For captures qualified by the exact render fence, an unready asset/pipeline
barrier also suspends the RGB driver, geometric pass and lens/SSAA resolves for
that update. Nothing from that update could pass the existing copy barrier.
The prepared views and their ordering are retained; the next ready update draws
normally. Temporal/fallback warmup is preserved.

Application updates are not rendered frames. For stable native indoor captures,
one requested timestep normally needs one RGB render per pinhole camera, one
shared geometric-annotation pass per view, and an SSAA resolve when configured.
Depth, normal, position and semantics share the geometric pass. Co-visibility
uses those results; it does not render each camera pair separately. Fisheye RGB
uses its angular source views and resolve, so one logical camera is not one
raster view. Temporal effects outside the qualified capture path may still need
settling. `indoor_bench --gpu-timings` records actual render-pass spans separately
from application updates. The `capture/work` diagnostics count driver frames,
scheduled camera views (including fisheye source views),
`unready_camera_frames_skipped`, `idle_auxiliary_views_skipped`,
`grouped_shadow_views` and `shadow_batches`. These cumulative scheduling
counts require neither GPU timestamps nor synchronization. Annotation-only
requests still use the ordinary camera path.

### Selecting CPU outputs

Configure the camera bank with `BevyZeroverseConfig::render_modes` before
creating cameras. With native geometry attachments, a manual
`SamplerState::render_modes` can request a subset of those outputs. The
selection stays fixed for every timestep of that sample. Changing it during
a capture fails the request. Flow and co-visibility need their corresponding
camera attachments even when only one is requested.

| Requested CPU output | Planes transferred to the host |
| --- | --- |
| RGB | Color |
| Depth, position or both | World position with depth |
| Normals, semantics or both | World position with depth for the hit mask, plus normal with class ID |
| Optical flow, motion vectors or both | Forward flow |
| Co-visibility | Visibility mask |

The sampler transfers each required plane once per view. A depth and position
pair therefore costs 16 packed bytes per pixel, even though the decoded
sample exposes two RGBA32F images. GPU consumers keep their own selection.
Calling `ImageCopier::request` directly still requests every source on the
CPU path.

`indoor_bench` reports the full padded bank in `staging_bytes`, the
current host allocation in `allocated_readback_bytes` and the cumulative
unpadded transfer in `copied_bytes`. The report's `host_readback` totals
exclude warmup. Use `--rgb-only --flow --steps 2` to measure RGB and
motion without exporting geometry.

### Native shadow scheduling

The built-in headless indoor renderer records up to eight direct point or
spot shadow views together. Bevy 0.20 assigns distinct output ranges in its
direct path. Each group records Bevy's mesh preprocessing passes, then its
shadow draws in the same view order. The final group finishes before any
capture camera runs. This reduces the high-water mark of the driver's command
pools without changing shadow resolution, geometry or light count.
Indirect draws, occlusion culling, mixed auxiliary schedules and unsupported
preprocessing configurations keep the per-view schedule. Directional cascades
remain attached to their cameras.

If your application adds custom Core3d systems to auxiliary views, remove
`bevy_zeroverse::headless::BatchLocalShadows` from the main world after
constructing the app. Use `indoor_bench --individual-shadows` to compare the
two schedules under the same direct-draw policy. `--indirect-draws` also
changes visibility processing.

### Image and geometry ownership

Indoor render jobs move completed immutable maps into the render world
after CPU preparation. To keep their CPU texels, insert
`scene::procedural_indoor::preparation::IndoorImagePolicy::KeepCpuCopy`
before the first update or run `indoor_bench --keep-cpu-images`. The standalone
`prepare_indoor` API always returns its CPU images. On supported NVIDIA Vulkan
Linux builds, headless capture can pack compatible maps into array layers,
each with its original 2D sampling view. Camera targets remain independent.

`ImageResidency::snapshot` reports installed CPU pixel bytes and the subset
owned by future rooms. Worker allocations and GPU transfers are outside that
count. The benchmark also records `ground_truth.geometry_capacity_bytes`
for CPU vertex and index storage. Compare with `geometry_bytes` for the live
scene and `geometry_uploaded_bytes` for cumulative traffic. Regeneration
reuses this storage across rooms, including after a dense room.

On Vulkan, the copy encoder makes transfer writes visible to host reads
before a mapping callback can consume a recycled buffer. The renderer
groups the staging buffers of all requested cameras into one memory
barrier. This includes both packed and separate attachment mappings.
Consumer-owned GPU targets remain on the GPU. The same visibility rule
protects HDR screenshots, prepasses and O-voxel metadata and samples.

The Vulkan regression fills three attachments for each of three cameras
with unique frame markers and checks every component on the first read
inside the callback. Run a longer check on the target adapter with

```sh
ZEROVERSE_READBACK_TEST_ROUNDS=16384 cargo test --locked --lib \
  recycled_async_maps_have_only_the_current_epoch -- --ignored --nocapture
```

GPU material baking records one recipe per command encoder and submits the
finished buffers in recipe order. The shared scratch workspace, every PBR map
and every mip level are preserved. This bounds the size of each native command
pool's retained workload; it adds no GPU wait or CPU image readback.
When all cameras use direct drawing, point/spot shadows also use direct drawing
with GPU mesh preprocessing. They retain the complete shadow geometry and do
not consume culling bounds left over from a previous scene or draw mode.
GPU irradiance probes enter the lighting scene only after their bake is encoded
and their parent room has passed transform propagation. Capture readiness also
waits for that publication; no extra device fence or probe readback is required.

## RGB artifact eligibility for each room

A capture request identifies a room seed and its position in the caller's sequence. Its optional
`rgb_artifact_eligible_cameras_by_timestep` field lists zero-based logical camera indices at each
captured instant. Omit it to permit all cameras. An empty row guarantees clean RGB for that instant.
Rows may be in any camera order. Each request must have exactly one row per timestep and each index
must be in range and unique within its row.

```json
{
  "sequence": 0,
  "seed": 70,
  "rgb_artifact_eligible_cameras_by_timestep": [[0, 2, 5, 7], [1, 3, 4, 6], [0, 1, 6, 7]]
}
```

The renderer samples the existing `indoor_appearance.sensor` policy once per room and logical camera.
An eligible camera receives its sampled profile when one is present. Changing rows preserves that
camera's optics and noise stream. For example, at probability 0.65, camera 0 above has one 65%
chance of receiving optics on both instants 0 and 2, and is clean on instant 1. The optional archive
`rgb_sensor` stage also respects eligibility and records its own operations.

Use `bevy_zeroverse_capture::request::CaptureRequest` with `LiveDataset::capture_request`,
`GpuCaptureSession::try_submit`, or `CudaCaptureReceiver::try_admit`. The existing Burn admission
module re-exports the same type. `CaptureRequest::new(sequence, seed)` uses the default eligibility.
For archive jobs, set `GenConfig::capture_requests` or supply `zeroverse_gen --capture-requests
requests.json`, where the file is an array indexed by global sample number. Specify the number of
rooms with `--samples`. Seeds may repeat with different assignments. The Python extension accepts
the field as a keyword argument to `next`.

In returned and archived samples, `indoor_render_metadata.rgb_artifacts` records the canonical request,
resolved eligibility, the cameras processed by the optics and archive stages, and their union in
`applied_cameras_by_timestep`. Every row uses the logical order of `Sample::views` within its
timestep. Explicit masks have a SHA-256 in the room metadata, and CLI resume verifies the full
request list against `generation_config.json`. CUDA workers advertise eligibility before admission.

## Selecting RGB cameras for a GPU clip

With `bevy_zeroverse_burn` 0.77 or later, set `output_cameras_by_timestep` on the room request
passed to `GpuCaptureSession::try_submit` or `CudaCaptureReceiver::try_admit`.
The caller chooses the IDs before dispatch. A single request, credit and terminal
outcome cover the entire clip. There are no decisions during playback.

```rust
use bevy_zeroverse_burn::generator::admission::CaptureRequest;

let mut request = CaptureRequest::new(53_770_003, 903_770_003);
let a = vec![0, 1, 2, 3, 4, 6];
let b = vec![0, 3];
request.output_cameras_by_timestep = Some(
    (0..8).map(|t| if t % 3 == 0 { a.clone() } else { b.clone() }).collect()
);
request.rgb_artifact_eligible_cameras_by_timestep =
    Some(vec![vec![1, 2, 4, 6, 7, 8, 10, 12]; 8]);
```

Use `Some(vec![a; 8])` for a fixed subset. Every timestep needs a nonempty
row of unique logical IDs in range. The bridge sorts each row. Omission and
an explicit full bank are equivalent. A subset requires RGB alone and a worker
that advertises support. CPU archives and additional attachments reject it.
When updating a Rust struct literal, initialize the new field to `None` or
use `CaptureRequest::new`.

The rig still has 16 members at every instant. All participate in placement,
clearance and overlap checks, and can cause a rejection. Exact camera extents
and artifact eligibility always address the entire rig. Only selected views
draw their physical cameras and lens faces, resolve and copy RGB. Full scene
preparation, visibility, lighting and target capacity can still cost as much as
for the full bank. Camera counts alone do not predict elapsed time.

`GpuSample.metadata.views` retains all 128 calibrations, poses and clocks.
`GpuSample.views` holds 28 device images in ascending timestep and camera
order. For each emitted `v`, look up
`sample.metadata.views[v.timestep * sample.metadata.view_dim as usize + v.camera]`.
The view's color tensor has the camera's native height and width. Only stack
views with compatible shapes. The canonical rows and their SHA-256 are in
`indoor_render_metadata.output_cameras_by_timestep` and `output_cameras_sha256`
for a subset. The artifact receipt retains full eligibility and lists only
emitted cameras under applied operations.

Plan with the same complete request used for dispatch. Speculation can share
room assets across assignments. It never pre-renders a different selection.
The receiver checks the schedule and all plane identities and byte ranges
against the pending request before copying. A timeout leaves that request
pending. Receive its outcome before reusing the lane.

## Demand-controlled archives

`bevy_zeroverse_burn::generator::run_chunk_generation_controlled(config, control)`
uses the canonical validator, sensor processing, atomic writer and one-writer
rendezvous. `CaptureControl` starts with zero credits. Credits count physical rooms,
including all requested views, timesteps and modalities; they are cumulative
within this run, independent of `sample_offset`. Requests/events identify the
absolute attempted capture index and exact seed.

```rust,no_run
use std::sync::Arc;
use bevy_zeroverse_burn::generator::{GenConfig, run_chunk_generation_controlled};
use bevy_zeroverse_burn::generator::admission::{CaptureControl, CaptureEvent};

let mut config = GenConfig::indoor("out/rooms", 128);
config.seed = Some(4700);
config.chunk_size = 1; // one credit -> one atomically published room
let control = Arc::new(CaptureControl::with_observer(|event: CaptureEvent| {
    // Forward to a short, nonblocking metrics/ledger handler.
}));
// Retain a clone in the consumer's inventory controller.
control.grant_through(4);
run_chunk_generation_controlled(config, control)?;
# Ok::<(), anyhow::Error>(())
```

The consumer calls `grant_through(total)`, `hold(true/false)` and `cancel()` from
another thread. `snapshot()` reports credits, admissions, terminal completions and
the waiting request. Stage events distinguish waiting, capturing (including
readiness/render/readback) and exporting. Completion events identify published,
rejected, failed and cancelled requests, with demand-wait, capture and export durations.
One control belongs to one run; controlled generation requires explicit indoor
seeds, one worker and one room per output transaction. The default stops on an
invalid room. Optional bounded rejection recovery is described below; it never
recycles seeds or publishes a rejected scene.
Keep that run open across inventory waves with credits/hold. Completing or
cancelling it stops the process-owned live renderer; subsequent capture fails
immediately rather than waiting on a dead renderer. A new run requires a fresh
process. Do not share a controlled run with unrelated live capture consumers.

Waiting uses a condition variable outside the capture transaction mutex. It has
no capture deadline. Already dispatched CPU jobs and the archive writer continue;
**idle app updates, future uploads and future GI dispatch are disabled**. Work
already submitted during an admitted capture can finish. Existing speculative
residency is bounded to one complete future asset set plus a second probe, under
the 256 MiB staging cap. This mode does not increase the lookahead depth or transfer
Bevy-owned handles between processes.

Cancellation immediately wakes a waiting request. An admitted transaction cannot
be revoked: it completes under the ordinary capture watchdog and is exported
before shutdown. Writer failure wakes blocked admission; all scoped writer jobs
are joined, and the controlled background renderer is stopped/joined. Each
requested room has exactly one terminal event. A failed transaction that cannot
publish receives a failed completion; previously published archives remain valid.
Observers must not block or panic. Inventory policy, credits, stdin/network
protocols, memory targets and training scheduling belong to the consumer.

## Explicit scene rejection recovery

`CaptureControl::with_rejection_policy(RejectionPolicy::Continue { kinds,
max_total, max_consecutive })` opts into bounded recovery. Both positive limits
and the allowed typed categories are required. `Abort` remains the default.
For example, allow only camera-search exhaustion with at most 16 rejected attempts
in the run and at most two consecutively:

```rust,no_run
use bevy_zeroverse::sample::failure::SceneRejectionKind;
use bevy_zeroverse_burn::generator::admission::{CaptureControl, RejectionPolicy};
let control = CaptureControl::new().with_rejection_policy(RejectionPolicy::Continue {
    kinds: vec![SceneRejectionKind::CameraPlacement],
    max_total: 16,
    max_consecutive: 2,
})?;
# Ok::<(), anyhow::Error>(())
```

Supported categories are missing required program equipment, insufficient usable
program capacity, generated placement-clearance conflicts, and exhausted camera
placement search under valid constraints.
`MissingProgramAnchor` includes a kitchen whose bounded service-run search could
not admit its required equipment. Every manifest integrity check runs before
that decision; partial or malformed kitchen assemblies remain fatal errors.
`PlacementClearance` includes finite ceiling-installation overlaps or headroom
conflicts and ceiling fans whose mount or swept rotor clearance fails after
construction. Every ceiling module's numeric parameters and detail profile are
checked before placement, and the remaining manifest integrity checks run before
returning a recoverable rejection. Invalid dimensions, nonfinite transforms,
malformed identities/supports and incompatible generator provenance remain fatal.
Fan admission reserves the maximum possible area-rug thickness, preserving its
2.1 m headroom. Later rugs must also preserve the installed ceiling modules'
2.35 m headroom; infeasible proposals are retried within the existing bounded rug
sampler. Fixtures are retained and the final validator keeps the same limits.
Replay requires the recorded generator identity, not just the seed. Recovery
remains opt-in and uses the existing retirement protocol and rejection limits.
Mixed ceiling/room camera search separates optical visibility from physical
clearance. Ceiling installation triangles participate in visibility; conservative
installation reservations still protect mounting bodies and rail sweeps. The
bounded search retains alternative prefixes and varies placement order without
changing assigned camera indices, lenses, mount roles or motion requirements.
Group spread is checked on the complete rig; pairwise distance and motion checks
also apply during search. `camera_diagnostics.prefix_backtracks` records reuse of
an alternate prefix. Exhausted searches remain typed `CameraPlacement` rejections;
no incomplete camera set is published and no constraints are silently relaxed.

Configuration, manifest integrity, device, shader, readback, annotation, archive,
and unclassified failures remain fatal. No error-text matching is used.

The runner acknowledges recovery only after retiring the failed scene, cancelling
its owned preparation/staging state, dropping old capture attachments and queuing
the next exact seed. It retains the renderer/device and monotonically increasing
readback epochs. Retirement performs no rendering, speculative upload or GPU wait.
The next admitted capture must pass all ordinary geometry, readiness and annotation
checks. Controlled idle waits remain CPU-only.

Each rejected attempt emits `CaptureOutcome::Rejected { rejection, continued }`
with its original seed, category and reason. Rejections beyond either limit, or of
an unlisted kind, stop the run; their terminal receipt still records the rejection.
Cancellation after retirement returns without admitting another scene. A rejection
returns its unpublished reservation: `AdmissionSnapshot::returned` grows, grants
remain cumulative, and admission compares `admitted - returned` with `credits`.
Previously submitted exports complete before a rejection receipt is delivered;
normal successful capture/export overlap is preserved.

`CaptureRequest::sequence` is the attempted capture index. `Completed.publication`
contains the actual closed archive/directory path and compact output index only
after successful publication. A rejected attempt has no publication. Consumers
must use these explicit fields rather than assuming capture indices equal archive
indices. `samples` limits attempted seeds, so an explicitly recovering finite run
can export fewer rooms; zero remains an unbounded stream. For resumption after
rejection, the consumer's seed ledger supplies the next `sample_offset` separately
from the next `chunk_offset`. Archive counting alone cannot recover skipped seed
history. These semantics do not change ordinary fail-fast CLI generation.

## Diagnostics and CPU budgets

`LiveDataset::next_sample_with_telemetry()` returns a sample and optional
`CaptureTelemetry` under the same transaction lock. It contains the room seed,
`PreparationTimings`, cumulative prefetch hit/ready/staged/discarded counters,
idle-preflight counters and readback byte/count totals. The controlled generator
attaches these diagnostics to its terminal event. They are not serialized into
deterministic sample identity and do not synchronize the GPU.

`PreparationTimings.wall` partitions elapsed CPU preparation time, including
queueing. Parallel branch/job sums are overlapping service durations, not total
elapsed time or CPU core time. Capture time includes readiness and readback;
export time covers encoding and atomic output, excluding admission waits.

Applications running several renderer processes may call native
`preparation::configure_preparation_threads(threads)` before the first indoor job.
The validated range is 1–64; the safe default is `min(available_parallelism, 4)`.
Changing an initialized process pool fails. Browser preparation remains cooperative.
`indoor_bench --preparation-threads N --gpu-timings` supports bounded diagnostic
comparisons. GPU timestamps require adapter support; asynchronous diagnostic
windows can overlap and arrive late. Material synthesis, GI, rendering, SSAA
resolve and readback spans are observations, not an additive per-room partition.
Ordinary capture adds no diagnostic timestamp query or CPU wait.

`cargo run -p bevy_zeroverse_burn --example capture_pipeline -- --help` exposes a
qualification harness for ordinary, controlled and live-consumer paths. Compare
identical seeds/settings at 256 and 512, including RGB-only and multi-step labels.
A generator-only speedup is not proof of improved concurrent training throughput;
measure trainer updates, input stalls, memory and energy with the actual consumer.

### Qualifying continuous capture

Use the same executable, seed range, settings and allocator for matched trials.
Choose an unused directory for each trial. This example runs the Linux glibc
host-memory protocol with three cameras per room.

```sh
run=out/continuous-400
cargo run --locked --release --example indoor_bench -- \
  --output "$run" --asset-root "$PWD/assets" --seed 400 \
  --scenes 4096 --warmup-scenes 512 --width 320 --height 240 \
  --cameras 3 --ssaa-factor 1 --validate-all --save-on-error
python scripts/indoor_bench_report.py "$run" --output "$run/analysis"
python scripts/qualify_indoor_stability.py "$run" --require-annotations \
  --output "$run/protocol.json"
```

Every room checks the seed, dimensions, calibration and requested plane
sizes. By default the benchmark checks geometric alignment every 16 rooms.
`--validate-all` and `--save-samples` check every annotated view, including
warmup. Each camera uses its own native extent at each timestep. The report
counts the checked views and pixels and records the worst measured depth,
reprojection and normal errors. `--require-annotations` requires this evidence
for every view. RGB-only runs and old logs without the per-view records
cannot pass that gate. These checks do not assess the appearance of RGB.

Float32 geometry validation requires a finite, invertible camera pose, a
valid clipping interval and finite ordered scene bounds. It compares every
pixel's binary hit flag across depth, position, normal and any supplied
semantic and co-visibility planes, including the image border and background.
A mismatch reports the pixel and flags before misses are excluded from
geometric error statistics. Legacy HDR passes retain their sampled check
on pixels visible in both depth and position.

On a failed sample check, `--save-on-error` saves the manifest, calibration
and raw planes together in `failed_<index>_seed_<seed>` before returning an
error. A failure to obtain a sample has no pixels to save. For repeated
`--fixed-scene --save-samples` captures, subsequent directories carry a
capture index to preserve earlier frames.

The qualifier checks complete capture counts, constant staging, live heap
and RSS budgets, early and late windows, the last 2,048 rooms' growth and
retained renderer resources. It exits unsuccessfully when a gate fails.
GPU memory qualification also requires timestamped per-process telemetry
and a protocol requiring GPU evidence. Treat unsupported counters as
unavailable. Interpret results within the measured device and workload.

For consumer throughput use `stream_views_per_second`. It includes validation,
telemetry, drops and any requested sample writes. The older
`views_per_second` divides by capture time alone. Compare output bytes in a
separate shorter `--save-samples` replay, including the last few rooms after
a dense scene. Check process exit as well as the final summary.

The benchmark writes `summary.json.pending` when all captures are complete
and renames it to `summary.json` after releasing the renderer. A pending
file means the run is incomplete. To bound a test on an NVIDIA system
with `nvidia-ml-py`, launch the compiled binary as a child of the collector.
Use the same output directory for both processes.

```sh
cargo build --locked --release --example indoor_bench
run=out/monitored-400
python scripts/indoor_telemetry.py --output "$run" \
  --progress-timeout 180 --shutdown-timeout 60 -- \
  target/release/examples/indoor_bench --output "$run" --asset-root "$PWD/assets" \
  --seed 400 --scenes 4096 --warmup-scenes 512 --width 320 --height 240 \
  --cameras 3 --ssaa-factor 1 --validate-all --save-on-error
```

Both timeouts are optional and measured in seconds at the polling interval.
The progress timer covers startup and resets when the scene log grows.
The shutdown timer starts when the collector sees the pending or final
summary. A timeout stops the child, records the phase and actual child exit
code in `telemetry_summary.json`, and exits with status 124. The reports reject
timed-out or incomplete telemetry even for a host-only memory protocol.

### Native camera formats

A procedural indoor dataset can sample a different sensor size for each logical
camera. Put `formats` in the existing `indoor_camera` policy. For example, this
generator configuration gives landscape and portrait sensors equal weight and
includes square sensors at half that frequency.

```toml
indoor_camera = '{"formats":{"mode":"weighted","choices":[{"width":512,"height":384,"weight":2},{"width":384,"height":512,"weight":2},{"width":256,"height":256,"weight":1}]}}'
```

The same JSON works with `--indoor-camera`. Omission uses the configured global
width and height. Four other modes are available.

| Mode | Example policy | Sampling |
| --- | --- | --- |
| Fixed | `{"mode":"fixed","width":640,"height":480}` | One size for every camera |
| Range | `{"mode":"range","width":[256,640],"height":[256,512],"step":32}` | Independent integer dimensions, in steps from each minimum |
| Aspect range | `{"mode":"aspect_range","height":[256,512],"step":32,"aspect_ratio":[0.75,1.6]}` | Uniform native height, then a uniform integer width within the specified width/height ratio |
| Per camera | `{"mode":"per_camera","extents":[{"width":512,"height":384},{"width":384,"height":512}]}` | Exact sizes in logical camera order |

The room seed and logical camera index select the format before placement.
Camera count, request sequence, artifact roles, playback instant and worker
lifetime do not enter the format draw. The pinhole sampler holds vertical FOV
fixed. A fisheye retains its sampled angular diameter and fit convention. A
circular disk fits inside the shorter axis. Read each view's pixel-space
`calibration.k`, `image_size` (width, height) and lens parameters. Use
`CameraCalibration::in_image` for calibrated sensor support. Different formats
can lead to different admitted camera poses because the overlap and clearance
checks use the actual sensor.

For exact replay, set `CaptureRequest.camera_extents` to an ordered list of
`{width,height}` entries. The list overrides the sampler for that request and
must have one entry per camera. A GPU session reserves its maximum raw capture
storage once, using the configured policy. Exact overrides must fit that
reservation. Widths need not be multiples of 16. Raw GPU RGBA32F rows align to
256 bytes. The returned HWC view tensors exclude that padding. CUDA IPC reports
the extent, row pitch, offset and byte length for each view, in timestep-major
order. A contiguous batch is available for equal emitted shapes. Use each
`GpuView`’s `timestep` and `camera` to index the full metadata for mixed or
[selective captures](#selecting-rgb-cameras-for-a-gpu-clip).

The room manifest records each camera's `output_extent`. The capture receipt
records the policy, ordered extents, pixel count per instant and per-camera
SSAA. Demand-controlled consumers also receive `resolved_camera_extents` in the
completion event for each successful opt-in capture. Filesystem archives store
each camera at its native shape. Mixed safetensors chunks carry
`native_camera_shape_v1` with the room, timestep and
camera counts and plane flags. Each `native_{room}_{view}_{plane}` tensor has
its own shape and byte range. The flattened view index is timestep-major.
Calibrations and poses retain their usual room/timestep/camera axes. The Rust
archive loaders expose the same `Sample.views` interface for either layout.
Python readers return mixed-size images under `native_views[timestep][camera]`
in each sample, alongside ordered calibration tensors. Rooms in a uniform chunk
retain the dense tensor interface.
The Python live dataset accepts the same policy as an `indoor_camera` dictionary.

Primary rendering and transfer use the individual sensor dimensions. When
co-visibility is requested, its shared GPU scratch texture arrays use the largest
width and height in the rig. Their layers can include unused space for cameras
with different aspect ratios.
