# Indoor pipeline timing

`indoor_bench` measures completed captures. `indoor_prepare_bench` measures CPU
preparation through the **same `prepare_indoor` entry point** used by the viewer
and native lookahead. Its default prepares production GPU material recipes; it
does not execute their GPU bakes. `--cpu-materials` is an explicit CPU oracle.
Neither CPU preparation nor rendering initializes motion models when motion is
unspecified.

## Screen seeds before lighting

Use `--plan-only` to run layout, geometry fitting, motion planning and
camera search without material synthesis, lighting, image allocation or
GPU work. Match the viewer's sensor dimensions when reproducing a framing
issue. Width and height must be supplied together.

```sh
cargo run --locked --example indoor_prepare_bench -- --kiosk --plan-only \
  --width 384 --height 216 --warmup-rooms 0 --concurrent 2 \
  --seeds 762,1067,1381,1766,1895,2576,3034,3774,7209,7282 \
  --output out/timing/kiosk-plans.json
```

For dataset work, pass the same room and rig options to both benchmarks.
For example, use `--width 320 --height 240 --cameras 3 --layout coworking
--density 0.8 --human-density 0.5` in each command. The planner defaults to
512 × 512 and the capture benchmark to 320 × 240. A different aspect ratio
can admit a different trajectory. Both commands accept the viewer's
`--indoor-camera`, `--indoor-appearance`, `--indoor-clutter` and
`--indoor-motion` JSON and the `--dynamic-scene` switch.
Omitted controls inherit the selected preset. Invalid settings fail before
any room jobs start.

Use `--seed 0 --rooms 10000` in place of `--seeds` for a contiguous sweep.
The report preserves request order. Each accepted record includes layout,
object and human counts, `planning_seconds`, `cameras_seconds` and
`camera_diagnostics`. Look at `reference_proposals` and
`recovery_path_proposals` when investigating long searches. For a sampled
rejection, the record contains the seed, category and reason. The sweep
continues and counts the attempt in both `rejected_rooms` and the denominator
for the acceptance fraction. Invalid settings and operational errors stop the
run. `plans_per_second` counts all attempts. No rendered throughput is
inferred and `prepared_rooms_per_second` is null.

After ordinary placement fails, a moving camera can try straight or curved
tracks between clear viewpoints. Tight openings may require aiming past a
person to include both the occupant and the room. The two ends of a curved
track can be closer together than the requested travel distance. Admission
uses the length along the rendered trajectory and still checks the swept lens,
the configured lens distribution and the required subject at checkpoints.
At most 1,024 full path trials are available for a single camera.

With two to eight independently moving views, the final group search can
pair endpoints around the reference camera. Small rigs can try closer
viewpoints or wider pinhole views within the same budget. Up to 12,288
anchor trajectories and 24,576 peer trajectories are shared across all
attempts, in addition to any earlier mixed-rig recovery. The solver
rechecks synchronized spacing and visibility and restores logical camera
order before returning a rig. Infeasible requests still return a rejection.

For replay checks, add `--fingerprints` to `--plan-only` and compare records
by seed. The camera fingerprint covers the ordered, serialized camera list.
The manifest fingerprint includes the room, actors and search diagnostics.
A change to proposal counts alone can change the manifest fingerprint.
Full preparation with `--cpu-materials --fingerprints` also hashes meshes and
images. Hashing adds work, so fingerprint runs leave the throughput fields null.

## Isolate a slow kiosk room

Use the viewer preset with one room in flight and wait for the full CPU
lighting volume. Request specific seeds in the same order on both builds.

```sh
cargo run --locked --example indoor_prepare_bench -- --kiosk \
  --lighting-workers 2 --concurrent 1 --warmup-rooms 0 \
  --seeds 70,72,183,232,268,282,6,231,235,191,192,206,460,687,730,800,766,759,763,701,456,450,254,259,449,438,4568,840,926,962,1015,1082 \
  --output out/timing/kiosk.json
```

Each record separates `preparation_seconds` from the remaining wait in
`cpu_lighting.wait_seconds`. The bake may overlap preparation, so adding
`statistics.bake_ms` double counts part of the interval. Compare
`volume_fnv1a64` on the same target for a quick check that the complete
volumes agree. For independent mesh, image and manifest fingerprints add
`--cpu-materials --fingerprints` and choose a fresh output path. This
switches the map workload and suppresses the throughput estimate. For
upload, rendering and first-exposure delays, use the
[window trace](qualification/kiosk_lighting.md) instead.

## Accounting

`PreparationTimings.wall` partitions a single future's lifetime into disjoint
monotonic intervals: layout, cameras, validation, motion planning, assemblies,
material selection, parallel assets, transport binding, reflection environment,
lighting requests, browser mesh tail, group binding, and bookkeeping. These are
elapsed wall durations, including queue delays/cooperative yields, **not CPU core
seconds**. The material/transport/mesh fork is counted once. Existing branch
counters remain diagnostic; do not sum them or different rooms into a wall total.
Per-category geometry job counters record count, sum and maximum builder service
time, excluding the queue before execution. All timings stay out of manifests,
annotations and deterministic sample identities.

Main-world `asset_insertion_seconds` includes command recording and insertion,
not deferred command application or GPU upload. GPU maps, GI, optional ARDY,
pipeline compilation, settling, rasterization and readback are downstream of CPU
preparation. Capture waits for their existing readiness gates. Event-loop timing
buckets label the blocker observed **before** the update; they are not exclusive
CPU/GPU kernels. GPU diagnostic intervals may nest and arrive asynchronously.

Use `stream_scenes_per_second` / `stream_views_per_second` for delivered throughput.
Their denominator includes validation, JSONL diagnostics and sample/asset drops:
prefetch continues during those operations. Legacy `scenes_per_second` measures
only capture spans and can overestimate delivery throughput. Initialization,
warm-up, saved image planes, tensor interop, compression and concurrent training
must be identified separately. Throughput with `--save-samples` is diagnostic.

## Reproduce the paper protocol

Use an optimized native build and a fresh output directory. Record the hardware,
compiler/profile, competing workloads and board-level telemetry. Do not silently
pause training or describe a shared device as isolated. Run these workloads
sequentially; compilation or another local benchmark would confound the study.

```sh
cargo build --example indoor_prepare_bench --example indoor_bench
cargo run --example indoor_prepare_bench -- --rooms 64 --seed 400 --concurrent 1 --output out/timing/cpu1.json
cargo run --example indoor_prepare_bench -- --rooms 64 --seed 400 --concurrent 4 --output out/timing/cpu4.json
cargo run --example indoor_bench -- --scenes 80 --warmup-scenes 16 --seed 384 --cameras 3 --width 512 --height 512 --co-visibility --output out/timing/capture1
cargo run --example indoor_bench -- --scenes 80 --warmup-scenes 16 --seed 384 --cameras 3 --width 512 --height 512 --co-visibility --output out/timing/capture2
cargo run -p bevy_zeroverse_publication -- timing-study --preparation out/timing/cpu1.json out/timing/cpu4.json --captures out/timing/capture1 out/timing/capture2 --environment out/timing/environment.json --output out/timing/paper
```

The environment JSON requires human-readable `hardware`, `build`, and `contention`
strings. The report validates source identities, full-quality settings,
consecutive populations, timing partitions, denominators and warm-up exclusions.
It writes `pipeline_receipt.json`, LaTeX, and reproducible SVG/PNG figures. Install
these `pipeline_*` files in `tex/generated` for local paper compilation. No
project-page files are generated. The full publication pipeline regenerates this
paper section from the receipt and rejects stale measurements instead of carrying
them into a later generator snapshot. Original raw logs can remain local; the
receipt preserves measured rows, configuration, provenance and input checksums.

Preparation is split into assembly/material selection, typed mesh group plans,
shared bounded workers, staging/residency, lookahead, cooperative execution, and
timing modules. Independent jobs own their random streams and reserve asset
identities before completion. Tests compare parallel geometry and deferred mesh
realization with ordered references, test speculative cancellation/promotion, and
reject misleading timing receipts. Numeric annotations and same-seed rendered
replay remain necessary after changes to this boundary.
