# Kiosk rendering and lighting checks

## Check a running kiosk from outside the process

On Linux, `scripts/soak_kiosk.py` starts the normal launcher on a private
Xvfb display. It needs Xvfb, xauth, Python Xlib, NumPy and Pillow with XCB.
The display can use a hardware Vulkan adapter. Check the adapter name in
`trace.log`. Pick a fresh output directory for every trial.

```sh
cargo build --release --locked --bin bevy_zeroverse
WGPU_BACKEND=vulkan python scripts/soak_kiosk.py \
  --output out/kiosk-long --seconds 43200 --period .25 \
  --min-rooms 1200 --max-still 18 --max-snapshots 3800 \
  --snapshot-every 55 -- --indoor-seed 231
```

To exercise the transition into Studio repeatedly, shorten the room
interval and use `--toggle-every` to send F1. Pick a probe rectangle inside
the camera image in both layouts so changes to the controls cannot hide
a frozen view. Coordinates are fractions of the Xvfb display, measured
from the top left. The following settings work for a single 16:9 camera
in a 1200 × 800 window at scale factor 1.

```sh
WGPU_BACKEND=vulkan python scripts/soak_kiosk.py \
  --output out/kiosk-f1 --screen 1280x900 --seconds 10800 \
  --period .15 --toggle-every 139 --probe .40 .26 .78 .63 \
  --min-rooms 1100 --max-still 18 --max-snapshots 3500 \
  -- --indoor-seed 1200 --width 384 --height 216 --ssaa-factor 1 --regenerate-ms 2400
```

To test fullscreen, resizing, iconification and restore, install Openbox
alongside the Xvfb dependencies. This command starts it on a private
1440 × 900 display. It runs the launcher and exercises F1, F11, regeneration
and Escape. The same check works with a single camera or a dense grid.

```sh
WGPU_BACKEND=vulkan python scripts/smoke_kiosk_window.py \
  --output out/kiosk-window --cycles 8 -- \
  --indoor-seed 4700 --width 640 --height 360 --ssaa-factor 1 \
  --num-cameras 3 --indoor-density .95 --indoor-human-density .85
```

On X11 the window retains the top left of the previous frame while the
swapchain resizes. Newly exposed strips should be black until the next
draw. A solid white strip fails the test and saves `exposed-edge.png`.
When a window is unmapped the server may discard the entire picture.
Check `restore_seconds` in `summary.json` for the delay to a nonblank frame
after each restore. The test also requires a new RGB submission, a changed
picture and a clean exit. These checks complement the continuous soak.

For a targeted handoff check, send F1 when each successor is installed.
The first room stays in viewport-only mode. Opening Studio just as the
next cameras start drawing used to show a blank viewport at seed 1374.
Use a short period to sample that window. The test fails if multiple
transitions pass between polls.

```sh
WGPU_BACKEND=vulkan python scripts/soak_kiosk.py \
  --output out/kiosk-handoff --screen 1280x900 --seconds 150 \
  --period .04 --toggle-on-install --probe .40 .26 .78 .63 \
  --min-rooms 10 --max-still 18 \
  -- --indoor-seed 1373 --width 384 --height 216 --ssaa-factor 1 --regenerate-ms 2400
```

The launcher must stay alive, show a picture and exit successfully on
Escape. Panics, watchdog restarts, flat samples after startup, missed
room-count or still-time limits, and a requested F1 run without a
successful key send fail the check. The room count measures installations.
Check `frames/frames.jsonl` for measured picture changes and the most recent
installation. The displayed room can lag the installed seed while its
replacement warms up.

For a grid, repeat `--tile` with a rectangle inside each camera image. A
moving neighbor can hide a frozen view if you measure only the full window.
Each rectangle must independently pass the startup, blank and still-image
checks. The `tiles` records in the summary and frame log follow argument
order. These three rectangles stay inside the occupied tiles of a 2 × 2
grid when F1 opens Studio at scale factor 1 on this display.

```sh
WGPU_BACKEND=vulkan python scripts/soak_kiosk.py \
  --output out/kiosk-grid --screen 1600x900 --seconds 240 --period .155 \
  --toggle-on-install --probe .23 .18 .71 .60 \
  --tile .26 .16 .35 .35 --tile .53 .16 .72 .35 --tile .26 .56 .35 .72 \
  --max-still 18 --max-room-gap 44 --require-sequential --min-rooms 12 \
  -- --indoor-seed 4868 --indoor-density .95 --indoor-human-density .85 \
  --num-cameras 3 --width 640 --height 360 --ssaa-factor 1 --regenerate-ms 5300
```

Use `--num-cameras 4` and add `--tile .53 .56 .72 .72` before the
separator to check the fourth tile. Inspect saved screenshots when
changing the virtual screen, scale factor or view layout.

To exercise shutdown during shader compilation, send Escape at the first
change from a pinhole to a fisheye. On NVIDIA Vulkan this transition has
reproduced a crash in a graphics driver worker during process exit.

```sh
WGPU_BACKEND=vulkan python scripts/soak_kiosk.py \
  --output out/kiosk-exit --screen 960x540 --seconds 60 --period .04 \
  --exit-on-install 2 --require-sequential \
  -- --indoor-seed 1372 --width 384 --height 216 --ssaa-factor 1 --regenerate-ms 2400
```

In this test `--seconds` limits the wait for installation N. The sampler
checks that it caught the requested transition, sent Escape and observed a
clean exit within 15 seconds. Inspect `shutdown_s` in the summary. Use
`--exit-on-install 1` to interrupt cold startup before any picture is due.
On native platforms with asynchronous compilation, the final render update
waits for active pipeline tasks. The renderer logs a warning and stops
waiting after 45 seconds if a driver call stalls.

`--max-first-picture 15` allows 15 seconds for visible content to appear.
The dark startup window and black display border count as blank. The
`--max-still` clock starts at the first picture. A return to the blank
window during playback fails the check even if the next sample recovers.

Use `--max-room-gap 50` for a 30-second preset to catch long waits even
if the old room continues animating. This measures wall time between
observed installation events, including startup and the final partial
interval. Allow for the screenshot period and the speed of your machine.
`--require-sequential` also fails on any reported skip or any repeated,
missing or out-of-order installed seed. It accepts the normal wrap from
the maximum 64-bit seed to zero. Leave this flag off when deliberately
testing a rejection or recovery policy.

The native launcher logs the same stage counters as the Studio progress API
when `bevy_zeroverse::studio_progress=debug` is enabled in `RUST_LOG`. The
sampler enables this automatically. To inspect an ongoing or interrupted run,
read the trace directly.

```sh
python scripts/report_kiosk.py --launcher out/kiosk-long/trace.log
```

In `preparation`, look at `longest_completed`, `max_stage_ms` and
`staging.largest_room` to find seeds to replay. The stage times partition
active preparation time and exclude the remaining display interval once a
successor is ready. Staging bytes cover nominal background mesh and image
uploads. The first room loads synchronously and has no staging batches.

In `first_draws`, compare `first_submitted` with `longest_transition` and
`mean_transition_ms`. These measure the active wait for the first complete
RGB grid to reach the GPU queue. The window can present it later. A single
render attempt can wait for assets and pipelines at the same time. Counts
reflect the final camera selection for that room. Retrieve the latest
decision with `bevy_zeroverse::app::KioskFirstDraw::last(world)` or inspect
`SceneCaptureState::draw_stats(root)` during warmup. Texture consumers must
still wait for `SceneReadyForCapture`.
Skipped preparations have their own reason counts and last progress
snapshot. A completed preparation can still be waiting for its first
optical image. Compare the timing with the external picture samples.

`summary.json` also counts possible flashes. The sampler looks for a
one-sample change followed by a return to similar pixels. Fast motion
past a pillar or a light can produce the same signature. Inspect the
three full-window images in a `*-flash.png` strip and replay the relevant
seeds with a shorter period. The bounded snapshot budget reserves space
for late anomalies. Sub-sample glitches can escape this check. Use the
window integration tests below for exact handoff and surface failures.

The dynamic preset also animates lamp dimmers and ceiling circuits.
Seed 417 starts in a dark locker room. Café 1254 and basketball court
1280 show how a circuit switch can resemble a missing lighting pass.
The kiosk fades hard switches by default. Turn off **View & playback →
Fade light switches** to inspect the exact timing used by dataset capture.
To isolate the effect of the circuits, replay with **Switching & dimming
lights** set to zero on the People page or use the same override on the
command line.
This keeps the camera, people and object motion active. Static lighting
can also change indirect illumination, so compare the timing of the
changes rather than expecting identical brightness.

```sh
target/release/bevy_zeroverse --kiosk --indoor-seed 417 \
  --indoor-motion '{"light_change_fraction":0}'
```

## Trace a native kiosk session

Run from the checkout on the machine showing the problem. Choose a fresh
output filename per run. The command below starts with a six-person conference
room and uses the default dynamic kiosk preset.

```sh
ZEROVERSE_PROFILE_RESIDENCY=1 \
ZEROVERSE_PROFILE_OUTPUT=out/kiosk/active.json \
ZEROVERSE_PROFILE_SECONDS=900 \
cargo run --locked --release --example viewer_profile -- --kiosk --indoor-seed 72
```

The profiler runs the viewer in one process with continuous updates. It
leaves out the standalone launcher's process restart watchdog. The trace in
`out/kiosk/active.residency.jsonl` is appended at room changes, the third
ready update and about once per second. It survives an interrupted run up to
the last write. The regular
profile requests a screenshot near the end. It waits for the grid to resume
and for the screenshot callback, with a 30 s grace period. Check
`screenshot_received` before using the PNG. The trace itself reads no pixels.

Summarize a running or interrupted trace with Python 3.9 or newer.

```sh
python3 scripts/report_kiosk.py out/kiosk/active.residency.jsonl
```

The report identifies the last completed update, time of the last window
return, longest completed gap between returns and seed at each sampled
memory peak. `first_exposure` tracks installed room roots, including
same-seed replacements. It separates rooms replaced without a ready exposure
from a final room still warming up. Its reported wait starts on extraction
of the installed room, after scene staging. Covering the display intentionally
produces gaps. When a seed
repeats, compare the first and last visits at the third ready update of each
generation with `--seed 72`. This aligns the visit stage. Camera poses can
still differ when playback follows real time.

* Use `seed`, `generation`, `people`, `stage` and `assets` to distinguish a new
  room from a completed exposure. The current room and one staged successor
  can own assets simultaneously.
* Compare `extract_s`, `render.return_s` and `render.last_window_return_s`.
  `window_returns` counts updates that acquired a primary window texture
  and consumed it during rendering. It doesn't confirm display scanout.
  Deliberate holds during warmup and when covered can leave this counter
  unchanged. `retained_drawable_updates` counts updates that left that
  texture unwritten. Older traces included these in `window_returns`.
* `preparation.pending` identifies the next room. Compare `mean_stage_ms`
  and `max_stage_ms` for completed attempts. A long `uploads` interval can
  include waiting for the GPU. `staging` counts batches and nominal bytes
  across retries, excluding the initial synchronous room and GPU scratch
  space. The stage times partition elapsed preparation time even when
  lighting and uploads overlap. They exclude time spent waiting for the
  display interval after completion.
* Check `skipped_by_reason` and `last_skipped` for failed preparation,
  sampling rejection or timeout before installation. A skipped attempt
  never becomes an installed root. A replacement before the first optical
  draw appears separately under `first_exposure`.
* On macOS compare `resident_bytes`, `footprint_bytes` and
  [Metal allocated bytes](https://developer.apple.com/documentation/metal/mtldevice/currentallocatedsize)
  (`metal_allocated_bytes`) against the device's
  [recommended working set](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize)
  (`metal_recommended_bytes`). They can overlap. Never add these measurements.
  On Linux `resident_bytes` is the process RSS, with anonymous and shared
  pages reported separately. On glibc, `heap` shows allocated, free and
  mapped bytes using the same readings as the headless endurance example.
  On backends with an allocator report, compare
  `allocator.live_bytes` against `allocator.reserved_bytes` to distinguish
  active allocations from reserved blocks. Unsupported byte counters can
  be absent or null.
* `render.pooled_and_live_encoders` includes encoders retained by wgpu for
  reuse. A single Vulkan encoder can own multiple command buffers. The
  `shadows` entry reports the current shared depth array dimensions and
  the number of binding changes, including changes between samples.
  The texture cache can still hold the previous two arrays after a resize.
* For a control, run the same seeds with `--dynamic-scene=false`, then
  `--regenerate-ms 0` to isolate animation in one room. Compare after warmup
  at equal render resolution and comparable population. A high-water mark
  after a crowded room can reflect reusable mesh slabs. Check whether the
  live buffer, texture, view and bind-group counts keep increasing.

The native kiosk keeps one window surface across monitor and HDR changes
when the display format is supported. After configuring a Metal layer it
restores [the drawable timeout](https://developer.apple.com/documentation/quartzcore/cametallayer/allowsnextdrawabletimeout).
If acquisition times out, the grid can retry using the previous color
textures while animation pauses. Confirmed occlusion suspends the standalone
watchdog. Repeated timeouts still count toward its recovery deadline.
After restoring the window, check for a fresh picture without a jump ahead,
then use Escape to close.

To stress transitions, add `--width 240 --height 144 --ssaa-factor 1
--indoor-seed 70 --regenerate-ms 6500`, replacing the original seed flag.
The small capture size helps isolate preparation and retirement from pixel
cost. Repeat at the intended display and capture resolutions for GPU timing.

To separate repeated allocations from changing room complexity, revisit
the same pair of rooms. The example below regenerates seeds 72 and 73 in
turn after seven ready updates each. Use `ZEROVERSE_PROFILE_REPEAT=1` for
same-seed regeneration. Choose seeds which can finish with your camera
configuration. Leave the window visible. This test drives regeneration
directly, so run the timed automation separately.

```sh
ZEROVERSE_PROFILE_REPEAT=2 ZEROVERSE_PROFILE_RESIDENCY=1 \
ZEROVERSE_PROFILE_OUTPUT=out/kiosk/repeat.json \
ZEROVERSE_PROFILE_SECONDS=900 \
cargo run --locked --release --example viewer_profile -- \
  --kiosk --indoor-seed 72 --regenerate-ms 0 --ssaa-factor 1 --width 192 --height 120
```

## Optical regression panel

Compare the same seeds with the previous checkout and this one. Keep the
adapter, asset root, resolution, camera policy and feature set fixed.

```sh
cargo run --locked --release --example indoor_validate -- \
  --asset-root "$PWD/assets" --seed 90100 --audit-seeds 24 --renders 24 \
  --width 224 --height 224 --cameras 2 --ssaa-factor 1 \
  --labels --co-visibility --no-raw --output out/kiosk/pinhole
```

Inspect seed 90107 for the sun and mullion shadows on the desk, floor and
chairs. Inspect 90116 for highlights on the open-web roof framing. Increasing
the resolution to 392 square with `--ssaa-factor 2` makes both comparisons
easier. The automatic grade is fixed across the room. Explicit tone curves,
scene-linear captures and annotation passes skip automatic white balance.

Also check the **first displayed frames** from a cold process. A settled
screenshot can miss both a sunlight flash and several frames of missing
geometry. Keep the default shadows and indirect lighting enabled.

```sh
cargo run --locked --release --bin bevy_zeroverse -- \
  --kiosk --indoor-seed 90107 --width 384 --height 256 --ssaa-factor 1 \
  --indoor-gi-rays 64 --tonemapping linear \
  --indoor-camera '{"motion_fraction":1,"lenses":{"probability":0}}'
```

The first optical draw must already use the room's irradiance volume.
Bevy gathers probes before uploading new images. A texture uploaded later
in that update can only affect the next extraction. The room's retained
shadow views also need to include casters that loaded during preparation.
Look for continuous shading on the wall and floor as the camera starts
moving. The person should never appear alone against the grid background.

For the moving fisheye panel use seeds 90105–90108, a separate output
directory, four audits and renders and the following additional options.

```sh
--indoor-camera '{"motion_fraction":1,"lenses":{"probability":1,"circular_probability":0.45,"elliptical_probability":0.15}}' \
--indoor-motion '{"chair_fraction":0.8,"door_fraction":0.6,"light_change_fraction":0.9,"fan_fraction":0.7}' \
--playback-steps 3 --flow
```

For a temporal lighting comparison, capture seed 90107 twice at 392 × 392
with two cameras, 2× SSAA, five steps, `--flow --labels --no-raw` and no
moving lights. Keep the two output directories separate.

```sh
python3 scripts/compare_indoor_flicker.py \
  out/before/seed_090107 out/after/seed_090107
cargo run --locked --release --example validate_fisheye -- \
  --lighting-fixture --output=out/kiosk/boundaries
```

The first check requires matching poses, calibration, geometry labels and
optical flow. It subtracts the median brightness of the eight neighbors from
each pixel's sRGB-encoded luminance. It follows **visible** flow into the next
exposure of the same camera and bilinearly samples that residual there.
The center and all four destination taps need locally consistent depth,
normal and semantic labels. The report counts absolute changes above 0.10.
This measures large changes in fine detail. Moving highlights and visible
texture can also contribute, so inspect the images alongside the count.

The second check compares identical rays on both sides of each fisheye face
boundary with a bright source near a join. It also checks the combined
indoor effects with the room's lower bloom intensity.

## Local results for generator 495

Linux, two low-priority CPU cores, Vulkan llvmpipe and an optimized development
build. Times below sum per-room capture elapsed time. The control was the
working tree at generator 494. These measurements cover software rendering
and exclude model training. The macOS build was type-checked on Linux.

| Panel | Control | Revised | Matching data |
| --- | ---: | ---: | --- |
| 24 rooms, two pinholes, seeds 90100–90123 | 216.8 s | 216.3 s | 48 calibrated views, 336 annotation PNGs |
| Four moving fisheye rigs, three steps, first run | 95.8 s | 104.9 s | 24 views, 168 annotation PNGs, 24 flow planes |
| Same fisheyes, opposite order | 95.7 s | 96.4 s | Same calibration, labels and flow |
| Office, five exposures per camera | 28.9 s | 29.3 s | 10 views, 70 annotation PNGs |

The short fisheye timings varied with run order. The moving panel retained
9,077 moving room pixels and 1,327 moving person pixels. All 581,677 expected
static correspondences remained valid. On the office move, 3,439 of 690,110
matched samples exceeded the detail-change threshold before the shadow change
and 241 after it. The automatic room balance kept the average of the 48
per-view median gray levels at 0.373, rounded to three decimals.

The generic RGB bloom preset previously exceeded the directional boundary
tolerance on one pair of faces. Tapering its widest mips reduced that pair's
mean linear RGB error from 0.02545 to 0.00134, with the original thresholds.
The separate combined-effects image was byte-identical.

In a windowed stress test with portable shading, a single 192 × 120 pinhole
and a 2.4 s automation interval, median time between the first 63 rooms
dropped from 16.75 to 8.37 s. This interval includes preparation and display.
The revised run continued to 105 ready rooms. RSS across the last 30 rooms
ranged from 2,301 to 2,344 MiB. For a six-person room, updating the live
vertex ranges saved 1,356,600 bytes of repeated index uploads per pose.
The same-index optimization is restricted to native kiosk animation.

## Dense rooms and long sessions

Generator 496 removes a false sill on solid plaster beside doorways. In
clothing store 90114, all 732 pixels whose normal components changed by more
than 0.05 in two 768 × 768 views were within 3 mm of the old sill height.
The largest depth deviation from the
intended plane fell from 7.85 mm to under 0.01 mm. Camera calibration and
semantics matched. Expect genuine depth and normal changes on these walls.

Two separate tests exposed resource pressure in native kiosk mode.

* In studio 183, the visible spotlights and sun occupied 41, 40, then 39
  layers of a shared depth texture. Bevy briefly retained three different
  arrays totalling 1,920 MiB. The next room expired during staging. The
  kiosk now budgets 384 MiB **per array** when the room loads. All 41 layers
  fit at 1024 square, bringing the three-array total to 480 MiB. The mean
  absolute RGB difference at the same paused pose was 0.22 on a 0–255 scale.
  This limit excludes the point-light atlas and other render targets.
* Each shadow view and each face of a wide lens contributes command encoders.
  The native kiosk submits finished work on the same queue when at least 32
  commands are pending at a view boundary. No additional fence is needed.
  In a same-binary comparison, five poses each in rooms 72 and 183 produced
  identical screenshots. The peak encoder counts fell from 313 to 116 and
  565 to 110 respectively. With repeated visits to 72 and 73, the median
  time per pair was 28.6 seconds between control runs of 29.1 and 29.3 seconds.
  Software Vulkan timings don't establish a Metal or training speedup.

The array budget applies to native and browser kiosks. Early queue submission
is native only. Headless captures keep the requested shadow resolution.

### Shared sun shadows on fisheye cameras

A single fisheye image can require five separate views of a room. In the RGB
kiosk the renderer fits each cascade to the cropped viewports, including
projection jitter, normal bias and the Gaussian filter footprint. It shares
only maps that fit at the same texel size and that cover the original depth
ranges. Bevy still prepares every camera. At draw time the renderer checks
the actual camera order, lens owner, layers, depth texture, light, cascade
index and matrix. Any intervening unrelated view ends reuse. No state is
reused across frames. Legacy soft shadows and dataset rendering stay on the
independent path.

Exercise the live policy switch and compare screenshots on Linux with a
Vulkan adapter and a private X server.

```sh
BEVY_ASSET_ROOT="$PWD" WGPU_BACKEND=vulkan \
  xvfb-run -a -s '-screen 0 1600x1000x24' cargo test --locked --lib \
  fisheye_sun_shadows_reuse_draws_and_restore_independent_output \
  -- --ignored --nocapture --test-threads=1
```

On the GB10 Vulkan adapter the 1200 × 800 seed 503 comparison had a summed
absolute difference of three 8-bit channel levels. Switching back to
independent cascades restored the original bytes. This test fixes playback
speed at zero and turns off temporal AA. It checks that draws were actually
skipped, then checks that independent drawing resumed.

### Repeated visits

The two-room repeat test above completed 74 consecutive presentations. In
the third ready sample of visit 39 (room 72), the live heap was 1,942 MiB
with bounded submissions and 2,430 MiB in the preceding build. Comparing
the same room on visits 15, 39 and 71, the revised renderer retained 979
buffers, 385 textures, 465 texture views, 119 pooled or live encoders and
seven mesh slabs on each visit. The live heap grew from 1,928 to 1,948 MiB
over this interval while RSS fell from 3,435 to 3,372 MiB. These are
Linux software Vulkan measurements. They cannot rule out a Metal leak.

The grid now queues its background and image shaders while the optical
camera warms up. In a cold window on seed 72, the first display-only frame
previously showed the empty background for 2.2 s before the image appeared.
The same frame now shows the room. The initial application startup and
lighting preparation still take time.

In a separate software Vulkan test of seed 90107, the first draw initially
missed the diffuse probe. On the following frame 13 lit pipelines started
compiling. Waiting for probe extraction fixed a dropout but left a sunlight
flash. Refreshing the room's shadow casters once at handoff fixed that
flash as well. With the pinhole settings above, a 384 × 256 SDR window
and automation disabled, the worst of the first 32 changed window images
went from 95.83% near-black pixels to 1.02% (all three channels at most
9 of 255). The largest change in mean RGB between consecutive images fell
from 135.19 to 0.64 levels. These are screen samples during real-time
playback. The camera poses can differ between runs.

### CPU lighting during room changes

The native CPU baker can spend most of a transition finding the first surface
along each diffuse ray. This showed up in tall gyms with millions of rays
and in a 45-person suite with 1.85 million triangles. For large jobs it now
checks four bounding boxes at a time and looks up triangles by their existing
indices. It keeps the original tree for probe classification, ambiguous
triangle edges and ties. The extra index is built on demand and has a
96 MiB resident size limit per bake. This limit excludes construction
scratch space and the original scene. A prebuilt GPU transport tree takes
precedence.

The CPU comparison used the native dynamic kiosk camera policy with one
240 × 144 view, 0.85 m probe spacing, 256 rays per probe and three diffuse
bounces. Both runs used two low-priority CPUs. The timings exclude room
generation, uploads, drawing and presentation.

| Panel | Before | Revised |
| --- | ---: | ---: |
| Seeds 70, 72, 183, 232, 268, 282 combined | 158.1 s | 23.3 s |
| Another 39 rooms covering 32 layouts combined | 237.8 s | 64.0 s |
| Median of those 39 | 4.75 s | 1.47 s |

All 45 complete irradiance volumes matched byte for byte, including the
relocated probes. The room set favored busy examples within each layout.
These results measure the CPU baker specifically. They cannot predict
frame rate or training throughput on a different machine.

The native index can also pack triangle intersections into four lanes in
the original leaf order. It falls back to indices if the conversion would
exceed the same 96 MiB budget. In two alternating-order comparisons on
Linux AArch64 with two CPU cores, 32 rooms at 384 × 216 and 256 rays per
probe, mean bake time fell from 1.534 to 1.332 s. Mean time from starting
preparation to a complete volume fell from 2.696 to 2.476 s. Mean reported
transport storage rose from 47.0 to 63.1 MiB. All 32 volume fingerprints
matched in both orders. This comparison isolates leaf packing and work
distribution. See [generation timing](../generation_timing.md) for the
CPU lighting benchmark.

### Transition recovery

Studio keeps the last complete RGB view while a replacement prepares.
When the controls are open, the old image and its seed remain visible
under the live editor until the new camera bank has submitted its first
draw. In viewport-only mode the kiosk can withhold the grid draw and leave
the previous window image in place. The kiosk alternates two sets of
camera targets, so opening Studio during that hold can redraw the last
picture. Ownership follows the camera entities in the grid. A failed
candidate can reuse an unpublished set, including on repeated attempts
at the same seed. Headless sampling retains its independent single set.

Asset and lighting preparation have a
60 s active-time budget. The first optical draw has a separate 18 s limit,
extended to 45 s for cold diffuse lighting. A cold browser blocked on
pipeline compilation gets up to four checks within a hard 120 s limit.
Suspended playback time is excluded. Automatic playback skips failed
successors. Rejected dataset requests still return errors to the caller.

Applications can inspect
`scene::procedural_indoor::StudioProgress::current(world)`,
`last_prepared(world)` and `last_skipped(world)` without advancing a job.
Compare `stage_ms`, `upload_batches` and `staged_bytes` when the next room
arrives late. Successful preparation can precede the first optical draw.
The default `preparation::StudioUploadPolicy::Auto` allows larger batches
after a responsive hardware queue signals completion. Insert
`StudioUploadPolicy::Conservative` before startup for a smaller-batch
control. Both paths preserve the active scene, materials and motion.
On hardware WebGPU a completion within 1.4 s allows a nominal 12 MiB
batch. While the next callback is pending, the queue may accept 6 MiB
follow-ups at least 80 ms apart for up to 460 ms. The CPU checks its
time budget after each asset. An indivisible asset can exceed the byte
budget. Software adapters and missing queue signals use the ordinary
frame-time policy.

Before the CPU lighting change, a 4,006 s run with dynamic kiosk playback
reached a ready exposure in 212 of 215 rooms. Seeds 232, 268 and 282 were
replaced before the first ready exposure. The revised transition keeps the
previous room playing during CPU lighting preparation, within the existing
60 s staging deadline.

Three targeted runs with the same small capture settings presented all
23 rooms in ranges 231–238, 267–273 and 281–288. Starting directly in
the 45-person room 232 took 43.7 s to reach ready, down from 128.3 s on
this software renderer. These targeted runs do not establish a long-term
memory ceiling across distinct rooms.

The Linux window tests require an X11 display and a Vulkan adapter. Run
them separately because each owns a Winit event loop.

```sh
cargo test --locked -p bevy_zeroverse --lib window_test::managed_sdr_window -- --ignored --test-threads=1
cargo test --locked -p bevy_zeroverse --lib window_test::automated_window -- --ignored --test-threads=1
cargo test --locked -p bevy_zeroverse --lib window_test::cold_daylight_window -- --ignored --test-threads=1
cargo test --locked -p bevy_zeroverse --lib studio_redraws_controls_over_the_last_qualified_image -- --ignored --test-threads=1
cargo test --locked -p bevy_zeroverse --lib watchdog::tests::losing_the_live_window_device -- --ignored --test-threads=1
```

The first test injects two occluded acquisitions and three timeouts on
seed 72. It also withholds a window write after acquisition while a
screenshot is pending. The initial picture and three resized screenshots
must contain the scene. The second test withholds the first optical
receipt, then supplies it late. The grid must stay closed for that room
and show seed 73 before the five-minute display interval expires.
The daylight test checks the irradiance binding on the optical camera
and compares the first four window images for lost geometry and lighting
discontinuities on seed 90107.
The controls test holds the replacement, switches tabs and checks that
the camera pixels stay identical while the surrounding panel redraws.
The watchdog test destroys its own wgpu device after a real presentation
and checks the exit and retry decision without relaunching the test binary.

On macOS, cover and uncover the fullscreen window, switch Spaces, then
sleep and wake the display. Check that animation resumes, the room
sequence advances and Escape exits. The Linux tests exercise the shared
window path and cannot validate AppKit events or Metal memory behavior.
