# Planter shapes, contacts and material batches

Generator 469 changes potted plants in rooms and on paved terraces.
Use the recorded generator version to rebuild archived meshes. Refresh image
caches when switching to capture-v510. In-ground vegetation uses a separate
construction path.

## What was repeating

An earlier pot already varied in height, opening, material, taper and plan
shape. It still followed the same sequence of sections. Every saucer was a
32-sided disk, regardless of the shape or size of the foot. Its top and the
pot's base overlapped at the same height. The soil was another sealed solid
with buried walls and a bottom. These are mostly hidden surfaces. The audit
found no evidence of a visible flicker from that joint or of the inner wall
breaking through the outside of the pot in the room panel.

The new body can taper directly, swell, narrow at the waist or sit on a
stepped base. Independent rim choices give a plain edge, a roll or a collar.
Curved bodies ease in and out of the turn. Its deviation from the straight
taper is bounded by the shorter vertical distance to the heel or shoulder.
A shallow dish can therefore retain its sampled width without a sharp fold.
The curved faces share normals along the profile. Polygon corners, horizontal
lips and deliberate steps stay sharp.

A saucer can share the vessel outline or have a plain circular well beneath
a ribbed or polygonal pot. The tray is fitted to the foot. The heel sits
inside the well and the body can flare out only above the raised edge.
The visible well continues to the exact vertices of the pot at its seat.
The soil surface closes the inside of the pot at the actual fill height.
No polygons are needed at the two buried contacts. The planter stays on
the original support plane.

The construction choices use the object's own seed and a separate
`PotWheel` stream. The original growth program, height, maximum permitted
radius, mouth, root allowance, potting medium, grain placement and finish
slots remain in use. The new `vessel` entry in the object audit records the
fitted section in metres. The room metrics distinguish the requested profile
from the applied relief, contact radius and actual saucer dimensions.

## Seeded population

Follow the [264-room replay recipe](wall_lights_and_caps.md#room-replay)
using the same room and object seeds with generators 468 and 469. The panel
includes 132 mixed draws and four cycles through the 33 explicit layouts.
It is a coverage panel, so its counts do not estimate production frequencies.

| Observed construction | Floor | On a support | Total |
|---|---:|---:|---:|
| Potted plants | 949 | 444 | 1,393 |
| Straight taper | 392 | 180 | 572 |
| Swollen body | 285 | 135 | 420 |
| Waisted body | 185 | 91 | 276 |
| Stepped base | 87 | 38 | 125 |
| No tray | 327 | 154 | 481 |
| Matched tray | 429 | 206 | 635 |
| Round tray with a different outline | 193 | 84 | 277 |

Both groups contain all 17 plant variants and all twelve body and rim
combinations. Of the 277 dissimilar trays, 145 sit under faceted pots and
132 under fluted ones. Across both groups the 10th, 50th and 90th
percentiles of contact diameter divided by pot height are 0.63, 1.15
and 2.09. Diameter here is measured across the outline's nominal radius.
The tray or foot can be narrower between corners or in a flute.

## Repeating the checks

Run the following filters separately from the repository root. The two
ignored optical fixtures use native Bevy with linear camera depth, semantic
labels, lossless RGB and 2× SSAA. To keep their contact sheets set
`ZV_COWORKING_PLANTERS` and `ZV_STUDIO_PLANTERS` to distinct PNG paths.

```sh
cargo test --locked -p bevy_zeroverse --features human_motion --lib ::plants::
cargo test --locked -p bevy_zeroverse --features human_motion --lib ::objects::routing_tests::
cargo test --locked -p bevy_zeroverse --features human_motion --lib ::architecture::outdoors::qualification::
cargo test --locked -p bevy_zeroverse --features human_motion --lib planters_match_their_mounted_sections -- --ignored --test-threads=1 --nocapture
```

The section test compares 384 filled vessels with the older mesh. It counts
oppositely oriented edges across material boundaries, casts vertical and
radial rays through the body, and checks bottom contact, envelope, normals
and triangle count. Another test compares foliage and grain mesh buffers over 85 seeds.
The fill test also verifies the original rooting height and clearance. The shallow and tall
section test exercises 2,048 seeds at both heights.

## Measuring geometry alone

`vessel_shape_varies_after_removing_scale_and_finish` fixes the plant
variant at zero and the envelope at 0.9 × 1.7 × 0.9 m for object seeds 0–127.
It removes the plant and growing medium, then divides horizontal coordinates
by the actual vessel diameter and vertical coordinates by its height. For
each pair the existing object audit compares the first surface on six
24 × 24 grids. A hit on only one side scores one. A hit on both scores
the absolute normalized depth difference. Empty pairs do not contribute.
The order for greedy selection is ascending seed.

| Measure over 128 vessels | 468 | 469 |
|---|---:|---:|
| Median distance across all 8,128 pairs | 0.2115 | 0.2146 |
| Median distance to the nearest other vessel | 0.0622 | 0.0743 |
| 10th percentile of nearest distances | 0.0396 | 0.0534 |
| Representatives at distance 0.030 | 126 | 128 |
| Representatives at distance 0.055 | 106 | 118 |
| Representatives at distance 0.075 | 75 | 93 |
| Representatives at distance 0.100 | 43 | 56 |

The clearest change is fewer near duplicates. Overall pairwise distance
changed little. The result is specific to these resolutions and thresholds.
It does not establish a gain in downstream reconstruction accuracy.

## Replay and optical evidence

The panel passed layout, human and mesh validation across 264 rooms with
1,062 people and 198 cameras. Placement records and rejection counts
matched. All 16,969 other object meshes matched across versions. For all
1,393 plants, rebuilding with the previous version reproduced the material
keys, vertex attributes and indices of the earlier generator. Changing
camera count in 19 rooms preserved the object and person records.

The two optical tests aim at four objects each, using mixed seed 467076
at density 0.32 and mixed seed 467008 at density 0.90. Both use zero
people and calibrated 512 × 352 pinhole views. The inspection camera
allows room for the entire vessel beyond its 10 cm near plane. During
development a smaller offset cut through the front of object 35 in
467008. Moving the inspection camera back preserved that fixture and
the original 1 mm threshold.

Software Vulkan returned 12,385 interior samples with finite RGB, the
plant class on the pixel and four neighbours, and a hit on the target
mesh. The largest per-view 95th percentile depth error was 0.0015 mm.
An independent vessel-only ray test confirmed 8,002 hits within 0.15 mm,
including 578 in the smallest close-up. The tests exclude silhouette
edges and do not measure temporal flicker.

## Construction work

Repeated geometry often extends a batch that already exists. The assembly
now checks the two end keys without allocating a temporary label. It skips
rebuilding sorted maps when no key would change. If keys do change, semantic
merges still happen before finish and source tags, with triangle order
preserved. Soil grades reserve room for the actual grain count. Plain
cross sections share a bounded table of unit outlines keyed only by side
count. Seed-dependent fluting stays local.

| Work over 1,393 plant builds | 468 | 469 | Change |
|---|---:|---:|---:|
| Allocation and reallocation calls | 308,132 | 193,340 | −37.3% |
| Cumulative requested bytes | 802,653,747 | 717,587,359 | −10.6% |
| Vessels and saucers, triangles | 911,160 | 792,820 | −13.0% |
| Soil and grains, triangles | 519,354 | 426,942 | −17.8% |
| All plant triangles | 6,880,772 | 6,670,020 | −3.1% |
| Plant material batches | 8,117 | 8,117 | 0% |

The allocation probe rebuilds audit fixtures with their recorded object
seed, size, variant, support and ID. It counts allocator requests over a
warm pass, excluding setup, audit serialization and rendering. Cumulative
requested bytes include the full requested size of each reallocation.
They do not measure peak memory or GPU residency.

Across the full rooms the validator counted 157,215,526 triangles before
and 156,853,710 after, a reduction of 0.23%, with 140,698 batches in each
case and zero degenerate triangles. The room objects account for 210,752
of the 361,816 removed triangles. The architecture also builds pots in
paved outdoor areas. In a cross-check of 14 complete architecture meshes
the additional difference matched the exterior exactly. Each changed
batch carried the plant label and a vessel or soil surface. The in-ground
path retained its own geometry.

## Timing method

Use the [matched 66-room protocol](wall_lights_and_caps.md#room-timing-and-control-checks).
Compare 468, 469, 469, 468 and then the opposite order. The driver builds
the same 4,452 room objects in each pass and uses process CPU time. For
each order average both runs of a given generator before summing across
the panel. The core used optimization level zero and the driver level one.
The timing excludes mesh hashing, archive verification, lighting, rendering
and image transfer. Separate low-priority checks shared the host.

Sequential measurements changed direction when run order reversed.
Total room CPU time changed by −1.19% and +9.06% respectively.
Even the unchanged layout stage moved by −0.66% and +8.77%.
To reduce exposure to host speed changes, a third comparison ran the
same two executables together on one CPU, each timing its own process.
The pair ran twice with their launch order reversed. The following totals
are the averages of those two paired measurements.

| Work across 66 rooms | 468 CPU ms | 469 CPU ms | Change |
|---|---:|---:|---:|
| 337 plants | 307.23 | 294.53 | −4.13% |
| All object meshes | 2,138.39 | 2,127.02 | −0.53% |
| Layout including people and cameras | 4,765.56 | 4,797.86 | +0.68% |
| Layout plus object meshes | 6,903.96 | 6,924.88 | +0.30% |

The paired plant totals improved in both runs (311.04 to 295.97 ms
and 303.42 to 293.08 ms). In the separate allocation probe the median
over twelve warm plant passes fell from 1,130.40 to 1,048.02 ms.
The evidence supports lower allocation and mesh costs for planters.
Whole-room CPU results remain close to parity in the paired test.
No production training, GPU throughput or release-build speedup was
measured.
