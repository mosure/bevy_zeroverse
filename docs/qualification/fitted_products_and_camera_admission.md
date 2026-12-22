# Fitted products and camera admission

Generator 465, capture-v506. Existing manifests keep their versioned construction.
The initial generator 464 screen covered 66,525 primary-room objects from
1,056 rooms. Of 158 categories, 106 occurred at least 50 times. Three of those
used one triangle count throughout the panel, including 400 staplers, 121
headphones and 75 weight benches. A common triangle count helps flag categories
for inspection, but it cannot establish that two products look alike. The tests
hold size and finish seed fixed and compare the surfaces seen from six directions.

## What changed in the meshes

- Flat headphones used to take their ear size from a dimension that mostly
  measures shell depth in that pose. The headband, swivels, on-ear or over-ear
  cups, cushion opening and textile grille now fit together before the whole
  assembly is placed on its support. The grille replaces the cap underneath it.
- In 293 of 512 sampled staplers the end of the old magazine would have missed
  its plate when closed. A common hinge and driver station now determine the
  anvil, magazine and upper lever. The soft grip replaces selected shell faces.
- Flat benches can have one pad or two. A raised back has an axle, rail and
  support running to the base. The tapered pads, foot widths, leg rake and
  upholstery finish vary independently within the equipment reservation.
- High wall displays keep their tilt and format by fitting the rotated housing
  in both height and depth. This also locates accessories perched on the bezel.
  With the bottom at 2.2 m and seeds 0–4095, the original 0.48 × 0.20 × 0.112 m
  sign exceeded the 3 mm allowance 18 times. Seed 893 reached 3.53 mm.
  After fitting, none of those signs or the three larger controls exceeded
  either vertical bound. The controls measured 0.72 × 0.31 × 0.143 m,
  0.85 × 0.35 × 0.157 m and 1.00 × 0.50 × 0.10 m.

### Shape and image checks

For each of five fixed reservations, seeds 0–47 with finish seed 17 gave 48
representatives. The audit uses six 24 × 24 orthographic depth maps. The metric
is mean absolute normalized depth difference over the union of occupied pixels,
with a silhouette disagreement contributing one. A shape counts when it differs
from all previously retained shapes by more than 0.015. This measures geometric
separation at this resolution. It cannot estimate how many styles a person
would recognize.

| Product | Fixed width × height × depth in metres | Representatives, 464 → 465 | Median pair distance, 464 → 465 | Triangles in 465 |
|---|---|---:|---:|---:|
| Upright headphones | 0.20 × 0.21 × 0.12 | 48 → 48 | 0.470 → 0.503 | 1,840–2,232 |
| Flat headphones | 0.20 × 0.08 × 0.22 | 48 → 48 | 0.364 → 0.415 | 1,840–2,232 |
| Stapler | 0.045 × 0.05 × 0.14 | 48 → 48 | 0.253 → 0.257 | 1,068–1,132 |
| Flat bench | 0.57 × 0.44 × 1.40 | 12 → 48 | 0.054 → 0.231 | 1,316 or 1,788 |
| Incline bench | 0.57 × 1.05 × 1.40 | 29 → 48 | 0.096 → 0.196 | 1,788 |

The medians use all 1,128 pairs in each group. At a stricter distance of 0.05,
flat benches went from 4 to 47 representatives and inclined benches from 9 to
45. The headphone and stapler groups still reached 48 in both versions.

The original close-ups used Conference 465132 and FitnessRoom 465186 with intentional
inspection poses. Five 512 × 352 views on software Vulkan compared semantic
hits and linear depth to rays through the finished triangles. The 95th
percentile stayed below 0.001 mm in each view across 4,598 checked pixels.
These views test surfaces and annotation alignment. They do not measure the
frequency with which a randomly drawn camera would see the product.

## CPU work

The timing comparison used 132 mixed rooms (465000–465131) with and without
the camera search optimizations. The policy, ray order, proposal budgets and
random streams stay fixed. A reference camera's ordered in-room hits can be
retained until the next group attempt. Each new eye still filters by distance.
Decision-only probes stop when the remaining rays cannot change the outcome.
The exported overlap and triangulation reports still trace all correspondences.

| Order | Original CPU seconds | Optimized CPU seconds |
|---|---:|---:|
| Original first | 29.79 | 27.28 |
| Optimized first | 32.25 | 27.90 |

All serialized room hashes and proposal counters matched. The panel used 79
two-view, 33 three-view and 20 four-view rigs. For index `i` from zero choose
three cameras and no people if divisible by four. Otherwise choose four and
density 0.2 if divisible by five, else two and the human density below. Times
cover manifest construction, with the core at optimization level 0 and
dependencies at 1. They measure CPU work on a shared host. They cannot predict
hardware render or concurrent optimizer throughput.

The 4,925 plants across 971 primary rooms accounted for the largest cumulative
object mesh construction time and triangle count in that initial screen.
An isolated optimized leaf writer comparison used 12 alternating pairs per
strip length, 256 patches per batch and 340 repetitions. Median paired CPU
time fell by 32.9%, 33.9% and 32.3% for 14, 20 and 23 vertices respectively.
Positions, normals, UVs and indices matched the prior ordered triangle loop.
The panel also reproduced all 1,429 potted plant mesh hashes across the 264
fresh seeds described below.
Eight additional native software Vulkan views checked semantic coverage and
depth against the tabletop and floor palms in 443000 and 443006, and the
bamboo and sword plants in 450130.

## Inspection views at generator 564

The measurements above refer to the original rooms. Layout changes can
replace an object at the same index, even when the seed and the number of
plants stay the same. For example, two of the three plants formerly used
to check small woody crowns were birds of paradise at generator 564.

The CPU suite now selects the same installed subjects as the optical
tests. It checks the form of the product where the test targets a specific
construction, such as an inclined bench or a bottle with a sport valve.
The two fan palms and the two upright plants are selected by species and
support. Each of their two views must show over 50 leaf hits within 1 mm of
the recorded depth. The depth comparison still uses the entire plant,
including stems and the pot.

| Subject | Seeds for the current tests | Optional PNG destinations |
|---|---|---|
| Fan palm on a side table and on the floor | 443040, 443006 | `ZV_PALM_TABLE`, `ZV_PALM_FLOOR` |
| Bamboo on a coffee table and snake plant on a cabinet | 450166 | `ZV_UPRIGHT` |
| Floor and desktop computers with room audio | 466166, 466222 | `ZV_OFFICE_EQUIPMENT`, `ZV_COWORKING_EQUIPMENT` |
| Backpack and satchel | 466239 | `ZV_LUGGAGE` |
| Bottle lids and printed ribs | 467118, 467084, 466181 | `ZV_BOTTLES`, `ZV_BOTTLES_CUP`, `ZV_BOTTLES_SPORT` |
| Bowls, flasks and vases | 467041, 467052, 467349 | `ZV_POTTERY_BOWLS`, `ZV_POTTERY_FLASKS`, `ZV_POTTERY_OVALS` |
| Woody crowns in a studio, office and lounge | 467036, 467044, 467142 | `ZV_WOODY_STUDIO`, `ZV_WOODY_OFFICE`, `ZV_WOODY_LOUNGE` |

The native software Vulkan replay covered 25 tests, with one test per
process. The 69 views yielded 80,979 interior ray hits. The largest
per-view 95th percentile depth error was 0.00281 mm rounded up. Widening
the view to include both earcups of the flat headphones changed the
five-view desk and bench sample to 4,265 hits. Each of those views still
had a 95th percentile below 0.001 mm.

The inspection cameras aim at the subjects after loading each room.
These checks measure visible surfaces and camera alignment. Use randomly
placed cameras for estimates of how often a subject is visible.

## Visibility checks

The stair test compares first hits of the old tread mesh, finished treads and
visibility geometry. Version 449 changed the balusters. Comparing version 366
directly with the latest flight could make a ray through a gap hit a new
baluster instead. The test runs the original 366-to-367 comparison and repeats it with
the current rails common to all three meshes. Across 48 flights per comparison,
all 26,370 rays agreed on hit or miss and label. Hit depths agreed within 0.5 mm.

The mixed-mount regression checks 2, 4, 8 and 12 views at baselines 0, 0.5
and 1. The separate 16-camera CPU replay checks the current hallway fixture
and five historical Stage 4.1 rooms from generator 293. These preserve the
archived optics, accepted poses, proposal counts and rejection reasons. This
is a correctness check on deliberately difficult rigs. The large-rig suites
can take minutes in the unoptimized core build.

## Reproduction

The 264-room geometry panel starts at seed 465000. Use Mixed for indices 0–131,
then cycle through the 33 explicit profiles four times. Select furnishing
density from `[0.32, 0.65, 0.90]` by `(i + i / 33) % 3` with integer division,
human density from `[0, 0.25, 0.60, 0.85]` by `i % 4`, and three cameras on
indices divisible by four, otherwise zero. Check the finished geometry and
hash each object's surface labels, indices, positions, normals and UVs.

All 18,046 objects retained their sizes, orientations, support IDs and
positions. The 199 changed mesh hashes were 113 staplers, 37 wall displays,
36 headphones and 13 benches. The wall fit was checked separately by
regenerating all 51 rooms containing displays mounted above 1.55 m. The
object triangle count rose from 36,447,061 to 36,484,761 (+0.10%) and
object material parts from 75,402 to 75,415. Full geometry validation covered
997 people and 152,262,332 triangles with zero degenerate triangles. The
maximum object overrun was 1.0 mm within the existing 3 mm allowance.

Run the focused regressions from the repository root. The ignored optical tests
require a native Vulkan adapter and can use a software driver.

```sh
cargo test --locked -p bevy_zeroverse --features human_motion --lib -- \
  fitting_tests fan_closeups_cover upright_closeups_cover \
  tilted_compact_signage the_closed_driver ray_counts_follow \
  final_visibility_follows finished_and_visibility_stairs
cargo test --locked -p bevy_zeroverse --features human_motion --lib -- \
  --ignored --test-threads=1 fitting_tests::optical \
  tabletop_and_floor_fans_match tabletop_bamboo_and_swords_match
cargo test --locked -p bevy_zeroverse --features human_motion --lib -- \
  --ignored --test-threads=1 cameras::stage41_tests
```
