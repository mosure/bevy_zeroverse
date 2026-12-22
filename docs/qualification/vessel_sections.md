# Vessel walls, shape and replay

Generator 472 and capture-v513 change the meshes for vases and bowls,
including those built into shelf and exhibit assemblies. Still-life paintings
use the subject's visible width, depth and opening from the easel. Generator
471 and earlier retain the previous geometry and painting rules. Rebuild
derived image and mesh caches when changing generator versions.

## What changed

The previous vase profiles 0 and 5 drew the same curve. Every bowl used
one rise function. Subtracting a constant radius for the inside left very
little material on steep walls.

Vases now include bottle, column, bud, double-gourd, ovoid and trumpet
shapes. Bowls include shallow coupes, flared and incurved rims, angled
shoulders, ramekins and raised feet. Each family can have round, oval,
soft-square, faceted or fluted sections. A separate seeded draw varies
the outline, with the finish independent of the mesh. All shapes stay
inside the original circular placement footprint.

The outer and inner walls share heights. The inset accounts for slope
and the distance from the center to each edge of the cross-section.
Nearby corners share the larger required inset. A cap keeps very small
custom shapes open. The lip curves into the inner wall. The recessed
foot, when present, retains a contact ring. Straight spans can skip
intermediate rings without dropping the shape's defining points.

The object audit exposes the fitted dimensions and control points in
`section`. Population metrics count profile and outline per kind and
measure minor-axis fraction and nominal wall size. The nominal value
is the radial inset before fitting, so it differs from the minimum
physical thickness.

## Checks

The [bottle survey](bottle_profiles.md) defines the 264-room panel
starting at seed 467000. There were 175 standalone vases and 106 bowls
in 114 rooms. The fitted version covered 29 of the 30 profile and
outline combinations for vases and 28 of the 30 for bowls.
The number with horizontal bounds differing by more than 5% went from
25 to 88. This test compares the ratio of X span to Z span with one.

For the same 281 placements, a section along positive local X measured
the shortest distance between the outer and inner wall segments,
excluding the rolled lip and underside. Before fitting, 24 vases and
six bowls measured under 1 mm. The minima were 0.41 and 0.59 mm.
All fitted pieces measured at least 1.15 mm to the nearest 0.01 mm.

An intermediate design clamped the foot radius. It gave 31 of 40
column vases the same foot-to-body ratio. Remapping each draw across
the usable range gave 40 distinct ratios rounded to four decimal places.
The lower wall and shoulder can curve independently. Comparing all
pairs of 256 vases at unit bounds, the number within distance 0.03
fell from 16 in the intermediate design to one in the fitted version.

To separate changes in shape from changes in size or finish, compare
`objects::audit::descriptor` for fixture seeds 0–255 of each kind. It
samples six 24 × 24 orthographic depth maps. For each mesh, find the
smallest distance to any other mesh of that kind, then take the median.
The second comparison rescales X, Y and Z independently to the actual
mesh bounds, removing even the variation in aspect. Greedy coverage
counts use the same seed order and a distance threshold of 0.03.

| Comparison | Median distance, 471 | Median distance, 472 | Coverage, 471 | Coverage, 472 |
| --- | ---: | ---: | ---: | ---: |
| Bowl, fixed envelope | 0.03148 | 0.06063 | 191 | 237 |
| Vase, fixed envelope | 0.08645 | 0.10591 | 256 | 256 |
| Bowl, unit bounds | 0.01830 | 0.02981 | 101 | 173 |
| Vase, unit bounds | 0.05834 | 0.06709 | 253 | 255 |

These are measures of geometric separation. They do not predict how
much a trained model will improve.

Run `cargo test --locked -p bevy_zeroverse --features human_motion --lib`
with the following filters.

- `objects::vessels::tests` checks 4,096 seeds per kind across six
  envelopes each. It scales the radial section by the least edge apothem
  to include narrow sides and flutes. This sweep reached a minimum of
  1.15 mm to the nearest 0.01 mm. Other checks cover welded topology,
  contact, UV area, finish independence and fixed-size shape differences.
- `materials::art::studies` compares projected width with the installed
  mesh and checks the effects of turning an oval vase by 90 degrees.
- `metrics::content::tests::vessel_metrics` checks that archived layouts
  only report the profiles present in their version.
- `objects::fitting_tests::optical::vessel_ -- --ignored --test-threads=1`
  checks calibrated color, semantic and linear depth captures from
  [seeds 467041, 467052 and 467349 at generator 564](fitted_products_and_camera_admission.md#inspection-views-at-generator-564).
  Set `ZV_POTTERY_BOWLS`,
  `ZV_POTTERY_FLASKS` and `ZV_POTTERY_OVALS` to separate PNG paths to
  retain the RGB views.

## Replay and cost

All 264 layouts passed validation, with 18,362 object records, 1,062
people and 198 cameras. Object identities, supports, sizes and poses
matched the generator 471 survey. Changing the camera count in 19 rooms
preserved the full object and human records. The geometry checks found
zero degenerate triangles in either run. The bottom height of every
standalone vessel matched the top height of its support within 0.001 mm.
This compares vertical bounds, without testing every point of contact.

Nine calibrated views at 512 × 352 with 2× SSAA covered a cafeteria,
coworking space and conference room using native software Vulkan.
The check samples every fifth pixel on each axis, requiring matching
semantic labels at that pixel and its four neighbors. It compares the
unprojected depth to the nearest intersection with the installed mesh.
Across 10,455 matched rays the largest per-view 95th percentile error
was 0.0015 mm. Both kinds retain the existing vase label. As with other
glass objects, depth refers to the first surface even where the RGB
image shows the room behind it.

The only new mesh hashes belonged to the 281 individual vessels, 102
bookcases, 22 display cases and ten cabinets. Rebuilding with generator
471 reproduced every saved hash across 665 objects in these categories
and library stacks. The hashes cover material and semantic keys,
positions, normals, UVs and indices.

For the isolated CPU comparison, the fixture replays each standalone
object's seed, size, variant and support with a common finish seed.
Both versions use the same executable with the manifest version selecting
the builder. Six process pairs alternate which version runs first. Each
process discards one warm-up per kind and times six complete sets using
the process CPU clock. Measurements use one low-priority CPU and
optimization level zero for the core library.

| Per set of 281 vessels | Generator 471 | Generator 472 |
| --- | ---: | ---: |
| Triangles | 1,107,512 | 830,560 |
| Vertices | 651,176 | 504,154 |
| Allocation and reallocation calls | 14,434 | 2,552 |
| Cumulative bytes requested | 95,024,528 | 26,937,084 |
| Median of process medians | 162.3 ms | 122.6 ms |

All six pairs were faster, with a median paired reduction of 24.7%.
Including furniture contents, the complete room panel dropped from
156,715,156 to 156,149,404 triangles with the same 140,667 batches.
The isolated mesh timing does not measure total generation or training
throughput. Cumulative allocations do not measure peak memory.
