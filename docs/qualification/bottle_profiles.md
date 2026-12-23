# Bottle profiles and closure fit

Generator 471 and capture-v512 change water bottle meshes. Archives through
generator 470 select the previous construction. Regenerate image and geometry
caches when changing generators.

## What was predictable

The survey covered seeds 467000–467263. With zero-based seed offset `i`,
the first 132 rooms use Mixed and the rest cycle through the 33 layout profiles.
The density index is `(i + i / 33) % 3` with integer division and values
0.32, 0.65 and 0.90. Human density cycles through 0, 0.25, 0.60 and 0.85.
Every fourth room starting at offset zero requests three cameras.

There were 181 water bottles across 98 rooms. In 156 of them the narrow
end of the shoulder sat at exactly 87.2% of overall height. In 25 reusable
bottles the cap began below the end of the shoulder by up to 2.58 mm.
Three of the 33 carry loops left less than 14 mm between the inside edges
of their legs.

The fitted design picks the closure first and leaves a straight neck below
its lowest seal. Printed bottles can have ribbed or smooth sides. Clear bottles
have a tamper band and a twist or sports cap. Metal bottles also support carry
loops, recessed buttons and drinking cups. The valve and button are part of
the cap surface. A bonded label takes the place of the underlying outside
wall. The inner wall and liquid follow the same shoulder and rib stations.

The same 181 envelopes produced 54 bell, 46 stepped, 41 sloped and 40
rounded shoulders. Closure counts were 101 twist, 27 sports, 22 carry
loops, 16 cups and 15 buttons. All 20 combinations occurred. Rounding the
neck transition to the nearest 0.1% of height gave 121 distinct values,
up from 14. The most frequent value occurred four times. The narrowest
clearance below a seal was 2.29 mm. Loop openings spanned 25.7–53.4 mm
between the legs.

`objects::audit::program` exposes the fitted dimensions in `mould`. Room
metrics record the installed shoulder and closure independently of the body
stock, including cap diameter, skirt height up to the lid deck and the
height of the throat. The reported cap height excludes any valve or handle.

## Mesh and timing checks

Run the library tests with `cargo test --locked -p bevy_zeroverse --features human_motion --lib`
and the following filters.

- `clutter::beverages::bottle::tests` checks 960 seeds across six size
  extremes. It intersects the installed lids, checks the minimum skirt radius
  between flutes and projects the handle triangles around an 18 mm opening.
  A short, wide bottle can need a taller arch for the same grip thickness.
  The fitted arch reserves 20 mm internally without increasing overall height.
  Separate checks exercise the original caps and compare shapes at unit scale.
- `clutter::beverages::package_tests` checks the printed seam against the
  body vertices and measures the water surface against the inner wall.
- `metrics::content::drinkware` checks coverage and fitted closure statistics.
- For calibrated RGB, semantic and depth captures, use filter
  `fitting_tests::optical::bottle_` with `-- --ignored --test-threads=1`.
  Set `ZV_BOTTLES`, `ZV_BOTTLES_CUP` and `ZV_BOTTLES_SPORT` to distinct PNG
  paths to save the three galleries.

For the CPU comparison, take the bottle seeds, dimensions, variants, IDs and
supports from the survey. Build each group of 181 once to warm the process,
then six times with the core at development optimization level zero. Compare
six pairs of processes, alternating order, on one logical CPU. Count allocation
and reallocation calls, including the requested new size on each reallocation.

| Per group of 181 | Generator 470 | Generator 471 |
|---|---:|---:|
| Triangles | 599,400 | 501,536 |
| Vertices | 403,998 | 363,210 |
| Material groups | 522 | 511 |
| Allocation calls | 18,535 | 3,520 |
| Cumulative requested bytes | 59,181,196 | 19,676,343 |
| Median of the six process medians | 104.24 ms | 90.62 ms |

Five of the six paired runs were faster. These timings cover object mesh
construction and destruction. They do not measure whole-room throughput,
training speed or peak memory.

## Shape diversity and annotation alignment

For product seeds 0–639, start with the same 80 × 250 × 80 mm bottle
envelope and compare within each stock group. Scale each assembled mesh
to unit bounds on all axes and use `objects::audit::descriptor` to trace
six first-surface depth maps at 24 × 24. The distance averages absolute
depth differences over the union of both silhouettes, counting an unmatched
pixel as one. Higher median distance to the closest peer means fewer
near-duplicates by that test. It does not establish downstream model accuracy.

| Stock | Seeds | Median nearest distance, 470 | Median nearest distance, 471 |
|---|---:|---:|---:|
| Printed clear | 213 | 0.02605 | 0.04095 |
| Unprinted clear | 114 | 0.02756 | 0.03901 |
| Metal | 313 | 0.02507 | 0.04144 |

All 264 room layouts passed validation. The replay covered 18,362 object
records, 1,062 people and 198 cameras. Object dimensions, placement,
orientation, variant and support stayed fixed. Only the 181 bottle meshes
changed. Rebuilding those objects at generator 470 matched their prior
material keys, indices, vertices, normals and UVs. No degenerate triangles
were reported. Changing camera count in 19 rooms preserved objects and people.

For the [generator 564 inspection views](fitted_products_and_camera_admission.md#inspection-views-at-generator-564),
use 467118, 467084 and 466181.
The original native software Vulkan captures used 512 × 352 pixels, 2× supersampling
and no sensor effects. Six views covered the carry loop, recessed button
and printed ribs in 467064, a drinking cup and twist lid in 467084, and
the sport valve in 467044. For 4,010 interior samples with a matching
semantic class and a mesh intersection, RGB was finite and depth positive.
The largest per-view 95th-percentile absolute difference between unprojected
depth and the nearest ray hit was 0.00054 mm. This check excludes class
boundaries and measures geometric depth through the calibrated camera.
It does not measure optical refraction accuracy.
