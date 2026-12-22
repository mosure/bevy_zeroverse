# Woody foliage, attachment and replay

Generator 473 and capture-v514 change rubber plants, umbrella plants,
branching ficus and leafy shrubs. The same builders supply pots, planting
beds and exterior gardens. Archived manifests through 472 retain their
previous geometry. Regenerate derived images and mesh caches when switching
generators.

## What the mesh survey found

The [264-room survey](bottle_profiles.md) contains 1,393 plants. Of these,
302 in 161 rooms use the four woody forms. The 71 rubber plants and 64
umbrella plants each started all their stems at a single point. Their tallest
stem always reached 84% of the available height. The 82 shrubs always
reached 85%. The 85 ficus plants had variable trunks but a fixed upper
limit on their branch tips.

The new construction fits stem positions and thickness to the soil opening.
Shoots rise past the lip before spreading. Shrub roots retain the angular
order of their branches. An intermediate version with separate root
centers still had 33 pairs of overlapping circular bases in 24 shrubs.
Spacing the actual radii cleared all 33 pairs. The 408 stems on rubber and
umbrella plants have 408 distinct bases across their respective pots.

Maturity influences the upper shoot limit. The construction record exposes
`woody_habit`. Per-species metrics record the highest shoot tip above the
soil as a fraction of live height. For shrubs and ficus, the lower parameter
is the lowest shoot tip in the same units. For canes, it places the first
leaf node along the two exposed stem segments, measured in segments with
linear interpolation within each one.

## Leaflet intersections and silhouette

Every one of the 759 previous umbrella clusters had equally spaced tip
azimuths within 0.0001 radians. In 750 clusters, leaflets crossed after
leaving their common attachment. The survey grouped blades by their first
vertex and tested edges against triangle interiors in both directions,
excluding hits within 0.8% of the reserved width from the junction.

The new clusters share a tilted plane with five to nine individually
oriented leaflets. Each leaflet widens inside its share of the gap to its
neighbors. Curvature and edge fold act along the common plane normal.
Blades that approach the rim or canopy limit shorten uniformly around their
attachments. None of 736 clusters had equally spaced tips or intersections
in this test. The bound applies within a cluster. Leaves on different
branches can still overlap.

The fixed-size test uses 48 seeds per species. It counts occupied cells
in a 64 × 64 projection of curved leaf triangles over the reserved width
and height above the rim. Side coverage averages two orthogonal elevations.

| Species | Top, 472 | Top, 473 | Side, 472 | Side, 473 |
| --- | ---: | ---: | ---: | ---: |
| Rubber | 21.2% | 27.9% | 15.6% | 19.0% |
| Umbrella | 25.9% | 40.1% | 11.3% | 19.4% |
| Ficus | 26.8% | 27.8% | 17.3% | 16.8% |
| Shrub | 28.9% | 32.6% | 25.8% | 28.7% |

Seven previous rubber fixtures and nine shrubs had leaf vertices below
rim height. All 192 fitted crowns cleared the rim. This checks vertical
clearance, including leaves extending outside the pot.

## Construction cost

The builder reserves the two foliage buffers separately from the planter,
draws branch foliage from a stream per crown and uses lighter cross
sections on small stalks. Each blade still has 23 vertices and 28 triangles.

Six pairs of single-core processes alternated the order of the 472 and 473
builds. Each rebuilt all 302 plants from their installed seeds and dimensions.
We summed process CPU times across the four species for each repetition,
discarded one warm-up and took the median of five. The development build
used optimization level zero for the core and level one for dependencies.

| Per 302 plants | 472 | 473 |
| --- | ---: | ---: |
| Median of six CPU times | 286.0 ms | 263.6 ms |
| Allocation and reallocation calls | 58,057 | 13,310 |
| Cumulative requested bytes | 194,888,700 | 90,423,934 |
| Triangles | 1,697,210 | 1,604,174 |
| Material batches | 1,936 | 1,938 |

The median of the six paired time changes was −9.0%. Four pairs improved.
The byte counts sum allocation requests over time. These measurements
cover CPU construction only. They cannot establish end-to-end rendering
or training throughput.

## Room validation

The 264 rooms contained 18,362 objects, 1,062 people and 198 cameras.
Placement records matched for all objects. Changes to object meshes were
confined to the 302 plants and two planting beds. Rebuilding 1,784 objects
at version 472 matched their previous mesh fingerprints, including surface
keys, vertices, normals, UVs and indices. The sample covered all plants,
planting beds, cabinets, bookcases, library stacks and display cases.
All 264 rooms passed geometry validation with zero degenerate triangles.

A separate comparison of the architecture assemblies found changes to the
exterior bark and two leaf batches in 201 rooms. All other architecture
batches matched. The total reduction of 287,272 triangles across the
264 rooms includes 93,036 from the 302 plants, 704 from planting beds and
193,532 from the exterior vegetation. Those differences account for the
entire change in each room's triangle count.

## Reproduction

Run the plant tests with
`cargo test --locked -p bevy_zeroverse --features human_motion --lib -- ::procedural_indoor::plants::`.
The fan test checks every emitted vertex against all competing tip directions
in the tilted plane. The stem test measures actual cap radii and checks the
shoot limits, leaf UVs and clearance in 384 floor and tabletop fixtures.

For the native optical tests, run each filter separately with
`cargo test --locked -p bevy_zeroverse --features human_motion --lib -- --ignored --test-threads=1 --nocapture FILTER`.
Set the indicated environment variable to a PNG destination for a gallery.

| Filter | Room seed | Gallery variable |
| --- | ---: | --- |
| `::optical::woody_studio` | 467036 | `ZV_WOODY_STUDIO` |
| `::optical::woody_office` | 467044 | `ZV_WOODY_OFFICE` |
| `::optical::woody_lounge` | 467142 | `ZV_WOODY_LOUNGE` |

The tests capture RGB, semantic labels and linear depth at 512 × 352
with 2× supersampling. Rays from the reported calibration must match the
installed plant mesh. A second check counts rays hitting actual foliage
within 0.15 mm of the recorded depth. This prevents the pot or trunk alone
from satisfying the visibility check.

The original native software Vulkan run used lounge 467200. The
[generator 564 fixture](fitted_products_and_camera_admission.md#inspection-views-at-generator-564)
selects supported woody plants in lounge 467142.
The original run checked 10,741 labeled plant samples over
nine views. The largest per-view 95th percentile depth error was 0.00242 mm
rounded up. Of the sampled rays, 8,512 matched visible foliage within
0.15 mm, with at least 168 per view. Hardware GPU performance and browser
rendering were outside this run.
