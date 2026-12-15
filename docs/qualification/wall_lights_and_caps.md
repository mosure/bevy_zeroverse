# Wall lights and cylindrical mesh construction

Generator 468 and capture-v509 change the construction of wall lights and
include their optical openings in static reflections. Older manifests retain
their original geometry, area calculation and reflection policy. Regenerate
image caches when switching versions.

## Fixture construction

The previous bracket began 0.8 arm radii in front of the mounting plate.
A slanted end cut can reach behind its centre, but often fell short.
The first section could also enter the shade on its way to the top.
The original bulb and cylindrical diffuser both used the emissive material,
whose luminance assumed a single outward disk.

The arm now starts inside the plate and bends above the housing into the
driver collar. A sampled plate offset, arm reach and bend fit the same
wall bay. The front of the plate, head and optical axis share the installed
rotation. The original fixture dimensions, position, tilt, beam angles,
colour, power and light count remain sampled as before.

Tapered and drum lights can have oval or rounded rectangular sections.
Bell shoulders have a formed neck. Pleats use their folded perimeter for
the texture chart. Open guards have five to thirteen bars. Their cut ends
fit inside the upper and lower plates. The bezel meets the actual polygon
of a flat lens. Its area is the sum of the triangle fan areas. A stationary,
lit fixture uses that same surface for reflection rays. This adds no light
entities, textures or camera passes.

Inspect `objects::audit::program` for the bracket path, housing parameters
and emitting area. The room metrics include bend radius, outline exponent,
emitting area and guard bar counts.

## Population checks

Run the library tests using
`cargo test --locked -p bevy_zeroverse --features human_motion --lib`
with the filters below.

- `arms_enter_the_plate_and_driver` uses product seeds 0–4095 and size
  stream 9892. On the old design 2,019 first arm ends fell short by more
  than 0.01 mm. The largest lower bound on the gap was 6.16 mm. In 161
  cases the old centreline reached a conservative inner ellipse through
  a solid shade. The two checks count different defects and can overlap.
  These are analytic bounds on the old construction. The new checks cover
  plate seating, bend clearance, driver contact and guard stock thickness.
- `fitted_shades_keep_the_lens_sealed` fixes the box at 20 × 30 × 15 cm
  and the finish seed at 17. It checks the actual lens/trim seam, area,
  winding, material count and triangle budget. The comparison uses six
  24 × 24 first-hit depth maps per fixture and normalized distance 0.015.
  The fixed-size test measures shape separation independently of colour.
- `wall_light_reflects_only_its_outward_lens` checks rotated up and down
  lights, switched-off lamps, occlusion limits, misses outside the lens,
  back-face rejection, emitted colour and old manifest replay.
- `cap_centres_and_normals_retain_signed_zero` checks the separate primitive
  optimization against an independent traversal. At a profile pole or flat
  cap the radial terms are zero. Transforming each sign pair once preserves
  the exact signed zeros even at the seam. The specialized path begins at
  eight segments. The test covers 7–64 segments, mirrored and nonuniform
  scales, rotations and both signs of zero.

All 4,096 new brackets passed the seating and clearance checks. The sample
included 934 rounded rectangular housings and every guard count from five
to thirteen. Both versions produced 96 distinct first-surface descriptors
in the fixed-size panel. Triangle count fell from 224,784 to 104,416.
The descriptor measures geometric variety at one resolution. It cannot
measure a downstream model's ability to generalize.

## Room replay

The comparison uses the generator 467 room panel. For each index `i` from
0 through 263, call `IndoorManifest::generate_with_humans` with seed
`467000 + i`. The first 132 requests use `Mixed`. The remaining 132 cycle
through `IndoorLayout::PROFILES` four times in declaration order.

- Furnishing density is `[0.32, 0.65, 0.90][(i + i / 33) % 3]` with
  integer division.
- Human density is `[0.0, 0.25, 0.6, 0.85][i % 4]`.
- Request three cameras for `i % 4 == 0` and zero for the others.

Check layout, people and geometry independently. For each object compare
the class, seed, neighbour flag, size, position, yaw, variant and support.
Hash the material and label keys, indices and floating-point bits of the
positions, normals and UVs in assembly order. Rebuild the wall lights again
with the manifest version set to 467 to check the compatibility path.

All 264 rooms validated, with 1,062 people and 198 cameras. Layout choices,
placement records and placement rejection counts agreed with generator 467.
Only the 148 wall lights changed among 18,362 object meshes. All 148
reproduced their previous hashes when built from the older manifest.
Their material batches went from 622 to 424 and their triangles from
345,072 to 159,432. Across the full rooms, including other geometry,
the reduction was 157,401,166 to 157,215,526 triangles (0.12%). Neither
panel contained degenerate triangles. Repeating 19 rooms with a different
camera count reproduced their object and human records.

## Rendered checks

Run the two native tests with the same library command followed by
`wall_lights_align -- --ignored --nocapture --test-threads=1`. To save
the two RGB strips, set `ZV_GALLERY_LIGHTS` and `ZV_CAFE_LIGHTS` to
separate PNG paths. The tests aim three calibrated pinhole cameras at
installed lights in each room. The gallery is mixed seed 467025. The
cafeteria is seed 467212. Both use 512 × 352 pixels and 2× SSAA.

On software Vulkan, the gallery yielded 1,607 interior samples and the
cafeteria 1,754. At five-pixel spacing the check requires finite RGB, a
matching semantic class at the pixel and four neighbours, and a ray hit
on the specific fixture. It compares linear depth with the nearest triangle
of the actual mesh. The largest per-view 95th percentile error was 0.0014 mm.
This excludes silhouette edges and does not test temporal stability.

## Cost of construction

A separate allocation test built 96 audit fixtures with object seeds
467000–467095 and their normal finish seeds. One warm-up preceded five
measurements using a counting allocator. The counts were constant.

| Wall lights only | Generator 467 | Generator 468 |
|---|---:|---:|
| Allocation and reallocation calls | 10,824 | 4,138 |
| Cumulative requested bytes | 34,884,900 | 13,228,168 |
| Triangles | 224,572 | 104,352 |

The byte count includes reallocations at their requested sizes. It does
not measure peak residency or GPU memory. Allocation and triangle counts
were unchanged for desk lamps, floor lamps, pendants, outlets, bottles,
mugs, chairs, desks and plants in this panel.

The cylinder comparison used both versions of the profile builder in one
optimized process with reused output buffers. Each of 16 pairs alternated
which version went first. Each arm ran 96 repeats of 256 transforms. Before
timing, both versions had to agree on position and normal bits, UVs and
indices. Times are process CPU milliseconds. The last column is the median
of paired changes.

| Profile | Segments | Previous median | New median | Change |
|---|---:|---:|---:|---:|
| Capped rod | 20 | 24.04 | 17.34 | −27.8% |
| Rolled rim with a base | 32 | 105.45 | 85.61 | −15.1% |
| Capped pin | 8 | 11.24 | 9.13 | −18.9% |
| Curved open shell | 32 | 70.47 | 70.25 | +0.4% |

All three capped profiles improved in every pair. The open shell uses
neither specialized path. Its timing varied in both directions. These
measurements cover primitive construction only. No hardware rendering
rate or end-to-end training speedup was measured.

## Room timing and control checks

The initial 96-plant control took 82.09 versus 110.96 ms. Three repeats
of the new binary took 99.15, 93.81 and 80.27 ms. The same meshes and
allocation counts were produced every time. An initial 66-room comparison
gave a 6.68% increase in combined CPU time. The two drivers had different
optimization settings and built different archive controls between timed
sections, so this was repeated with identical driver source and settings.

For the matched comparison use the room recipe above with 66 requests,
first 33 mixed and then one pass through the 33 explicit layouts. Measure
process CPU time in manifest generation and in each object build. Exclude
hashing, the extra archive controls, validation, lighting and rendering.
The core used optimization level zero and the driver level one. Run on one
core in the order 468, 467, 467, 468. Each version reproduced its room
records and all 4,452 mesh hashes from the first comparison.

| Work | 467 total ms | 468 total ms | Change |
|---|---:|---:|---:|
| 337 plants | 316.47 | 318.10 | +0.51% |
| 35 wall lights | 42.80 | 11.18 | −73.88% |
| All object meshes | 2,242.41 | 2,176.35 | −2.95% |
| Layout including people and cameras | 4,896.72 | 5,058.90 | +3.31% |
| Layout and object meshes | 7,139.13 | 7,235.24 | +1.35% |

Totals average two runs per version. The combined runs took 7.57, 7.42,
6.85 and 6.90 CPU seconds in execution order. The difference between the
two controls exceeds the mean difference between versions. The median
paired change in combined time was −0.12%. Only the local fixture cost
reduction was large and consistent across the room comparisons.
