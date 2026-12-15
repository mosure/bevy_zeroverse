# Procedural hair cuts and supported long grooms

Indoor people retain the `burn_human` Anny surface and skeleton. Hair now includes
long straight, wavy, curly and layered falls, asymmetric bobs, braids, twin braids,
high and low ponytails, locs, buns, pixie cuts and shorter grooms. Continuous cut
and grooming parameters change silhouettes within these topologies. The archived
galleries below show generator 26. Their source, audits and model artifacts are
recorded together. [Original qualification receipt](https://github.com/mosure/bevy_zeroverse/blob/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/hair_quality/receipt.json)

![Long cuts on the same Anny female-anchor body, front](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/hair_quality/final_long_portraits.jpg)
![The same cuts, rear](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/hair_quality/final_long_rears.jpg)

![Fitted twin-tail bases and cohesive loose-hair coverage](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/hair_quality/attachment_and_fall.jpg)

These fixtures fix the Anny female shape anchor at 0.95, source person seed 0,
body proportions, palette, pose and continuous grooming program, and vary the
cut topology. Review cameras frame each groom's actual bounds at a fixed 32-degree
field of view; these are appearance comparisons, not matched camera calibration
experiments. Alternating glasses are deliberate review coverage. Original
640×640 PNG pixels and serialized appearances accompany the receipt.

## Construction and motion

From generator 421, loose cuts fit their roots to horizontal sections of each
wearer's Anny scalp. Bobs and loose lengths form a closed surface along seeded
guides, with a varying hem, millimetre-scale ridges and metric fibre coordinates.
Locs retain separate rounded sections. The nape and each shoulder guide the
fall locally. Below a contact the free ends can hang past the narrowing waist.
Moving wearers have extra clearance where the neck and torso influences overlap.

From generator 422, the rear and each temple have their own seeded groups of
guides. Neighbouring groups share a continuous surface at the scalp and part
at different heights. Their widths, turn direction, curl pitch and tip lengths
vary within a haircut. Cut lines range from nearly level to a graduated U or
V, and an asymmetric bob can wear its longer side on the left or the right.
Face-framing pieces spread over the collar, jaw-length bobs turn in at the
nape, and locs vary in diameter, bend and length around the head. Sparse
flyaways on wavy and curly cuts grow from the parent lock and share its
skinning and fibre coordinates. The exposed outer hairs blend into the
crown's shading near their roots and retain the shape of each lock below it.

From generator 423, bobs and loose straight, wavy, curly and layered cuts
share one fibre direction and texture phase from the crown through the roots.
Below the nape, texture distance follows the curved length of each lock.
Where a lock touches the crown, its outer fibres inherit the shading normal
of the wearer's fitted hair surface. A millimetre-scale transition restores
the lock's own shading as it leaves the head. Both operations run during mesh
construction and use the existing hair material and skinning.

With the same people, cameras and lighting in rooms 544 and 553, the mean
brightness difference across 1,516 visible crown-to-length pixel edges fell
from 7.49 to 2.42 on the 8-bit sRGB luma scale. The six views cover a layered
cut, long curls and an asymmetric bob. All 54,917 visible ponytail control
pixels in two additional views matched the previous generator exactly.

Generator 424 gives buzz cuts a seeded clipper taper. Side parts, swept cuts
and pixies without a fringe have a 56% chance of wearing one. The guide can
sit low or high, drop behind the ears, and keep a shorter or longer guard at
the nape. Both the fibre height and the amount of scalp showing through use
that guide on the wearer's shaped head. Buzz cuts use fine, opaque stubble.
Combed cuts retain directional fibres on top. A receding hairline or thinning
crown can coexist with either finish.

In matched 320-pixel rear portraits, the median four-pixel luminance step
across the nape fell from 30 to 6 for the buzz cut and from 71 to 18 for the
swept cut. For each of the 48 central columns this measures the strongest
step between rows 178 and 234 in 8-bit sRGB luma. The review command below
reproduces both subjects with `--seed 38 --hair-start 0 --people 5`.

Four furnished-room views of two seated coworkers in seed 550 agreed with
the projected hair mesh at 4,004 visible probes. All probes carried the person
label. The largest per-view 95th-percentile depth error was 0.002 mm. Changing
only the side and nape pigment in a second exposure changed 39,235 person
pixels while the calibration, camera transforms, depth and labels matched.

Generator 425 divides the hair between twin braids. One side receives
42–58% of the nominal cross-sectional area and the other receives the remainder.
The thinner bundles have correspondingly closer crossings. Each braid
starts inside its wearer's fitted scalp, leaves in the direction of the
gather, and turns downward. Three flattened locks alternate over and under.
Crossing spacing can tighten or loosen along the length. The same three
locks continue through the tie into staggered free tips. The nominal loose
length is 2.2–7.5 cm before fitting it to the wearer's cut.

The braid pattern is recorded with the person's hair tie. A saved tie
without this field replays its original geometry. The existing hair
material, person label and head/torso skinning apply to the entire plait.
A rear and profile comparison can be reproduced with
`--hair-views --standing --hair-start 13 --people 3 --seed 38 --size 448`
in the review example below.

In that 448-pixel rear view, the two braids measure a median 32 and 31 pixels
wide across rows 300–340, down from 37 and 39 on the same wearer and camera.
The measurement counts the two dark hair silhouettes against the purple
shirt in columns 90–324, with a maximum sRGB channel value below 110.
Across three tie heights on each style, the measured root-to-scalp distance
changed by less than 0.001 mm during the head-turn fixture.
In furnished coworking room 566, all 5,992 visible braid probes carried
the person label, including the portions visible through a chair back.
The largest per-view 95th-percentile depth error was 0.002 mm.

Generator 426 fits buzz cuts, side parts, swept cuts, pixies and short tight
curls around each wearer's ears. The ear's attachment, outer rim and lobule
locate the sideburn and guide the cut back towards the nape. The sideburn
tip sits 18–78% of the way from the top of the ear towards the lobule before
a small left/right adjustment. Root width, tip width and the gap above the
ear vary separately.
The fitted edge belongs to the opaque scalp mesh and follows the head during
motion. Each new cut records its settings in `hair_program.temple_cut`.
Saved appearances that omit this field replay their earlier contour.

The native comparison uses the same camera transforms and calibrations in
48 front, profile and rear views of 16 people. All nine isolated control
views of the asymmetric bob and the two braided cuts matched byte for byte.
Across six shaped bodies wearing all five short cuts, the 60 sideburn tips
landed a median 0.50 mm from their intended heights (maximum 6.47 mm).
At 540 points on the ears, the smallest measured vertical gap was 2.06 mm.
In furnished room 550, all 4,109 visible hair probes in four views carried
the person label. The largest per-view 95th-percentile depth error against
the projected hair triangles was 0.002 mm.

Generator 427 fits bangs between the visible edge of the displaced scalp and
the tops of the wearer's fitted brows and spectacles. Straight bangs vary in
fullness and end width. A side-swept fringe bends across the forehead, while
a curtain fringe divides at the wearer's part and opens towards the temples.
Neighbouring sections join across the forehead. Only the part and sampled
notches open the surface, and their edges have thickness in profile. The
fringe follows the head during motion. The fit runs once per mesh. Its settings
are recorded in `hair_program.fringe_hem`. An appearance saved without that
field replays the earlier fringe.

All sampled sections were present on 192 naturally generated wearers, split
equally between straight, swept and parted fringes. On four matched heads, a
long fringe covered 1.6–2.3 times the forehead area of a short fringe. The
smallest gap above the brows or glasses in those fixtures was 1.7 mm. In
coworking room 549, all 3,303 visible fringe probes in four front and oblique
views had the person label. The largest per-view 95th-percentile difference
from the independent depth projection was 0.001 mm, rounded to the nearest
micrometre. On eight affected adults, the median uncached dressed mesh build
took 99.2 ms per person, down from 105.3 ms across seven alternating warm
batches on two CPU cores.

To reproduce the furnished capture, set `ZEROVERSE_FRINGE_PNG` to an output
PNG path and run `cargo test --lib --features human_motion combed_and_parted_fringes_match_the_captured_person_depth -- --ignored --nocapture`.

Generator 428 samples how a bun is tied. A wound bun coils a lock around
the gather and tucks the end underneath. A folded bun lays the lock across
itself and returns the end to the base. Both vary in fullness, width relative
to height, tilt and winding direction. The lock sits against the underlying hair and narrows around tight turns.
Its fibre texture follows distance along the strand. The cushion and lock
share the existing opaque hair mesh, material and head binding.

The choice is stored in `hair_program.tie.bun`. Saved ties that omit it
replay the previous shell. The metrics export counts wound and folded buns
and records the sampled fullness, aspect, turns or crossover on wearers.
Among 512 seeded bun wearers, 273 wore wound buns and 239 wore folded buns. The geometry
regression checks root burial, support along the winding, concealed tips and
outward triangle winding at both ends of the supported bundle-width range.

In furnished coworking room 543, all 4,042 visible bun probes across four
views matched the person label. The 95th-percentile depth error was below
0.001 mm in each view. The two constructions use 1,152 triangles per bun.
In seven alternating warm batches of eight adults, the median uncached
dressed mesh build took 85.6 ms per person with the earlier shell and
86.1 ms with the new construction, using two CPU cores.

To reproduce the furnished-room depth and semantic check, set
`ZEROVERSE_BUN_PNG` to an output path and run
`cargo test --lib --features human_motion dressed_bun_matches_the_captured_person_depth -- --ignored --nocapture`.

Generator 429 gives locs three staggered root heights on the wearer's fitted
scalp, with a shorter row beneath the rear layers at the nape. The nominal
shaft diameter ranges from 8 to 19 mm. A finer gauge
puts more sections on the same head. Individual locks differ in diameter,
bend and length within a shared cut. Rear sections turn behind the ears,
and the temple sections can fall over either shoulder. Rounded tips have
their own mesh rings, including on long cuts.

The archive stores the cut in `hair_program.loc_cut`. Its absence retains
the earlier groom. Metrics record nominal shaft diameter, length below the
nape before layering, layer strength and tip taper. In 1,024 seeded cuts,
252 had up to 9 cm below the nape, 480 had 9–25 cm and 292 had over 25 cm.
The geometry shares the person's hair mesh and material. Movement uses the
existing head and torso skinning and the fitted garment surface.

In four calibrated views of a seated wearer in coworking room 543, all
23,630 visible loc probes had the person label. Per-view 95th-percentile
depth error rounded to at most 0.001 mm. Across 74 sampled seated and walking
poses, the root rings tracked the head and the rear locs cleared the tested
garments. On eight loc wearers, median uncached dressed-mesh construction
took 107.2 ms per person with the earlier cut and 108.2 ms with this one
over seven alternating warm batches on two CPU cores.

To reproduce the furnished-room RGB, depth and person-label check, set
`ZEROVERSE_LOCS_PNG` to an output path and run
`cargo test --lib --features human_motion sectioned_locs_match_the_captured_person_depth -- --ignored --nocapture`.

Ponytails leave the fitted tie in its outward direction and turn downward
while changing thickness. Plaits retain three interwoven bundles.
Bangs follow the fitted upper forehead. Each modern
cut uses the wearer's seeded frontal peak and temple recession.
Short cuts vary hairline, side taper, part and crown volume. In the Afro and
tight-curl cuts, the sampled curl radius limits how far overlapping tufts rise
from the scalp. A submillimetre fibre normal map adds texture inside each tuft.

For a matched front, profile and rear review, run
`cargo run --example review_humans -- out/hair-review --hair-views --standing --people 1 --seed 59 --hair-start 8`.
Omit `--hair-start` to keep the naturally sampled style. The example writes
lossless RGB, the fitted person's parameters, mesh counts, camera calibration
and visible person-pixel counts. Camera framing follows the head and the
recorded cut length so a geometry change can be compared with identical optics.

The furnished-room regression independently projects the seated and standing
wearers' hair into four views of seed 544 and checks its visible surface against
the exported person labels and metric depth. The motion regression checks the
dressed back during 960 poses across 12 wearers walking, reaching, bending
and turning their heads. It checks every rear-length vertex below the neck
against the posed torso and collar. A 20 mm penetration and an isolated
collar face serve as positive and negative controls. All 960 sampled poses
cleared the dressed back in this cohort. The moving nape reserves
extra clearance where head and torso influences overlap. A separate four-view
regression checks long curls and bob ends on naturally sampled occupants.

All additions use opaque geometry with metric fibre UVs, welded wrap normals
and tapered closed ends. There are no alpha-card fringes. The scalp chart has a
regular tangent frame at the crown; a longitude singularity had caused a bright
anisotropic zigzag. Collapsed scalp/hairline triangles are excluded during
construction. Separate neutral albedo, normal and spatial roughness maps,
directional dielectric reflection and independently sampled pigmentation retain
the existing shared scene texture bank.

Scalp and temple roots follow the head. Supported lower lengths smoothly blend
toward the torso, using the same height-based weights in static construction,
GPU skinning and annotation deformation. This prevents head rotations from
swinging an entire long fall through the chest or shoulder. It is a supported
groom approximation, without physical strand dynamics or cloth/hair collisions
solved each frame. Placement reserves conservative hair envelopes, and motion
admission checks the dressed geometry at generated and interpolated poses.

Each person has one hair mesh, irrespective of lock count. Fibre atlases are
shared. A clipper taper or partial scalp coverage uses one 128×128 opaque
pigment chart per wearer (85.3 KiB including mips), baked once during room
preparation. Both effects share the chart when worn together. Static actors
do not initialize motion generation. Motion prepares
the groom once and updates bones during playback. A controlled throughput
comparison was not run on the shared training GPU.

![Independent natural-pose female-anchor appearances, front](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/hair_quality/final_varied_portraits.jpg)
![Their rear silhouettes](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/hair_quality/final_varied_rears.jpg)
![Short and tied cuts on the controlled body](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/hair_quality/final_short_portraits.jpg)
![Short and tied rear coverage](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/hair_quality/final_short_rears.jpg)

The independent fixtures use source seeds 16–23 with natural sampled poses;
their styles are forced for coverage. These fixtures are isolated review people,
not generated furnished-room layouts. Scene-level correctness and distribution
measurements below use unmodified sampled people.

## Sampled space

`appearance.hair_program` is serialized and replayable independently of the
body/palette sampling stream. It includes free drop, layers, spread, sweep,
wave length, curl radius, clump width, bangs, tie height and sparse flyaways.
Existing cap length, part, volume, hairline and grey controls remain active.
Style IDs 0–7 retain their previous meanings; 8–18 add new topologies. Style
sampling covers all 19 types independently of the sampled body shape.

A consecutive 256-room cohort, seeds 0–255, at furniture density 0.65 and human
density 0.7 contains **1,328 people** and all 19 hair types, with 49–91 instances
per type. All rooms pass layout, clearance and actual construction checks.
The [metrics](https://github.com/mosure/bevy_zeroverse/blob/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/hair_quality/metrics.json) export named style counts,
continuous control histograms and the existing placement heatmaps. Metrics schema
15 and generator identity 26 describe this cohort.

![Hair type coverage and continuous controls](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/hair_quality/distributions.png)

| Sampled control | P05 | Median | P95 |
|---|---:|---:|---:|
| Free drop, m at reference stature | 0.183 | 0.348 | 0.537 |
| Layer fraction | 0.142 | 0.471 | 0.812 |
| Spread factor | 0.880 | 1.062 | 1.257 |
| Sweep | −0.582 | −0.014 | 0.583 |
| Wave length, m | 0.119 | 0.198 | 0.281 |
| Curl radius, m | 0.0072 | 0.0164 | 0.0259 |
| Clump width, m | 0.0097 | 0.0158 | 0.0215 |
| Tie-height fraction | 0.207 | 0.480 | 0.748 |

These are sampled control distributions, including fields inactive for some
styles, such as free drop on a buzz cut. Actual lengths depend on stature,
topology, layering and pose. Selector counts and numeric variance do not measure
perceptual distances, effective dataset entropy or 10M-sample learning utility.

## Native rendering and annotation checks

Actual construction of the 256 rooms produced **153,792,941 triangles**, with
zero faces flagged by the geometry audit's degeneracy tolerance. The
[per-seed audit](https://github.com/mosure/bevy_zeroverse/blob/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/hair_quality/geometry_audit.json) retains the raw counts.
This is bounded seed coverage, not a guarantee for every possible parameter set.

Eight consecutive rooms, seeds 0–7, were captured from three 512×512 views each
with native Auto quality, shadows, SSAO, bloom, diffuse GI and specular transmission
retained. No rooms or views were selected by image quality. All eight rooms show
some person pixels, which does not establish visibility of every individual.
The 24 views contain 8–15 semantic classes each.

![Consecutive production rooms](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/hair_quality/rooms_0_7.jpg)
![Aligned RGB, semantic, depth, normal, position and co-visibility for room 1](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/hair_quality/annotations_1.jpg)

Worst per-view reprojection P99 is **0.00246 pixels**; depth/position P99 disagreement
is **2.87 µm**, and maximum normal-length error is **2.39×10⁻⁷**. Camera pose export
matches exactly in these captures. Directed rendered peer visibility has
P05/median/P95 of **0.210/0.615/0.829**. Captures use direct float32 annotations.
[Capture checks](https://github.com/mosure/bevy_zeroverse/blob/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/hair_quality/room_capture_checks.json) retain the
renderer, alignment, scene bounds, person pixel counts and co-visibility results.

The real-model motion probe planned 64 consecutive rooms, then generated two
consecutive scenes with up to two actors each. Three clips were admitted;
one requested actor remained static because no collision-free behavior fit the
available space. Admitted styles include long straight hair and locs. Cached
ARDY/Llama artifacts loaded once across the two generated scenes.

Twenty views cover two cameras at five synchronized scene times per room with
RGB, semantic, depth, normal and optical flow. No expected valid static flow
pixels were missing; worst static-flow reprojection P99 is **0.00417 pixels**.
Only room 1 shows moving-person pixels, with 332 over its sampled views. This
small motion probe checks admission and annotations, not close-up temporal hair
quality. Rejections and kinematics are retained in the receipt.

![Admitted motion in room 1, both cameras at five times](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/hair_quality/motion_1.jpg)

The final core suite passes **239 tests**, with three explicit qualification
tests ignored. Strict workspace/all-target Clippy and the motion-enabled WebGPU
viewer compile pass. A browser runtime review was not repeated. The upstream
`burn-cubecl` future-compatibility notice remains separate from Clippy results.
This local source uses the existing wgpu-core/wgpu-hal 29.0.4 patches recorded
in its provenance; it is not registry-only or release qualification.
The tied-root regression spans two head-size envelopes, five tie heights,
two scales and all five tied cuts; full Anny construction tests additionally
cover every cut on male/female shape extremes. The capture engine records
`hair=5` for this attachment and loose-mass construction.

## Reproduction

Run from the repository with the bundled Anny reference installed. Motion uses
the existing model loader/cache; the first uncached run can download its models.

```sh
cargo test --lib --features human_motion
cargo clippy --workspace --all-targets --features human_motion -- -D warnings
cargo check --target wasm32-unknown-unknown --no-default-features \
  --features web,human_motion --bin bevy_zeroverse
cargo run --release --example review_humans --features human_motion -- \
  out/hair_review/long --female --standing --hair-start 8 --same-person
cargo run --release --example review_humans --features human_motion -- \
  out/hair_review/short --female --standing --hair-start 0 --same-person
cargo run --release --example review_humans --features human_motion -- \
  out/hair_review/varied --female --hair-start 16 --seed 16
cargo run --release --example indoor_validate --features human_motion -- \
  --seed 0 --audit-seeds 256 --audit-geometry --cameras 3 \
  --width 512 --height 512 --renders 8 --human-density 0.7 \
  --labels --co-visibility --no-raw --asset-root "$PWD" \
  --output out/hair_review/rooms
cargo run --release --example motion_validate --features human_motion -- \
  --seed 0 --seeds 64 --render-seeds 2 --flow \
  --policy '{"fraction":0.8,"max_actors":2,"frames":120,"batch_size":2,"max_attempts":2}' \
  --output out/hair_review/motion
```

Hair remains visibly synthetic in closeups: cap shading, regular aggregate locks,
fine curls and flyaways need further physical/perceptual qualification. There is
no calibrated strand BSDF, multiple fibre scattering or dynamic grooming solver.
The galleries are renderer outputs, without generative-image enhancement.
