# Chair and stool contact geometry

Generator 474 uses the installed seat surface to size the hardware underneath
it. This changes rendered geometry and texture coordinates. Use capture-v515
when caching the resulting images. To rebuild a stored manifest with its
original seating, pass the manifest to `objects::build_manifest_object`.

## Why the supports changed

The [room survey](bottle_profiles.md) included 1,719 chairs in 235 rooms.
Among the 213 stools, 70 had a pair of U-shaped runners. On every one, the
lowest metal vertex was 0.43–6.94 mm above the highest rubber vertex. The old
sweep went straight from a long upright to a short floor section. The tangent
at either end of that section leaned toward the upright, flattening the tube.
The error grew as the legs got taller.

The new frame has tangent bends and a straight section between them. Two
concave clips on each side sit on that section and reach the floor. Tube
gauge, clearance above the floor, bend radius and clip length and position
vary together within the space available. The front bar stays at the original
foot position. Uprights tuck inward above the bar under more circular seats.

The old frame also assumed a flat bottom for padded seats. The 35 padded
sled stools had 2.63–10.91 mm of empty space above the upright axes. Their
mounts now follow the actual triangles of the undished underside. On stools
with splayed legs, both ends extend along each leg's axis to engage the pad
and ferrule without moving the circular footrest. Wood and plastic seats use
a continuous normal field around the perimeter and independently sized upper
and lower bevels. The seat caps keep their planar metric UVs.

## Padded chairs

The pan used to stop 1 mm below the lowest point of the cushion. The new
upper surface engages both the main pad and any separate front bolster.
The swivel pan can recede behind the rolled lip. On thin, deeply rolled
pads the pan tapers toward the front while its lower mounting face stays
level. Arm carriers attach to the sides of the rigid pan, outside the pad.
The two parts of a split seat are cut at different places on the same bolt,
with the same grain direction.

The tests in `objects::chairs::seat` and `objects::chairs::stool` intersect
vertical lines with the actual triangles. They include the smallest and
largest stock, the narrowest front bolster, the maximum waterfall drop and
all six arm carriers. They also check winding, glide contact along the floor
run and the height of the bar under a seated person's feet.

## Reproducing the checks

Use the layout, density and camera schedule in the [room survey](bottle_profiles.md)
for seeds 467000–467263. Compare the same installed objects at generator
versions 473 and 474. Include the table finish and interaction target in
each reconstruction. They can affect the frame and arm pads.

* Probe the mesh vertically through the centre of each separate pad and
  15% of the seat width to either side. Measure from the highest point of
  the pan to the lower skin of the cushion, and check that the upper skin
  remains above the pan. The 840 padded chairs included 285 plain seats,
  273 waterfall fronts and 282 split seats. Across 1,122 pads the prior
  gaps were 1.00–3.12 mm. The new pan enters the underside by 0.87–4.00 mm.
  The indexed cushion positions and normals matched the original surfaces.
* Compare the highest point of the leg under each socket with the seat at
  that position. All 218 splayed legs and 280 sled uprights reached their
  seats. The 79 single-pedestal stools retain their existing mounting flanges.
* Check chair bounds against the reserved space. Chair 8 in room 467037
  exercises a narrow executive seat. Its arm bracket needs a narrower
  flange than the standard 14 mm extension.

Run the library tests with
`cargo test --locked -p bevy_zeroverse --features human_motion --lib -- ::objects::chairs:: ::stool_contact_tests::`.
For each optical fixture below, run
`cargo test --locked -p bevy_zeroverse --features human_motion --lib -- --ignored --test-threads=1 --nocapture FILTER`.
Set the gallery variable to a PNG path to save its three close-ups.

| Filter | Room seed | Gallery variable |
| --- | ---: | --- |
| `::optical::fitted_stool_` | 467136 | `ZV_STOOL_FIT` |
| `::optical::fitted_chair_` | 467124 | `ZV_CHAIR_FIT` |

Each fixture captures RGB, semantic labels and linear depth at 512 × 352
with 2× supersampling. It casts rays through the exported pixel centres
at five-pixel intervals inside the chair label. The 95th percentile
depth error against the installed triangles must be below 1 mm per view.
At least 21 samples must also match the seat or lower frame within 1 mm.

On native software Vulkan, 7,096 samples across the six views intersected
the intended chair. The largest per-view 95th percentile error was under
0.0012 mm. Of those samples, 2,871 matched the seat or lower frame within
1 mm, with at least 116 in each view. These are interior depths of visible
surfaces. The separate geometry tests cover the hidden connections.

## Room and mesh results

All 264 rooms passed geometry validation. They contained 18,362 objects,
1,062 people and 198 cameras. Only 1,053 chair and stool meshes changed
across 217 rooms. Every chair stayed within its reserved envelope to
1 µm. The rooms had zero degenerate triangles. In 19 rooms, varying
the requested camera count also reproduced the complete object and human
records. Rebuilding all 1,719 chairs as version 473 matched the previous
hashes of surface keys, positions, normals, UVs and indices.

The construction benchmark reuses the installed objects from the survey,
grouped by three base types for stools and three cushion types for chairs.
For each builder, run one warm-up and five measured iterations per group
on a single logical CPU. Sum process CPU time over the six groups at each
iteration and take the median. Alternate the order of the two builders
over six pairs of processes. The core crate used development optimization
level zero. Allocation counts include reallocations and the byte figures
sum all requested sizes.

| Per 1,053 seats | Generator 473 | Generator 474 |
| --- | ---: | ---: |
| Material batches | 4,611 | 4,611 |
| Triangles | 4,241,714 | 4,259,466 |
| Vertices | 4,105,074 | 4,092,146 |
| Allocation calls | 125,623 | 121,697 |
| Cumulative requested bytes | 490,344,697 | 484,099,587 |
| Median of process medians | 805.31 ms | 738.91 ms |

All six paired runs were faster. The median paired reduction was 9.5%.
The mesh builder reserves its index buffer with the vertex buffers,
copies index ranges directly when their starting offsets agree and skips
identity rotations on translated cushions. The more detailed bends and
glides add 26,880 triangles on the 70 sled stools. The simpler arm
brackets save 9,128 triangles, leaving an increase of 0.0114% over
the 155,862,132 triangles in the complete room survey. These timings
cover CPU mesh construction only. End-to-end rendering and training
throughput were outside this comparison.
