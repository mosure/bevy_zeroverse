# Approaches to an entrance

Generator 478 fits manual controls and exit signs to the doorway, standing
area and finished ceiling. The choice of sign direction uses a clear walk-up
in the room. No camera in the training rig participates. Wall signs still
face inward. Suspended signs can also face a diagonal approach or two
opposing aisles, provided both approaches to a transverse sign are clear.
The two faces use a half turn so lettering reads correctly from each side.

## Matched entrances

Use seeds 467000 through 467791. For index i starting at zero, use Mixed
for the first 132 of every 264 rooms and cycle through the 33 named layouts
for the other 132. Index density [0.32, 0.65, 0.90] by
`(i + i / 33) % 3` with integer division and attendance [0, 0.25, 0.60,
0.85] by `i % 4`. Request zero cameras so admission cannot select the
population. Compare the two generator revisions with identical inputs.

| Observation | 477 | 478 |
| --- | ---: | ---: |
| Manual stations | 683 | 710 |
| On the positive-X side of the door | 497 (73%) | 367 (52%) |
| Installed on a return wall | 1 | 47 |
| Exit signs, all supports | 743 | 744 |
| Suspended signs | 217 | 167 |
| Facing an oblique or transverse approach | 0 | 33 |
| Suspended lower edge, median | 3.28 m | 2.87 m |
| Suspended lower edge, maximum | 7.47 m | 3.61 m |
| Signs above 5 m | 20 | 0 |

All doors and all common fixture seeds matched. The new sampling retains
a preference for the latch side on handed doors. A station requires a
clear operator position and line of approach, so neither side is guaranteed.
If there is insufficient headroom, no usable mounting surface or too long
a suspension, the sign can return to the header.

An independent vertical triangle query sampled the centre, edge midpoints
and near corners of each canopy pad at 98% of its width and depth. Nine
of 30 suspended signs on ceiling grids previously missed the actual
surface by more than 2 mm somewhere on a pad (369 points, worst 6.22 mm).
All 252 points on the 18 remaining grid installations matched within
0.001 mm. The check includes the actual tile relief and flush cuts.

## Image checks

Run the library tests matching `layout::equipment::services`,
`objects::equipment::signals` and `architecture::ceiling::field`. Run
the two ignored tests under `services::exits::optical` individually
with `--ignored --nocapture --test-threads=1`. Set `ZV_ENTRY_PNG` to
a separate output PNG for each. Restaurant 467152 tests a diagonal approach
and a control on a separate wall. Lounge 467662 sees opposite sides of the
same sign. In six 576 × 352 software Vulkan views, the 99th-percentile
depth error at visible semantic interior samples stayed below 0.001 mm
against the triangles of the relevant object. Edges are excluded from
that measure.

## Construction cost

The front silhouette and side walls of each legend are triangulated
once and shared at normalized scale. The raised artwork slightly
penetrates its backing. The figure uses the same scale on both axes,
while the arrow spacing and outer margins vary with the available space.

Take manifests for the first 132 rooms and each additional room with
a ceiling grid. Build the same 165 fitted signs with each version of the
artwork, alternating order. A single-core development build took a median
30.36 ms for the old construction and 22.24 ms for the new one over
12 measured repeats after warm-up. Total geometry fell from 137,716 to
117,827 vertices and from 92,720 to 86,253 triangles, with 588 material
parts in both cases. This measures sign construction in isolation.
