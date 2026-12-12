# Worktop edges and support

Generator 475 changes the visible edge of single-piece desks, dining tables,
coffee tables and side tables. Use capture-v516 for the resulting images.
The exterior outline, mounting plane, working height and placement rules stay
the same. Joined conference and row tops, classroom desks, slatted garden
surfaces and draped tables keep their own construction.

## Why a millimetre measurement matters

Placement reserves 12 mm at the edge of a top before applying the caller's
margin. Scaling a whole outline inward by one factor used to remove much
more working surface at the ends of long tables than along their sides.
For example, desk 8 in room 467100 lost 28.20 mm at one end. A point just
inside the placement allowance could sit beyond the level face.

The new mesh offsets each supporting line by the same distance in metres.
At a tight corner the deepest ring retains at least a quarter of the
shortest affected segment. The material influences the choice of chamfer,
roundover or undercut. Each profile has a separately fitted lower edge.
The diagnostic object program reports the fitted dimensions in
`worktop_profile`. The original `edge_bevel` controls the available cut.

The top and backing meet along one ring. This removes two hidden horizontal
faces and closes the perimeter between the two finishes. The top chart
continues over exposed slab and foil edges. Timber lips and bonded strips
follow the perimeter. Where a veneer seam reaches the edge, both adjoining
sheets and the rim reuse its exact position. The cut clears vertices on
both sides, including the near-symmetric corners of desk 15 in room 467088.

## Installed objects

The [264-room survey](bottle_profiles.md) produced 718 single-piece desks,
83 tables, 189 coffee tables and 93 side tables. For each edge of each
outline, project the vertices of the horizontal top triangles onto the
outward unit normal. Subtract their maximum projection from that of the
outline edge. Take the largest such difference per piece.

| Level face measurement | Generator 474 | Generator 475 |
| --- | ---: | ---: |
| Median largest inset | 12.41 mm | 4.15 mm |
| 95th percentile | 21.19 mm | 9.32 mm |
| Largest inset | 30.62 mm | 11.45 mm |
| Pieces exceeding 12 mm | 572 | 0 |
| Triangles on the hidden join | 138,624 | 0 |

The length bias was visible across rooms. Among the 353 pieces with a
long-to-short side ratio of at least 2, the median largest inset fell
from 14.07 to 4.02 mm. For the remaining 730 it fell from 11.65 to
4.27 mm. The sampled furniture dimensions were unchanged.

The unselected room sample covered every material and edge pairing. The
5th, 50th and 95th percentiles of fitted upper edge width were 1.45,
4.15 and 9.32 mm.

| Material | Chamfer | Roundover | Undercut |
| --- | ---: | ---: | ---: |
| Wood | 197 | 377 | 214 |
| Plastic | 35 | 40 | 15 |
| Ceramic | 62 | 21 | 25 |
| Concrete | 55 | 23 | 19 |
| Total | 349 | 461 | 273 |

All 3,124 directly supported non-cable items on these tops fit in both
runs. Transform each item's base vertices into its parent's frame and
measure the signed distance from the convex hull of the flat face. Of
234,971 contact points, the closest to the edge had 10.45 mm clearance
before and 23.22 mm afterward. For the rectangular footprint corners the
minimum rose from 7.89 to 15.48 mm.

Of 18,362 object meshes, only the 1,083 single-piece tables and desks in
160 rooms changed. All 1,217 table and desk meshes rebuilt with generator
474 matched the previous binary by material key, indices, positions,
normals and UVs. The two runs agreed on placement and support assignments.
Changing the camera count in 19 rooms preserved all objects and people.
The complete survey passed layout, human and geometry validation, with
zero degenerate triangles and 140,669 material batches in each run.

## Regression checks

Run `cargo test --locked -p bevy_zeroverse --features human_motion --lib objects::tables`.
The edge tests check paired oriented edges across material boundaries,
triangle winding, UV area, the level surface area and the inset of every
edge. The first 192 desk seeds are tested in three sizes. The test then
looks for any missing material and edge combination. Seed 304 covers
plastic with an undercut. This targeted set is separate from the frequency
counts above.

To repeat the installed profile count, use the same command with filter
`installed_worktops_have_closed_edges_and_varied_profiles` and append
`-- --ignored --nocapture`. This check builds the same furniture without
requesting cameras. For the native optical fixtures, run each of
`timber_rim_and_veneers`, `ceramic_rim_and_wrap` and
`raised_desks_in_open_office` with the same flags.
Set `ZV_TIMBER_EDGE`, `ZV_CERAMIC_EDGE` and `ZV_DESK` to separate PNG paths
to save the views.

The two 512 × 352 views per desk in rooms 467100 and 467105 use 2×
supersampling. They look along the rim from above and below the working
height. Two 384 × 288 views in room 450005 check the mounts and feet of
raised desks. All six software Vulkan views passed. At every fifth pixel
in each direction, the test selects interior desk labels and intersects
rays from the exported calibration with the installed mesh. Across 7,864
sampled depth comparisons, the largest per-view 95th percentile error was
0.0027 mm. In the close-ups 2,031 samples matched the rim within 1 mm,
including 401 on the upper edge. Boundary pixels are excluded.

## CPU cost

I replayed the same 1,217 installed tables and desks from the survey on
one low-priority CPU core. Each of six pairs used separate processes with
alternating order, one warm-up and five timed repetitions per process.
The builds used the development profile with optimization level zero on
the core crate. Each trial rebuilt the object meshes in memory and counted
indices and vertices. The byte count sums allocation and reallocation
requests over a repetition.

| All table and desk assemblies | Generator 474 | Generator 475 |
| --- | ---: | ---: |
| Triangles | 2,503,048 | 2,315,811 |
| Vertices | 3,624,071 | 2,614,686 |
| Material batches | 4,576 | 4,576 |
| Allocation calls | 161,642 | 91,040 |
| Cumulative requested bytes | 366,946,004 | 245,994,180 |
| Median of process medians | 774.81 ms | 425.05 ms |

All six pairs were faster. The median paired time saving was 45.1% across
all tables and 53.5% for the 1,083 changed pieces. Indexed strips reuse
vertices along the perimeter. The outline sampler also reuses the same 64
unit directions and builds the boat-shaped support polygon once per outline.
The sampled outline coordinates matched bit for bit in these runs. These
measurements cover CPU mesh construction. They do not establish an
end-to-end capture or training speedup.
