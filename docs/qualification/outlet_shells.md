# Installed wall outlets

Generator 477 and capture-v518 change the mesh of installed outlets that
record their wall box layout. A separate seed stream chooses a square,
clipped or rounded cover, with the radius constrained by the screw and
insert clearances. Three-pin switches can rock in either direction. The
outlet standard, mounting box, screw locations, blank inserts, contact
centers and cable destinations still come from the existing bank.

The backs of the D-shaped contacts now follow the actual opening. In
circular wells the metal contacts replace part of the sloping cup wall.
Switches and screw heads replace the surfaces beneath them. Circular
contacts retain 24 sides. The indexed strips share positions across
material boundaries and split the texture coordinates at the seam.

## Geometry and replay

The [same 264-room survey](bottle_profiles.md) produced 2,114 plates in 251
rooms, with 3,621 sockets, 1,015 USB openings and 927 rockers. Of those
plates, 341 had square corners, 574 had clipped corners and 1,199 had
rounded corners. Previously all 2,114 had square corners.

| Plate family | Plates | Triangles at 476 | Triangles at 477 |
|---|---:|---:|---:|
| Polarized | 695 | 271,048 | 240,628 |
| Circular well | 594 | 548,316 | 367,132 |
| Three-pin | 825 | 236,536 | 190,212 |
| Total | 2,114 | 1,055,900 | 797,972 |

The previous meshes had 530,036 edges without an exact opposite partner
when joined by position, including split edges at T-junctions. This counts
topology mismatches, which can also occur on visually closed surfaces.
The new meshes had zero. The 6,685 material batches and all serialized
outlet bank parameters matched. Only the outlets changed among the 18,362
object meshes surveyed. Rebuilding all 2,114 from version 476 matched the
prior positions, normals, UVs, indices and material keys.

The tests in `objects/wall/receptacles/tests` exercise all three standards
at one through three bays, including blank inserts. They check the Euler
characteristic, edge pairing, orientation, texture area, contact depths
and switch relief. Unrecorded plates retain their original construction.

## Camera checks

The ignored native tests `duplex_plate_and_grounds`, `paired_wells_and_springs`
and `switched_three_pin_plate` use seeds 467000, 467008 and 467012. Run
each in a separate process with `--ignored --nocapture`. Set
`ZV_OUTLET_CAPTURE` to a PNG path for the two color views. The tests
use 512 × 384 pixels, 2× SSAA, linear depth and semantic labels.

For each view, the test unprojects sampled interior pixels with the exported
calibration and intersects the world triangles in double precision. Across
15,655 matched pixels, the largest per-view 95th percentile depth error was
under 0.002 mm on software Vulkan. This interior check excludes silhouette
pixels and misses.

## CPU cost

Using the same executable, build the same 2,114 placed outlets once at
each version to warm up. Then alternate the order of the two generators
every five plates, reversing the first pair on each pass. Count the
allocation requests and requested bytes around object construction and
destruction. Measure process CPU time on one low-priority core.

Across 12 paired passes the median fell from 323.8 to 175.7 ms, with the
fitted version faster in all 12. Allocations fell from 191,896 to 53,479
and cumulative requested bytes from 182,419,810 to 50,948,014. The new
path budgets each material once, including shared finishes on the cover
and insert. This measures CPU mesh assembly in a development build with
the core crate at optimization level 0. The full survey saved 257,928 of
155,624,359 object triangles (0.17%). End-to-end GPU throughput was not
measured.
