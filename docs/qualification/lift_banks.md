# Lift banks and working space

Generator 479 changes the layout and the physical front of enclosed lifts. The
former primary proposal was a shaft against the low-Z edge. Both optional
neighbours were independent boxes with the same heading. In particular the
apron beside an offset opening could stop short of the moving door.

A landing now samples one to four cars on its available edges. Width, depth,
opening, sill and controls remain per-car samples. A row aligns the visible
masonry faces, including when depths differ. A facing row has its own pitch
and needs at least 2.30 m between façades. Adjacent piers can share a narrow
construction joint only on the same floor, heading, face and finish lot.
Other installations leave a passage. Collision checks still reject any
intersection of the cores.

The standing space covers both sides of the opening and the full call
station. It retains the existing minimum width, checks floor support,
headroom, occupancy and columns, and follows the actual facing direction.
Directories and exhibits also check working space on fixtures already in
place. In landing 472321 an optional viewing area could previously take the
standing space of a water dispenser. The regression keeps both fixtures.

## Seeded comparison

Use `IndoorManifest::generate_with_humans` for `ElevatorLanding`, seed
`472000 + i`, no cameras, density `[0.2, 0.45, 0.7, 1.0][(i + i/11) % 4]`
with integer division, and human density `[0, 0.15, 0.7][i % 3]`. Headings
are relative to the room before global rotation. Alignment means a pair of
same-facing fronts within one centimetre. Opposing and aligned rows can both
occur in one room.

| First 384 rooms | 478 | 479 |
| --- | ---: | ---: |
| Cars | 619 | 735 |
| Cars facing room-local +Z | 616 | 269 |
| Openings extending beyond their reservation | 104 | 0 |
| Landings with two or more cars | 167 | 256 |
| Landings with at least one aligned pair | 5 | 193 |
| Landings with opposing cars | 0 | 122 |
| Rejected placement candidates per landing, median / p95 | 22 / 88 | 9 / 26 |
| Maximum rejected placement candidates | 6,284 | 291 |

All 384 primary car widths and depths matched. A longer check of 2,560
landings verified layout and assembly integrity for 4,816 cars, including
1,497 offset openings. Along the same façade, 1,370 adjacent pairs had
1.5–4.5 mm joints and 112 had at least 0.90 m of separation.

Where the sampled row fails, search the remaining floor regions between
obstacles before the generic recovery grid. In the 25 most constrained
cases with over 256 unsuccessful placements in the first layout trial,
this reduced median rejections from 5,065 to 52. Three rooms selected
smaller products. The original exhaustive fallback remains bounded and can
still run. Candidate counts describe placement work only. On the shared
workstation, the first 384 no-camera development builds took 3.78 and
4.32 ms per room at the median, and 66.4 and 31.8 ms at the maximum.

## Optical checks

* On software Vulkan, seed 472006 at density 0.70 produced a three-car
  landing. The offset door in the middle car yielded 272, 768 and 837
  interior depth samples from three views. P99 error against independent
  ray intersections was below 0.002 mm in each.
* In the new layout 95503 has a parked lift. The two-camera motion replay
  uses 95502 with an operating car. Across 20,355 moving leaf samples,
  worst flow error was below 0.00004 pixels. Rewinding reproduced RGB,
  depth, positions, normals, semantics and co-visibility byte for byte.
