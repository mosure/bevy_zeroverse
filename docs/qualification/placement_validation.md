# Room placement and cable validation

A single layout check formerly repeated a solid pair in both directions
and also tested its footprint with no clearance. The placement check already
uses the same footprint with at least that clearance, considers both standing
spaces, and resolves the actual tucked chair against its table. It now visits
each solid pair once. Rugs and sockets still participate whether they occur
before or after the object. A standalone placement query checks all peers.

Room structure and fitted human capsules are computed lazily for a single
validation or cable installation pass. A newly added lead can obstruct the
next one, so props and cables stay live. A conservative box around each route
rejects distant obstacles before the exact segment tests. Bends, plug seating,
intersections and tangencies are still checked.

## Matched CPU measurements

Seeds 480000–480263 cycle through 33 layouts at four furniture densities
and four population settings. Another 66 seeds through 480329 use full
furniture density in conference, cafeteria, lecture, office, restaurant
and grocery interiors. Both builds produced identical serialized manifest
hashes in all 330 cases. They agreed on validation results and diagnostic
strings for all 1,650 perturbations to position, support height, yaw and size,
including 1,004 rejections.

Both runs used one low-priority CPU, an unoptimized generator in a
development harness, zero cameras and two repetitions in opposite order.
Each room uses the mean of the two thread CPU times, with seven trials per
validation and three per standalone sweep reduced by median first. Allocated
bytes count cumulative requests including reallocations. The dense rows
are subsets. These timings exclude rendering and training.

| Operation | Total seconds | Median ms | p95 ms | Max ms | Allocated MB |
|---|---:|---:|---:|---:|---:|
| Generate layouts | 11.952 → 11.066 | 11.37 → 11.64 | 161.19 → 140.32 | 287.24 → 265.76 | 1049.99 → 957.74 |
| Validate layouts | 2.219 → 1.751 | 3.55 → 3.10 | 24.39 → 16.13 | 72.14 → 53.45 | 127.67 → 54.51 |
| Validate dense subset | 0.718 → 0.534 | 7.66 → 5.67 | 31.89 → 22.91 | 52.52 → 53.45 | 34.98 → 16.43 |
| Standalone query for each solid | 0.303 → 0.291 | 0.55 → 0.54 | 2.84 → 3.10 | 6.56 → 5.15 | 64.50 → 64.50 |
