# Indoor raster mesh index storage

The room planner keeps 32-bit indices through construction, tangent
generation, and fitted-person vertex and binding reuse. After those steps,
a triangle list can use 16-bit indices if its largest referenced vertex
is at most 65,535. The check examines the actual references. It never
splits a mesh, changes the vertex layout or reorders triangles.
Native builds with the Solari feature keep the wide format even in raster
mode, so the same assets remain eligible when lighting changes.
The readiness budget counts the stored index bytes rounded to the next
four-byte copy boundary. Ground-truth extraction still rebases both widths
into a common 32-bit stream.

## Seeded census

Run the ignored library test `preparation::indices::tests::final_group_index_payload`
with the default raster features. It builds the complete prepared mesh
groups of Mixed rooms 467000–467011 before asset publication and checks
every index against the final vertex count. The paired byte counts use
the same geometry, including fitted vertices.

| Payload for 12 rooms | All 32-bit | Fitted index width |
| --- | ---: | ---: |
| Vertex bytes | 413,260,512 | 413,260,512 |
| Index bytes including padding | 91,854,192 | 45,927,428 |
| Total bytes | 505,114,704 | 459,187,940 |

All 7,072 meshes fit. The 9.1% reduction is in nominal upload data.
It excludes allocator capacity, materials, annotations and temporary
storage. The conversion adds a maximum-index scan and a new vector for
each eligible part. Neither resident GPU memory nor training throughput
can be inferred from these counts.

## Replay

With 2× supersampling and four logical cameras, compare the same
software Vulkan renderer before and after packing. Request color, linear
depth, normals, positions, semantics, optical flow and co-visibility.
Use the same room sequence in one renderer process for each arm.

| Case | Views |
| --- | ---: |
| 400, 401, 402, 400 at 144 × 96, two instants, mixed lens sampling | 32 |
| 400 at 127 × 85, three instants, moving furniture and fisheyes | 12 |
| 400 at 127 × 85, two instants, pinholes only | 8 |
| 400 at 127 × 85, two instants, fisheyes and RGB sensor effects | 8 |

All 420 returned planes and the 60 view records matched byte for byte
in this replay. The view comparison included calibration, pose, time
and trajectory progress. Native seated and walking seek tests at seeds
93006 and 93075 also retained the same two RGB gallery files. These
checks cover software Vulkan. Hardware drivers may batch differently.
