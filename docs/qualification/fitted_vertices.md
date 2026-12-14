# Fitted person render meshes

The clothing and skin builders need separate corners for fitting and
binding. The native and browser scene preparation paths can share some
of those corners once tangent generation finishes. This also applies to
direct static spawns. The animated actor takes its first snapshot after
compaction, so only the smaller set of vertices needs to follow each pose.

A position hash proposes one earlier corner. All position, normal, UV and
tangent bits must match, including handedness. Moving surfaces must also
share a skin palette entry. A hash collision may leave some duplicates
in place. The 8,192-slot table and per-surface scratch vectors are reused
across the room and dropped before asset publication. Static hair and
seam strips already share most of their corners, so only animated strips
with palette bindings participate. The compact vertex IDs change, but
triangle order stays fixed. The pass retains distinct unused
vertices because they can affect bounds. It skips eye charts, extra vertex
attributes and the separately built learned-motion skin. No source
geometry, fitting, camera, lighting or timeline inputs change.

## Reproduction

Run the `humans::vertices::tests` unit tests and the ignored
`fitted_people_vertex_census` in the native library with the
`human_motion` feature. The census uses the first 48 people from a mixed
room sequence starting at 467000 with three furnishing and four attendance
densities. It compares the shader inputs of every indexed corner as bytes.

| Geometry in the 48-person sample | Original | Shared |
| --- | ---: | ---: |
| Vertices | 6,301,436 | 3,677,488 |
| Vertex data at 48 bytes per vertex | 288.46 MiB | 168.34 MiB |
| 32-bit indices | 10,036,968 | 10,036,968 |
| Triangles | 3,345,656 | 3,345,656 |

The vertex data fell by 41.6%, or 2.50 MiB per person on average.
Including indices, the nominal mesh payload fell by 36.8%. Allocator
capacity, temporary preparation buffers and mesh residency also affect
actual memory use.

The `shared_vertices_preserve_deformed_corners_and_bounds_on_seek`
test compares the same attributes after deformation in room 93000. It
visits progress 0.37, 0.713, 1, 0 and 0.37. Both bounds and corner bytes
matched on every visit. The number of vertices written by the seated
conference actor fell from 60,472 to 26,589. The yoga actor went from
117,168 to 50,064.

## Preparation cost

For each of the 48 fitted people, time the optimized compactor on a fresh
mesh clone, excluding cloning. Alternate the order of the original and
shared meshes for Bevy's `Mesh::write_packed_vertex_buffer_data` into
a preallocated buffer. Exclude the first two of ten compaction runs.
This isolates the added preparation work and the CPU packing it saves.
It excludes tangent generation, device transfers and shading.

Each value below sums the per-person medians in milliseconds for the
same 48 people. The comparison keeps the lookup table size fixed at
8,192 entries and runs on one low-priority CPU.

| Run | Original pack | Compaction | Smaller pack | Compaction + smaller pack |
| --- | ---: | ---: | ---: | ---: |
| 1 | 61.92 | 24.23 | 36.38 | 60.61 |
| 2 | 67.88 | 25.96 | 39.28 | 65.24 |
| 3 | 66.10 | 26.06 | 38.44 | 64.50 |

The combined one-time work stayed within 0.06 ms per person of the
original pack. Subsequent pose updates reuse the compacted bindings.
An earlier version also compacted static hair and seams. It saved 51.1%
of vertex data but added 0.18–0.23 ms per person for one pack, so those
strips now participate only when animated.

## Render checks

On native software Vulkan, the four seated gesture frames from 93006
and three walking greeting frames from 93075 produced byte-identical
8-bit RGB galleries before and after the change. To repeat, run each
ignored test in a separate process and save the named output.

| Test | Output environment variable |
| --- | --- |
| `seated_exchange_skin_and_pose_seek_together` | `ZEROVERSE_SEATED_PNG` |
| `walking_greeting_rewinds_rgb_depth_flow_and_projected_pose` | `ZEROVERSE_FAST_PNG` |

The walking replay also checked changing person flow and rewind of RGB,
depth, semantics and projected pose. These checks exercise the native
software renderer. Hardware GPU throughput and browser rendering require
separate measurement.

The native `live_pose_updates_keep_every_clothed_surface_drawable` test
kept all 50 moving surfaces resident. Five first-draw RGB frames matched
unlimited uploads with the normal 32 MiB budget, and another five matched
after same-room regeneration with a one-byte budget for deferred assets.
