# Office equipment and mesh construction

Generator 466 and capture-v507 change four categories of installed hardware. Replay
a saved scene with its original generator version. Use a new capture cache for
new images.

## Scope

In the eight-seed catalog check, PC cases yielded two distinct depth profiles
and wireless access points yielded three at the 0.015 distance threshold.
A follow-up check held the physical box and finish seed fixed. It also showed
little variation in the mounts and outlines of meeting microphones.

- **Desktop and floor computers** keep their installed height, support, rear
  sockets and connections. A case can have a shallow or deep nose, pressed
  access covers, a top opening or a solid roof, and rubber pads or runners.
  The top cut leaves clearance for the two side returns and cable banks.
- **Network access points** keep the reserved ceiling contact. The lower
  moulding, shoulder, seal and taper form a continuous profile. The ring
  replaces an annulus in the cover. The smaller indicator has a shallow
  exposed tip. Neither part adds a light or an optical camera.
- **Microphone arrays** retain the grille finish and pickup direction.
  A table unit sits on a mat or individual feet. The status window occupies
  the centre of the mute key. Ceiling units fit their body and suspension
  to the available drop. The cap facing the room is the grille itself.

The fitters draw from object-local streams. They do not retry placements or
consume randomness from the room, human or camera samplers. Finish variations
use existing material slots. The geometry and finish programs are available
through the object audit.

## Shape check

The test `electronics_change_visible_profiles_with_size_and_finish_held_constant`
uses seeds 0–47 and finish seed 17. Six 24 × 24 depth maps measure the first
visible surface along each axis. Each row counts the first example and
subsequent examples whose mean absolute depth difference exceeds 0.015
from every previously retained example. Depth is normalized to the box and
a missing surface on one side scores one. This measure depends on seed order
and resolution. It excludes color, UV differences and hidden triangles.

| Fixed box (m), width × height × depth | 465 | 466 |
|---|---:|---:|
| Upright PC, 0.17 × 0.37 × 0.31 | 2 | 10 |
| Compact PC, 0.22 × 0.075 × 0.24 | 2 | 9 |
| Access point, 0.20 × 0.046 × 0.20 | 4 | 48 |
| Table microphone, 0.185 × 0.04 × 0.16 | 10 | 46 |
| Ceiling microphone, 0.36 × 0.12 × 0.31 | 9 | 47 |

The catalog scan also flags spherical balls and flat exercise mats. The depth
score alone gives no reason to distort those silhouettes. Mat thickness,
panel hinges, surface and binding need separate checks. Matched speakers share
stock by design.

## Scene and optical checks

The comparison to local generator 465 used seeds 466000–466263. The first
132 used Mixed and the other 132 cycled through all 33 explicit layouts.
For zero-based index `i`, density cycled through 0.32, 0.65 and 0.90 at
`(i + i / 33) % 3` with integer division. Human density cycled through 0,
0.25, 0.60 and 0.85. Every fourth room requested three cameras. The other
rooms were geometry checks. This deliberately samples combinations and
does not estimate prevalence in a training dataset.

All 264 rooms passed layout, human and mesh validation. The check counted
922 people and 198 generated cameras. Object IDs, kinds, seeds, dimensions,
positions, yaw, variants and support IDs matched for all 17,978 placements.
Hashes of the labels, indices, positions, normals and UVs changed only for
the 56 PCs, 81 access points, 26 ceiling microphones and 10 table
microphones. Rebuilding these 173 objects with generator 465 reproduced
all of their baseline hashes. The complete rooms contained 147,685,075
triangles, down from 147,693,603, with no degenerate triangles and the same
138,481 mesh batches. Camera counts were compared separately from the mesh
hashes. This comparison does not certify identical camera poses.

The tests also check repeated and separately built surface sections. A
profile can reach the rotation axis, move along it and start another shell.
The absent segment should contribute neither UV distance nor an adjacent
normal at a material boundary.

Native tests using software Vulkan on two CPUs generated 12 calibrated
RGB, depth and semantic views. The two new tests use 512 × 352 RGB with
2× supersampling. They aim at installed hardware in open office 466166
and coworking 466169. Every fifth pixel along each axis is eligible for
comparison if the semantic class is also present at all four neighbours.
At those pixels the depth is unprojected and compared with ray hits on the
object triangles. Across the six views, 13,342 interior rays matched the
requested surfaces. Each view had a 95th percentile absolute depth
difference below 0.001 mm.
Existing tests cover a conference room, lecture hall and grocery store.

The [generator 564 tests](fitted_products_and_camera_admission.md#inspection-views-at-generator-564)
retain office 466166 and use coworking room 466222 for the compact desktop
computer. Run each ignored test in its own process with the `human_motion` feature.
The following environment variables optionally name PNG output files.

| Test name or unique substring | Output variable |
|---|---|
| `office_networking_and_table_audio_match_camera_depth` | `ZV_OFFICE_EQUIPMENT` |
| `coworking_desktop_and_overhead_audio_match_camera_depth` | `ZV_COWORKING_EQUIPMENT` |
| `passive_devices_render_as_two_objects` | `ZEROVERSE_CEILING_DEVICE_GALLERY` |
| `calibrated_calls_render_the_installed_head` | `ZEROVERSE_TABLE_AV_GALLERY` and `ZEROVERSE_CEILING_AV_GALLERY` |

## Cost

Newly created mesh batches can take ownership of all four vertex and index
buffers. Full lofts and creased profiles reserve their storage together.
The two ends of a straight ruled strip share transformed normals while keeping
their own UVs. PC connectors and folded grilles reuse the material lookup
within each run of faces.

The allocation check used the Rust system allocator with counters around
`build_object` on 48 audit seeds per category (466000–466047). Fixtures
were constructed outside the measured region. One warmup and five measured
passes used two low-priority CPU cores, development code with core
optimization disabled and dependencies at level 1.

The 15 categories were PCs, access points, both microphone arrays, chairs,
stationary bikes, kitchen counters, refrigerators, tables, desks, sofas,
headphones, drink dispensers, microwaves and coffee grinders. Across 720 builds,
allocation and reallocation calls fell from 167,894 to 106,419 (36.6%).
Cumulative requested bytes fell from 330.8 MB to 284.9 MB (13.9%).
Peak resident memory is a separate measure. The four changed
categories used 111,732 triangles instead of 122,768 in this fixture.
Summed median CPU times varied across repeats, so there is no general
wall-clock speed claim.

A separate comparison alternated 465 and 466 in the same executable for
ten measured passes over 128 seeds per category. It isolates the extra
construction work after both versions have the shared mesh optimizations.
Median paired differences per object were about +11 µs for PCs, +3 µs for
access points, −15 µs for ceiling microphones and −26 µs for table microphones.
These small CPU times are specific to the development build and vary
with host load.

These CPU and software-rendering checks cover sampled geometry and calibrated
captures. They do not measure hardware rendering speed, concurrent training
throughput or GPU memory.
