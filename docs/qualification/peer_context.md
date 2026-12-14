# Camera overlap with a visitor near the wall

In two elevator landings the required visitor view could look back into
a corner while the reference kept looking across the lobby. At the default
baseline the three-camera search exhausted its proposals in seeds 472290
and 472335. Both had one occupant off the central circulation route.

From generator 480 onwards, after four unsuccessful groups, alternate
reference proposals may compose the visitor with the room. The existing
composition function leaves the focus up to 12 degrees off axis, less for
a narrow lens. Only the originally chosen camera has to see the person.
The reference still samples an eye and an entire trajectory. All clearance,
coverage, baseline, spread, motion, overlap and calibration checks still apply.

This retry is specific to primary-room reference rigs with positive overlap
and variable targets. It does not override a handheld path, a ceiling view
in either role, an overlap mixture, an independent or connected rig, or
the existing stair composition. The first four groups use the original
proposals. The world and its motion are sampled independently of this retry.

## Matched development run

The control used generator 479. Rooms used the same furniture and people,
square images, baseline 0.5 and full layout and geometry validation.
CPU figures measure resampling alone on a low-priority worker. They exclude
rendering and should only be compared within this run.

| Seeds | Accepted before → after | Identical rigs | Search CPU total | p95 | Maximum |
|---|---:|---:|---:|---:|---:|
| 472000–472383, three cameras | 382 → 384 | 351 | 70.13 → 52.70 s | 484 → 400 ms | 6228 → 952 ms |
| 475000–475197, 33 layouts, three or four cameras | 198 → 198 | 172 | 56.57 → 46.57 s | 832 → 664 ms | 2645 → 1998 ms |

The landing median moved from 94 to 99 ms, the other median from 194
to 165 ms. The landing median baseline across five checkpoints changed
from 2.36 to 2.33 m and the other median remained 2.13 m. Both panels
retained at least 0.35 bidirectional support on every required edge at
every checkpoint. This is the placement estimate, not a guarantee of
dense pixel correspondence. Every prior person-framing slot was preserved.
All object, human, assembly and envelope hashes matched. Both rejected
rooms now satisfy the same policy without resampling the occupant.

## Optical regression

The ignored native test `off_axis_lobby_visitor_has_calibrated_peer_support`
captures the unmodified rig of seed 472290 at progress 0, 0.5 and 1.
For each co-visible person pixel the test projects the first hit into
the other calibrated images, requires a matching person label and checks
position agreement within 12 cm. At 320 × 320 on software Vulkan in
Portable mode, the assigned view (index 2) had 1627, 1749 and 1943
corroborated pixels. Both other cameras had support at each exposure.
The visitor is stationary while the three views move.

## A different failure in a connected rig

In hallway 910093, the 16-camera mixed rig passed the baseline and graph
checks. Only camera 2 saw the person in the office. It recorded 157, 142
and 123 person pixels, none supported by another camera. Sampling the
same furnished room with the preceding policy reproduced the same cameras.
The ordinary reference retry above does not apply to this connected rig.

A second sightline was clear at all five checkpoints, but a torso-centred
composition failed the existing scene content check. When both torso and
head are visible to the assigned camera, the side-room peer search now
tries the same person's head before translating a route. It applies two
successive steps of the configured target variation, still requiring
support for the original body patch, and changes at most one peer. A
zero variation disables this procedure. The six graph-test limit and
three route trials remain unchanged. The optional gaze pass considers
up to eight existing paths.

At 224 × 176, 2× SSAA, the headless software render confirmed the following
pixel counts using the same independent class and first-surface test.

| Progress | Assigned camera 2 | Camera 11 | Sum over the rig |
|---|---:|---:|---:|
| 0 | 66 | 97 | 163 |
| 0.5 | 65 | 81 | 146 |
| 1 | 38 | 52 | 90 |

The second camera's aim and fitted roll changed. Positions, path control
points, lens assignments and intrinsics matched the control in all 16
views. The other 15 cameras matched in full. This is whole-rig support
before any context/target split. The counts in the earlier local room
study belong to its own generator and scene.

## Cost of sparse person framing

The content check requires two first hits on a person in the same 7 × 5
grid used to measure scene diversity. When a view requires a person and
the room has one to four relevant body proxies, try rays through those
boxes first. A box hit still needs the normal occlusion test against the
whole scene. Save the resulting labels by pixel and reuse them while
checking the original histogram. This consumes no sampling draws and
keeps the full test for crowds and unrestricted views.

A direct comparison with the full grid covered 640 perturbed viewpoints
in rooms 910020 and 910093, including motion, off-center principal
points and circular lenses. The two optical fixtures above reproduced
their original RGB galleries, calibrated manifests and counts of shared
person pixels at all three exposures.

The following CPU development runs use generator 480. The hallway sets
deliberately select occupants outside the main room with mixed mounting,
four to sixteen cameras and a connected graph. The timings include
unsuccessful searches. They exclude room generation, validation and GPU
work. These sets overrepresent difficult rooms.

| Single-core search | Full grid | Person check first |
|---|---:|---:|
| 24 hallways, 13 accepted | 441.1 s | 374.4 s |
| 30 additional hallways, 12 accepted | 691.9 s | 655.5 s |
| 384 elevator landings | 52.7 s | 48.4 s |
| 198 ordinary rooms, interleaved controls | 54.0 s | 53.0 s |

The 54 hallway manifests matched byte for byte, including all successful
poses. Rejection reasons and proposal counts matched. All 25 accepted
rigs passed an independent graph traversal using bidirectional overlap
and baseline limits at five checkpoints. Both ordinary panels matched
world and camera hashes, diagnostics and overlap records. In the first
sequential run the 198-room case took 46.6 s and 48.5 s respectively.
Alternating the build order in blocks of 33 gave the last table row and
a median per-room ratio of 0.998. Treat ordinary-room performance as flat.
