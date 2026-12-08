# Local room use and cross-view visibility

Generator 430 lets a desk in an adjoining office host a workstation, a café seat host a laptop, and a shop host a quiet or busy group of visitors. Public circulation can follow an off-center entrance or turn across a wide exhibition room. Camera proposals can look through an actual opening from the primary room. The existing physical clearance, content and overlap checks decide which proposals enter the rig.

## Matched rooms

The control was generator 429 at `4b9fa1334476f0eee12d91b1e77b502db4ab4c53`. Both generators received Mixed seeds 910000–911023, density 0.65 and human density 0.25. Each room ran through `IndoorManifest::generate_with_humans` and `validate_layout`. The first 128 seeds also ran with four cameras. Both generators passed all 1,152 requests and produced the same counts for all 33 named profiles. [Control census and profile counts](room_composition_0851.json)

| Observation | Generator 429 | Generator 430 |
|---|---:|---:|
| Hallway office bays with a desk, chair and screen, among 85 with a desk and chair | 0 | 44 |
| Comparable work bays in the ten office-oriented profiles, among 140 | 127 | 127 |
| Cafés with a laptop, among 36 | 0 | 9 |
| Classrooms with a laptop, among 25 | 0 | 6 |
| Lecture halls with a laptop, among 27 | 0 | 12 |
| Shops and exhibits of 100–200 m² with at least three people, among 94 | 0 | 32 |
| Empty rooms in that same shop and exhibit group | 40 | 42 |
| Dining rooms of 100–200 m² with at least three people, among 80 | 41 | 41 |

Portable computers face a chair at a supported writing surface. Tables selected to stay clear keep that policy. A working café seat can share its table with diners at the remaining places. In classrooms, visitors’ notebooks, pencils and phones sample their own finishes independently of the furniture purchase.

Lecture-hall height now follows the tier rise and sampled upper-row headroom. Across 27 rooms the observed shell heights ranged from 3.48 to 6.02 m, with a median of 5.04 m. The control ranged from 5.52 to 6.20 m, with a median of 5.83 m. A seven-nearest-neighbor classifier using only the two floor spans and shell height identified 8 of 17 held-out lecture halls, down from 16. Across all 33 profiles, correct classifications went from 125/512 to 114/512. The probe used the first 512 seeds for standardization and training, then evaluated the next 512. These figures measure predictability from three dimensions. Reconstruction generalization requires its own evaluation.

## Occupied lecture seating

Fitting the chair alone can leave a listener’s toes over the edge of a tier. The revised rows reserve space for the seated person’s feet and elbows at the sampled chair angle. A listener can draw their feet back at a desk, or shift a loose chair slightly within reach of the work surface. In rooms with shared desks, the aisle can move toward the entrance as far as the sampled desk length and seat spacing permit. This keeps two usable stations on each side wherever the room is wide enough. In lecture seed 26 that change recovered a complete bank of desks.

In 384 consecutive explicit lecture halls (seeds 0–383), the number with more than 16 people seated in the main hall rose from 18 to 25 at default human density and from 130 to 147 at maximum density. At maximum density the total number seated, including adjoining rooms, rose from 5,574 to 6,067. Of those 384 rooms, 13 control rooms and 12 revised rooms both seated more than 16 in the main hall and filled every offered seat. At default density neither generator happened to meet both conditions in this cohort.

Lecture seed 86 exercised the fully occupied case in a native capture. All 19 offered seats were occupied, including 18 in the main hall. Of 25 annotated people, 23 were in the camera frustum. The rendered semantic mask contained 9,466 person pixels. The regression also checks the person identities against the pose and bounding-box exports.

## What two cameras can see

Eight consecutive explicit Hallway seeds, 910086–910093, used the default four-camera rig, 224 × 176 native pixels, 2× supersampling, a single exposure and portable lighting on software Vulkan. The lossless position, semantic and co-visibility planes identify each first surface. A pixel counts as adjoining if its world position lies at least 12 cm inside another zone of the main envelope. Camera 0 uses camera 1 as its reference. Each other camera uses camera 0. Each generator produced 1,261,568 valid target pixels across the cohort.

| Pixel measurement | Generator 429 | Generator 430 |
|---|---:|---:|
| Adjoining surfaces | 40,763 | 185,368 |
| Adjoining surfaces also visible to the assigned reference | 14,221 | 117,259 |
| Adjoining desks also visible to the reference | 0 | 1,209 |
| Adjoining laptop or monitor pixels also visible to the reference | 0 | 76 |
| All surfaces visible to the reference | 66.2% | 61.3% |
| Lowest overlap across all 96 directed camera pairs | 11.0% | 19.4% |

For eligible primary-room proposals the sampler considers furnishings past a real opening for up to 12 attempts within its existing CPU search budget. It traces a first-surface ray through the opening and applies the ordinary camera admission rules. Single-zone rooms skip the search. The capture path uses its usual render count.

Every directed pair shared some visible surface in both cohorts. Shared desk pixels appeared in three candidate rooms and shared screen pixels in one. Seed 910093 is also a native optical regression fixture. It exercises the sampled cameras, world positions and semantic labels directly. The cohort measures an increase in shared side-room detail alongside a decrease in mean overlap over the entire image.

## Qualification scope

The four-camera regenerations agreed with the zero-camera runs on profile, dimensions, floor and architectural style, lighting target, people count, zone inventories, functional activities and primary zone. The hallway regression also compares complete object and human records for seed 910086 at zero and four cameras. Public-suite seed 92 had an off-center gallery aisle crossing a column. After fitting the aisle between the actual columns, the primary aisles of all 156 tested suite spaces cleared them. The sweep also checked 96 rooms each for Gallery, Classroom and LectureHall. Other tests cover support, tier headroom and archive replay.

Four rooms also ran with four fixed circular fisheyes, then with the 16-camera connected, mixed-lens training policy. All eight rigs placed every requested camera and passed trajectory clearance and graph admission. The objects and people matched their zero-camera controls. The four 16-camera solves took 0.78–2.27 seconds. [Training camera policy fixture](../../tests/fixtures/stage41_camera_admission_g293.json.zst)

On two CPU cores, median four-camera preparation was 225 ms for the control and 233 ms for the final generator. The 95th percentiles were 603 ms and 601 ms respectively. Without cameras, the medians were 13.3 and 13.6 ms and the 95th percentiles were 98.6 and 106.6 ms. The 32-view software-render cohort took 83.6 seconds for the control and 81.8–83.1 seconds for the candidate. All 192 lossless color and annotation planes matched byte-for-byte between the two candidate captures. These timings cover local generation and software rendering. Production training throughput and reconstruction quality on real rooms require separate measurements.

The optical cohort can be reproduced on either checkout using the existing capture benchmark. Set the Vulkan ICD to llvmpipe for the software-backend comparison.

```sh
cargo run --locked --example indoor_bench -- --layout hallway --seed 910086 \
  --scenes 8 --warmup-scenes 0 --cameras 4 --steps 1 --width 224 --height 176 \
  --ssaa-factor 2 --co-visibility --human-density 0.25 --quality portable --no-gi \
  --task-pool-threads 2 --preparation-threads 2 --save-samples --output out/room-use
```

## Follow-up on geometry and camera roles

Generator 431 samples intermediate ceiling heights and allows tall offices to
keep separate furnished rooms. When a stair and deck could fit, subdivision
reserves a bay for them. The existing stair installation checks still test the
actual deck, stair, headroom and adjacent structure.

In the same 1,024 Mixed seeds, 21 of 337 office-oriented rooms had a shell
height between 4.8 and 5.9 m. The control had none. Matching the original 30
tall offices of 80–180 m² by seed, 17 now had partitions, up from zero. Of
those 30, 18 had a mezzanine and six had both a mezzanine and partitions.
In the other 93 matched offices of this size, 65 had partitions in both
generators. The comparisons cover OpenOffice, Coworking, Training, Studio,
Breakroom, Reception, Workshop, Library and Lounge.

Group furniture draws a finish lot from the room seed and zone on a separate
random stream. In the eight consecutive hallway captures above, 14 of the 26
distinct pairs of object kind and coordinated finish lot occurred in multiple
rooms in the control. In the revised rooms, none of the 42 pairs recurred
across rooms. This counts material seeds for coordinated stock. Furniture in
one purchase can still match, and different seeds can still look alike.

A doorway proposal now checks the first intersected object all the way to its
intended furnishing. Connected rigs may frame a side-room occupant from any
feasible free slot. The selected logical camera ID is recorded. Callers can
include the interior bays in position and voxel targets by choosing
`main_envelope`. [Camera settings](../multiview_cameras.md) · [Voxel scope](../ovoxel_indoor.md)

The eight hallway seeds were captured again at 224 × 176 with four cameras,
2× SSAA and lossless annotations. The first three rows count target pixels
supported by the designated reference (camera 0, or camera 1 when the target
is 0). The last two rows instead evaluate all six two-context/two-target splits
per room. Interior bay edges have a 12 cm exclusion margin.

| Rendered co-visibility in adjoining bays | Generator 430 | Generator 431 |
| --- | ---: | ---: |
| Supported pixels on any first surface | 117,259 | 136,737 |
| Supported desk pixels | 1,209 | 1,121 |
| Supported monitor or laptop pixels | 76 | 268 |
| Splits sharing a desk, monitor or laptop, out of 48 | 18 | 16 |
| Splits sharing a monitor or laptop, out of 48 | 6 | 8 |

The room-level gain in shared screen pixels can coexist with lower coverage
for an individual context assignment. Seed 910093 provides a positive
regression fixture. From cameras 0 and 1, respectively, the reciprocal masks
contained 196 and 118 desk pixels and 157 and 89 screen pixels. An independent
sparse voxel export also retained the desk in the adjoining room.

Switching only reconstruction scope kept all 160 RGB, depth, normal, semantic
and co-visibility planes byte-identical over 32 views, with identical calibrated
camera and pose records. The maximum difference in decoded world-space
positions was 0.00000224 m. All 1,389 shared furnishing pixels fell inside the
main-envelope bounds, and all fell outside the primary bounds.

The CPU census again validated 1,024 Mixed seeds without cameras and 128 of
those same rooms with four cameras. All 128 pairs agreed on world descriptors
and zone inventories. With four cameras the median and 95th percentile
preparation times changed from 233 and 601 ms to 248 and 734 ms. Without
cameras they changed from 13.6 and 106.6 ms to 14.2 and 111.3 ms. Of the 128
rigs, 76 had an assigned person-framing camera. Logical slots 0 through 3
received 21, 9, 24 and 22 assignments. These are measurements of this seed
cohort on two low-priority CPUs.

Four more fixtures each passed with four stationary circular fisheyes and
with the exact 16-camera connected training policy. Both configurations kept
the zero-camera objects and people. At square aspect, the lecture hall, café
and public suite took 0.86–0.99 s to place 16 cameras. Hallway 910093 took
26.0 s, compared with 2.27 s in the control. Its sole occupant is inside a
side office and its geometric reference is ceiling-mounted.

At 224 × 176, three synchronized instants of that hallway produced 48 views.
The control rendered zero person pixels at all three instants. Logical camera
2 in the revised rig contained 270, 245 and 223 person pixels. Camera
preparation took 2.10 s in the control and 6.95 s in the revised rig.
Complete software capture took 43.4 and 47.3 s respectively. The eight-room,
four-camera capture took 81.8 s for each generator. Aspect ratio and the
location of a required subject materially affect the cost of the connected
search. These portable captures used llvmpipe with GI disabled.

The archived Stage 4.1 regression also exposed a change in how old doorways
were interpreted. A pre-change local binary and the candidate both rejected
seed 614440199 at 14/16 cameras. Its original record was 15/16. The 0.76
release line, ending at generator 327, reserved door leaves, slider tracks
and revolving rotors. Later releases added separate clearance for the jambs and head.
Using the archived generator version to choose door clearance restored the
original two accepted rigs and three rejections in the generator-293 fixture,
including the exact proposals, rejection reasons and calibrated manifests.
Current generators include frame clearance.
The replay runs with `cargo test --lib stage41_replays -- --ignored`.

## Generator 432

The same 1,024 Mixed seeds contained 224 cafés, cafeterias, restaurants,
clothing shops, grocers, galleries and showrooms. Generator 431 gave each one
a single public room. Generator 432 fitted 39 with a side room while keeping
the public entrance and the named activity in the main space. Of the 39, 24
held stock or work equipment and 15 provided seating. Each fitted side room
had at least one usable station or storage unit. The other 185 retained their
single-room plan. Workbenches appeared in 11 of the original 44 secondary
workshop zones. All 44 had lacked one in the control. Two of the 24 new stock
rooms also fitted a packing bench and standing clearance. The other stock
rooms provided storage along a clear aisle.

For a reproducible example, Mixed seed `910011` at density 0.65 generated a
15.0 × 16.9 m clothing store. Six merchandising fixtures occupied the public
room and three storage stations occupied the concrete-floored stockroom.
Two interior openings had paired and telescoping doors. The public entrance
opened onto the sales floor.

Across the 1,024 rooms, 23 two-zone plans had two separate operable doors in
one divider. In the same cohort, 114 had a floor installation ending at an
enclosed zone boundary. Of those, 59 sampled concrete and 55 reused the floor stock
with a separate metric texture origin and heading. The replacement uses the
existing slab elevation. Geometry tests measure its projected area, UVs and
floor semantic label and check that the original surface ends at the seam.

For the optical comparison, each four-camera hallway contributed all six
possible assignments of two context and two target views. A split counted
when either target had at least 64 desk, laptop or monitor pixels 12 cm or
more inside an adjoining bay and visible in at least one context camera.
Both targets also had to retain usable room geometry. Measurements used
lossless world-position, semantic and per-reference co-visibility attachments
at 224 × 176 with 2× SSAA.

| Hallway seeds | Splits with ≥64 furnishing pixels, g431 → g432 | Splits with any furnishing pixels, g431 → g432 |
| --- | ---: | ---: |
| 910086–910093 | 7 → 13 of 48 | 16 → 22 of 48 |
| 911120–911127, separate seeds | 12 → 12 of 48 | 18 → 18 of 48 |

Both targets retained at least 256 co-visible first-surface pixels in all 96
splits under both generators. The improvement in the first panel came from
one room. These split counts measure performance on the captured seed panels.
Splits from the same room share the same four images.

In hallway 910093 the 16-camera connected rig could see the sole occupant in
a side office, but most views of that person had no second line of sight.
Generator 432 can reframe one existing room camera while preserving its lens
and path length. It checks the final gaze and swept clearance, then tests the
connected graph over five trajectory checkpoints. Both versions rendered
16 views at each of three instants.

| Synchronized exposure | Person pixels visible from another camera, g431 | Person pixels visible from another camera, g432 |
| --- | ---: | ---: |
| First | 0 of 270 | 284 of 721 |
| Middle | 0 of 249 | 226 of 639 |
| Last | 11 of 235 | 203 of 594 |

Counts sum pixels over the sixteen target views. A target pixel qualifies
when its person label and first surface are valid and the co-visibility mask
includes a different camera. Multiple views of the same body surface can
contribute. This test used a stationary person, moving cameras and portable
lighting on software Vulkan. Reprojecting the generator 433 position plane
through each indicated peer’s calibration confirmed the person label and a
first surface within 12 cm for all 284, 226 and 203 target pixels. Logical
camera 2 held the person-framing role. It contributed 127, 102 and 86 of
those pixels, respectively. Camera 11 supplied most of its support. These
counts describe the whole rig before any training context/target split.

Repeating the two hallway panels and this 16-camera clip reproduced all
672 lossless RGB, depth, normal, position, semantic and co-visibility planes
byte for byte across 112 logical views.

At 224 × 176, the capture worker spent 4.54–5.02 s preparing this rig,
compared with 6.95 s in the control. Each issued three camera frames and
scheduled 120 physical views, including the source views for fisheyes.
At square aspect the CPU solve took 13.71 and 13.88 s in two runs, compared
with 19.60 s in the earlier matched control. The square rig met its clearance
and connected-overlap requirements. It kept its original cameras after all
32 additional proposals exhausted their visibility or geometry checks.
The four-room rig check also covered a lecture hall, café and public suite.
All four rooms placed four fixed circular cameras and, in a separate run,
16 cameras under the connected training policy. Their object and human
records matched their zero-camera controls.

All 1,024 Mixed layouts and the 128 four-camera regenerations passed. The
paired rooms agreed on their program, zone inventories, floor installation,
dimensions, people counts and lighting target. A separate sweep checked
864 explicit layouts at three densities, including full mesh checks for 36.
Median four-camera CPU preparation measured 248.2 ms on generator 431 and
248.8 ms on 432. Their 95th percentiles measured 766.2 and 765.9 ms. The
zero-camera medians measured 14.2 and 13.6 ms. These are two-core local
measurements. Two captures of the first eight-hallway panel took 84 and 136 s
on the shared software-rendering host. Both issued eight camera frames and
32 physical views. The measured speedup applies to CPU placement of the
constrained hallway rig. Production capture speed, training throughput and
reconstruction quality on real rooms require a separate evaluation.

To reproduce the native desk and occupant checks, run the optical regression
tests with a Vulkan adapter. The tests set the capture resolution, optical
policy and timeline explicitly.

```sh
cargo test --locked -p bevy_zeroverse --features human_motion --lib \
  local_activity::optical:: -- --ignored --test-threads=1
```

## Fitted service rooms, aisles and working finishes

Generator 433 uses the installed door leaves and frames when proposing a view
into a public side room. A carton or locker offers a solid face toward the
opening. A bench or unfolded chair offers its seat. The sampler can give a
second room camera a different bearing on the same visible face. Both cameras
still pass their ordinary clearance, motion and overlap checks. Receiving
cartons can occupy a storage bank across the staff aisle or beside the
door-to-aisle crossing.

In the 1,024-room Mixed census, 39 rooms had a fitted public side room.
Every one contained a furnishing in the camera sampler's subject list.
Previously two did. The distinction matters in the captures. The following
four rooms were the first census stockrooms with a carton and no fitted
workbench. The table counts carton pixels inside the stockroom that another
camera actually saw, summed over four 320 × 240 target images.

| Mixed seed | Door condition | Generator 432 | Generator 433 |
| --- | --- | ---: | ---: |
| 910011 | Two mostly open doors | 0 | 75 |
| 910166 | Closed hinged door | 0 | 0 |
| 910180 | Two partly open sliding doors | 6 | 0 |
| 910297 | One closed door and one mostly open door | 8 | 0 |

In 910011 two views contributed 12 and 63 mutually supported carton pixels.
The largest contribution narrowly falls below the 64-pixel threshold used
for the hallway comparisons. Door state, camera optics and the other contents
of a room all affect whether a possible subject supplies useful training pixels.

For the hallway check, three panels of eight rooms used four cameras at
224 × 176. Each room supplied six possible two-context/two-target assignments.
The desk/screen group includes desks, laptops and monitors. The furniture group
also includes seating, tables and storage. A split qualifies when at least one
held-out view has 64 labelled pixels in a secondary bay corroborated by a
context view. The whole-room test requires both targets to have at least 256
supported pixels somewhere in the scene.

| Supported content | Generator 432, out of 144 | Generator 433, out of 144 |
| --- | ---: | ---: |
| Desk or screen in a side room | 31 | 39 |
| Furniture in a side room | 72 | 74 |
| Any surface in a side room | 138 | 125 |
| Both held-out views have whole-room support | 144 | 144 |

The separate 16-camera mixed-optics hallway capture kept 284, 226 and 203
corroborated person pixels at its three successive exposures. Both generators
issued three camera frames for that clip. Splits of one room share images.
These counts describe the measured rigs.

Across 96 seeds per layout at three furnishing densities, the fitted entry
turned into an offset aisle in 24 cafés, 24 cafeterias, 14 restaurants,
25 classrooms and six lecture halls. The lecture variant retains a level
perimeter route to the foot of the stair aisle. All 480 layouts passed
validation, including 20 full mesh checks. In a separate 864-room venue
panel all layouts and 36 sampled meshes passed. Reserving real circulation
space can cost seats. In that venue panel median capacity went from 6 to 5.5
in cafés, 8 to 7 in cafeterias and 11.5 to 10 in restaurants.

Checkout lighting now uses the scanner or wrapping deck. Folding tables and
workbenches also contribute demand to a reachable ceiling bank. In grocery
seed 12 the common working surface was 0.894 m high. At matched EV100,
mean linear RGB luminance over its 145 visible countertop pixels rose from
0.1676 to 0.1715 across four views. With ordinary room exposure the additional
bank raised the meter from EV100 6.20 to 6.86 and the same pixels averaged
0.1170. All 20 depth, position, normal, semantic and co-visibility planes
matched the control exactly.

In the Mixed census, 20 zones contained both a workbench and timber stock.
Carpet remained in one, down from 14. A selected durable finish replaces the
floor within the actual bay at the existing elevation. The mesh regression
compares floor area before and after replacement, including adjoining zones.

The capture now serializes the room program's topology for every indoor layout
with a program. Previously the public-layout filter omitted 219 of the 322
multi-zone rooms in this census, including all 19 multi-zone rooms with a
mezzanine. A normal archive capture of conference seed 910038 verifies that
the returned regions and connections equal the generated program. The full
indoor manifest supplies the corresponding vertical deck and stair geometry.
These optical measurements used portable lighting and software Vulkan.

All 1,024 Mixed layouts and the 128 four-camera regenerations passed the
layout checks. In every paired room the zone inventories, floor assignments,
people counts and lighting targets agreed with its zero-camera run.
Four-camera CPU preparation on the shared two-core host had a median of
254 ms and a 95th percentile of 775 ms. The preceding generator measured
249 ms and 752 ms on those seeds, using the same order statistic. This
comparison measures local scene preparation. End-to-end training throughput
and downstream reconstruction quality were outside this qualification.

## Doorway framing and the camera baseline

Generator 434 lets furnishings across an opening compete for the gaze from a sampled camera position. Peers use the requested baseline, target variation and overlap graph. A narrow rig can share one doorway. A camera can also include the adjoining room at the edge of its image while looking along the hall.

The following first-exposure measurements use the same 24 furnished hallways, four cameras, baseline 0.5 and native 224 × 176 lossless captures with 2× SSAA. A sightline counts only when its first visible surface lies beyond the divider. Door leaves, hardware and frames are excluded. The image center follows each camera’s calibration.

| Measurement | Generator 433 | Generator 434 |
| --- | ---: | ---: |
| All four image centers see through the same opening | 6/24 | 2/24 |
| The same opening fills most of the central 20%-by-20% crop in all four views | 6/24 | 1/24 |
| At least two cameras each have 48 shared pixels inside adjoining rooms | 21/24 | 15/24 |
| Median fraction of valid target pixels supported by any other camera | 80.8% | 86.6% |

Across eight matched hallways, the median horizontal span between the furthest cameras was 0.33 m at baseline 0, 3.63 m at 0.5 and 4.71 m at 1. Independent cameras had an 8.71 m median span. An explicit reference-graph policy with zero target variation and a 6 m maximum baseline produced a 2.81 m median span. Every peer aimed within 3.5 cm of its reference target under that policy.

A separate sweep checked five trajectory positions in 256 consecutive Mixed rooms at the default baseline. All 256 rigs were admitted by both generators. All four axes crossed one partition opening on five seeds with generator 433 and one seed with generator 434. Rendering the latter room, 910051, showed three cameras looking through the passage at the start and four at the end. Individual rooms and exposure times can differ from the panel averages.

### Person-framing role in a mixed rig

Room 910093 has one stationary person in a hallway side office. We rendered
the 16-camera connected rig at 224 × 176 with 2× SSAA on native software
Vulkan. For each supported person pixel, we projected its exported world
position into the indicated peer cameras. A match required the person label
and a first surface within 12 cm at the projected pixel. Each target pixel
counts once, regardless of how many peers confirmed it.

| Exposure | 0.86.0, all views | 0.86.0, camera 2 | 0.86.1, all views | 0.86.1, camera 12 |
| --- | ---: | ---: | ---: | ---: |
| Start | 284 | 127 | 610 | 230 |
| Middle | 226 | 102 | 499 | 180 |
| End | 203 | 86 | 257 | 56 |

Every mask-supported person pixel in this fixture passed the reprojection
check in both versions. Cameras 7 and 8 confirmed pixels from camera 12
at all three exposures in 0.86.1. Training splits that omit those peers can
have different support.

A separate 32-room cohort used the same furnishings and people under six
four-camera configurations spanning baselines 0, 0.5 and 1, independent cameras, a
50% ceiling-mount prior, and all ceiling mounts. All 192 rigs passed clearance
and their configured geometry and overlap checks. With the 50% mount prior, 17
rooms had an eligible occupant. Eight assigned a ceiling camera and nine
assigned a room camera. Logical indices 0–3 received 5, 2, 5 and 5 assignments.
The shared-target profile retained the same seeded assignments.

Two mixed-rig optical fixtures used circular fisheyes. In room 910065, free
camera 2 saw 124, 136 and 102 person pixels across the three exposures.
In room 910072, ceiling camera 1 saw 309 at each exposure. Reprojection
confirmed shared person pixels at all three instants for both cameras.

Seed 4 exercises the distinction between guidance and admission. Its tight
eight-camera rig has three ceiling mounts. Logical camera 2 can meet the
person-framing requirement from its sampled pose. Requiring camera 0 to pass
the same person-content test as well exhausted the search at five cameras.
Using the shared landmark to guide camera 0 admitted all eight with their
original spacing, motion, and lens rules.
