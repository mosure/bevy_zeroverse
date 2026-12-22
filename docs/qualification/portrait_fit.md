# Human fit checks for generator 494

The tests below exercise the Anny body, the dressed mesh, sampled rooms and
native camera captures. The construction tests use metre units. Optical tests
use the room renderer and compare RGB, camera calibration and annotations.
Test-only cameras and fill lights do not change the dataset defaults.

## Population coverage

In the local sweep, mixed seeds 0 through 1023 each ran at four furniture
densities, with the human density set to 1. Each room used four cameras.
All 4,096 layouts passed, including the camera placement checks. The test
builds every dressed body, checks finite geometry, indices and foot support,
and compares the mesh against its placement bounds with 1 mm tolerance.

| Furniture density | Dressed people | In adjoining spaces | People per room |
| ---: | ---: | ---: | ---: |
| 0 | 7,331 | 538 | 1–50 |
| 0.35 | 7,875 | 516 | 1–46 |
| 0.65 | 8,323 | 526 | 1–58 |
| 1 | 8,743 | 530 | 1–52 |

The 32,272 person instances included 13 pose categories, all six outfit
families, all eight skin tone indices and all 19 hairstyle families. A
seed can reuse an individual across densities. This sweep checks generated
meshes and placements. The smaller optical checks below cover rendered views.

Changes to the seat fit can change who fits in a room and the numbering of
later occupants. The paired room results below match the wearer's seed
and task within a given layout and room seed. A match also requires the
same chair for the desk test or the same table for the conversation test.
The other population counts state which sample was tested.

## Faces in motion

The portrait fit is recorded on the face. Omitting it selects the previous
lid and lip behaviour. The measurements use the same actor seeds and evaluate
the first visible surface, including the eyelid margin and the oral cavity.

The aperture test projects both eyes at 0.2 mm spacing, frontally and at a
0.52 radian yaw. For each eye, divide the visible ocular samples during a
blink by the same eye's open area. The mouth test projects the fitted lip
and oral surfaces at 1.5 samples per mm, frontally and at 0.43 radians.
Count the samples where enamel is the first surface. These counts are in
the test raster and depend on its projection and scale.

| Mean of 192 observations per row | Prior fit | Fitted |
| --- | ---: | ---: |
| Eye area remaining at half blink, frontal | 60.64% | 52.91% |
| Eye area remaining at full blink, frontal | 16.91% | 0.93% |
| Eye area remaining at full blink, oblique | 16.50% | 1.92% |
| Visible enamel samples at rest | 16.4 | 1.5 |
| Visible enamel samples during a smile | 54.7 | 39.6 |
| Visible enamel samples with the jaw open | 363.9 | 353.2 |

The eye rows sample 96 people with two eyes each. The mouth rows use
96 people with two views each. The control disables the new fit on the
same subjects. A closed eye can still show a small sliver of the globe
at its corners. None of these 192 eyes exposed a pupil sample in a frontal
full blink. In the oblique full blink, one eye retained one pupil sample.

A separate open-eye check samples 64 people each reading, preparing
something, working seated and talking seated. It measures the visible pupil
area against a disk of the sampled pupil radius, looking straight at the
head. Before sharing downward turns between eyes and neck, 258 of the 512
eyes exposed less than 5% of the pupil. With the new fit none did. A camera
looking at the head from another direction can still see a partly covered
pupil.

The face chart and the skin normals share a small set of curved folds
around the eyes, cheeks and forehead. They are fixed to the fitted face.
They follow the skin during an expression but do not appear or disappear
when the wearer smiles. In 2,048 adult samples, 1,711 had at least one
visible fold in the chart. All four quarters of the sampled age parameter
included both smooth and lined faces. The contribution uses the existing
skin mesh, pigment chart and material.

The skin folds need the face coordinates even where a narrow band of
pigment marks the eyelashes. The mesh builder computes the skin normals
before assigning the lash texture coordinates to the final corners. In
room 543 the test compares the same people with and without that pigment,
both at rest and with facial motion bindings. Only the UVs of the eyelid
margin may differ. Positions, normals and triangle indices must agree.

The optical check in room 547 holds each face and the lighting fixed.
The smooth and detailed renders agreed on the calibration, pose, depth
and semantic label buffers in all four views. The comparison covers
two people at two angles on native software Vulkan.

## Hair and facial hair

For beard edges, the paired check generates 96 heads and cycles through
stubble, boxed beards and chinstraps. It finds vertices shared by bare skin
and facial hair in the finished mesh. A seam that lands deep in the
pigment pattern can leave a dark stripe. The number of boundary vertices
more than 8 mm into the pattern fell from 2,428 of 13,738 to 10 of
16,541. The number of interior vertices covered by more than 3 mm of
pigment rose from 16,183 to 17,102. These distances are measured in the
mouth and chin chart, whose scale follows the wearer's features.

The fitted groom uses the same reflectance as the surrounding skin.
The coverage used to blend the colour also determines the roughness.
A 64 × 64 roughness texture with all mip levels costs 21,844 bytes per
wearer in addition to the colour chart. The renderer binds it in the
existing roughness slot. No texture is generated at playback time.

In 384 forehead profiles covering 96 heads, the 95th percentile of the
steepest rise over run at the hairline fell from 4.44 to 1.37. Median
crest height stayed at 10.6 mm. The check measures the transition from
the root into the groom, separately from the volume of the haircut.

In swept and side-parted cuts the raised hair could follow a different
curve from the exposed scalp, leaving two parallel grooves. The check
alternates these two styles on 192 heads with a common scalp shape. Of
these, 155 had a part. It samples 794 cross sections at 1 mm spacing
and measures dips relative to both neighbours 6 mm away, excluding the
part itself. Initially 20 heads had a second dip over 3 mm deep. None
did after using the part to guide the shape of the raised sections.
The deepest dip went from 7.53 to 2.80 mm. The camera check views two
of the cuts in room 559 from above and at an angle.

At the tip of a part, projecting the split point under the skin left
a triangular opening against the next uncut face. The independent
projection hit back faces at five of 6,869 probes where the camera saw
the room. Checking every pixel in the two overhead views revealed 42 and
36 missing pixels. The two banks now meet on the neighbouring edge. A
triangle on each side closes the tip down to the scalp. Those 78 pixels
returned to the person mask and neither side view changed its silhouette.
The test now samples at pixel centres throughout the four views. All
109,998 visible hair probes matched the person label. The 95th percentile
of absolute depth error was 0.001 mm in each view. This check applies to
these four close-ups. A sparse check alone missed most of the opening.

The height check separates the scalp from loose locks. It uses the fitted
eye line and crown in the rest pose. Neither a raised brow nor the choice
of glasses sets the hairline. In 17 coworking rooms from 543 through 559,
112 full cuts had a forehead pigment transition. At 2 mm intervals across
the central 84 mm of each face, a frontal depth test measured the first
visible scalp above the highest point of the brow, ignoring the fringe.
The median gap increased from 23.9 to 35.2 mm, and the minimum from 0.5
to 15.5 mm. The two captures of person 164 in room 547 show why the
distinction matters. The roots had almost reached the eyebrow, leaving
little room for a separate sweep of hair.

A separate fringe check covers 64 straight, 64 swept and 64 parted cuts.
It checks triangle orientation on the head before skinning, then checks
the posed positions. The 1,611 sections had 14,499 intervals on their
visible ends. Median spacing was 1.72 mm and the 95th percentile was
3.72 mm. Reallocating one row keeps each section at 90 vertices.
The exact density of the rim is independent of the choice of camera.

The fringe leaves the scalp more gradually on short locks. Its outer
surface follows the projected head normal near the roots. For the 39
heads with visible bangs in the coworking check, sample the frontmost
hair every millimetre along columns spaced 2 mm apart. Of 1,431 columns,
1,385 crossed from fringe to scalp in both versions. The median change
in interpolated shading normal over that step fell from 27.8° to 4.3°.
None of the sampled columns crossed back into the fringe a second time.
This comparison holds the fitted hairline fixed.

The clipper test measures the difference in linear RGB between the skin
and the hair chart along the actual cut contour. In a controlled sample
of 53 wearers across ten rooms, the length-weighted difference fell
from 0.055 to 0.011. The fixture assigns short cuts to a subset of the
people to cover a range of head shapes, skin pigments and hair colours.

For partial coverage, the seeded population of 4,096 adults included
3,600 full cuts, 200 bare heads, 109 with frontal recession alone, 77 with
crown loss alone and 110 with both. The distribution of haircut types and
the centres of the openings are preserved. Mesh height, parting, normals
and colour all follow the same scalp chart.

The contour test isolates 146 crowns without frontal loss from 1,024
short-cut seeds. It removes the original shear and aspect ratio before
checking 16 directions per head. The band between 10% and 90% pigment
coverage grew from 14.1 to 24.6 samples on average at a spacing of 0.01
chart units. All 146 heads showed at least 12 percentage points of density
variation at the previously uniform half-coverage radius. A separate
temple check found 176 and 165 distinctly deeper hairlines on either
side. Older manifests without the thinning parameters retain their
original density field.

The short-cut pigment chart can vary the share of pale fibres around
the temples using the existing comb direction and taper. A controlled
test varies this contribution while holding pigment and scalp geometry
fixed. Both sides of the cut must respond. All uncovered texels and
the central strip must remain byte-identical. Other cuts use a single
mixture for the existing fibre material.

The 8,192-seed test uses equal-width intervals on the adult shape axis,
from 0.67 to 1.0. It samples the appearance before the choice of haircut.
Hair with some silver accounted for 219 of 2,025 people in the first
interval, 377 of 2,069 in the second, 660 of 2,030 in the third and
1,098 of 2,068 in the fourth. Every interval included both fully pigmented
hair and a substantial share of pale fibres on some heads. These frequencies
describe a synthetic training distribution.

## Clothing

The panel test builds each person twice with the same outfit and pose.
Remove the optional tension program for the reference build. Measure
front-facing fabric between 24% and 87% of the distance from the pelvis
to the shoulders, within 76% of the shoulder half-width and at least
35 mm forward of the torso axis. Weight each triangle's area by the
positive part of the downward component of its unit normal minus 0.35.
This measures how far cloth folds back under itself in front of the torso.
It is sensitive to the cut and posture. It does not detect every kind of
self-intersection.

The standing blazer in cycling studio 93010 had a pronounced fold under
the chest. The weighted area went from 22.68 to 5.98 cm². Across 128
people in four standing and seated poses, the mean went from 12.91 to
3.80 cm² and the 95th percentile went from 39.42 to 14.63 cm². The
area decreased in 114 of the 128 pairs. The two builds had identical
joint locations and identical vertices on the eyes, lips and shoes.
The adjustment runs once at fitting time, before binding the garment.

In the eight-person clothing fixture, stitch geometry went from 187,688
triangles to 8,420. The new narrow strips carry the endpoint skin weights
of the garment. The paired uncached mesh benchmark also counts the full
dressed figures. On the same eight people it counted 551,443 triangles
with the earlier fit and 328,549 with the current one, a 40% reduction.
This comparison switches the portrait, groom, garment and palm fitting
parameters together. In two local runs, median time per person went
from 28.50 to 26.29 ms and from 26.56 to 23.02 ms. Each run alternated
the order of the two builds over seven timed batches after warm-up,
with the core crate at test optimisation level 1 on a shared CPU.
These timings exclude camera search, rendering, material baking,
training and the steady-state body cache.

Shirts and polos with a turned collar have a folded edge on the three
free sides of each wing. The button set shares a finish within an outfit.
The fasteners take their position, surface normal and skin weights from
the sewn placket where present. The close camera test projects the actual
triangles into the calibrated camera, checks the first visible surface
against depth and the person label, and counts occlusion separately.
This catches a button centre buried in the band even when the rim is visible.
In room 549, four views covered 104, 182, 314 and 83 button pixels.
All 683 agreed with the first surface and label. The last view looks
past a raised hand to see the band collar on person 183.

## Room placement and pose

The seat sweep compares every dressed vertex with the placement envelope
in 170 rooms. Seeds 71 through 80 and 543 through 566 use Conference,
Cafeteria, LectureHall, OpenOffice and Coworking layouts at density 0.65
and human density 0.25. All 669 seated meshes stayed within the 3 mm
geometry tolerance. Conference seed 71 also runs with three cameras in
`populated_training_rooms_admit_multiple_cameras_with_valid_geometry`.

The worktop and display checks use seeds 543 through 606 in Coworking,
OpenOffice and Conference rooms at density 0.52 and human density 1.0.
Display hits require both eye rays to intersect the same active panel.
A worker may attend to their hands or look away from an available screen.
Of 230 workers with a display on the work surface and no hand fixation,
94 looked at the display with both eyes, including 89 of 157 at desks.
All 75 explicit targets hit a panel with both rays. This measures
intersection with the display mesh. It does not test image readability.

For those 75 people, replay 97 instants each, retaining the same motion
and switching only the eye correction for the selected screen. Both
eye rays hit the same screen in 5,557 of 7,275 poses, up from 4,628.
When the head motion changed the required gaze by less than 0.16
radians (3,985 samples), mean angular error to the target fell from
4.57° to 1.73°. The 876 glances of 0.29 radians or more were unchanged.

The same rooms included 1,113 matching seat, person and task combinations.
Of 345 matched desk workers, 285 originally held both wrists more than
10 cm above the worktop. This fell to 45. Workers with an assigned palm
contact rose from 32 to 59.
Other positions include a hand at rest on a lap or near an armrest.
The motion tests measure the moving skinned surfaces against clothing,
chair pads and worktops. The pickup check covers the approach and release
between free reach and the committed two-handed grip.

The first arm fit check used the first 19 seeds of each of those three
layouts. Among the same 433 seated people outside exercise stations, 7
had forearm or hand samples more than 5 mm inside the dressed torso.
Of 209 with pads, 21 had an armrest intrusion over 3 mm. Both counts
fell to zero. Adjusting the seat and leg fit later exposed new failures,
including a listener whose forearm could only clear the chair by turning
forward or lifting. The solver now tries up to five additional wrist
positions for an obstructed free arm.

The final arm fit check repeats these 57 rooms and adds 260 mixed rooms
(0–259) and 12 conference rooms (93000–93011). Those groups admitted 422
and 1,152 sitters respectively, with 202 and 495 padded chairs. None
exceeded the torso or armrest thresholds. No sampled arm surface was
buried more than 10 mm in the upper 70 mm of a desk or table. These are
resting pose checks on fitted surfaces and pad volumes. They cannot
rule out all collisions in other poses.

The fast-motion check uses ten seeds in each of Coworking and OpenOffice.
It samples 21 instants per active person. In the 25 active desk poses, 14
moved a wrist by more than 8 cm. The three active people with a planted
palm kept that wrist fixed. The same run checks arm clearance against the
shirt, chair pads and desktop at those instants.

Another test requests fast motion in 60 furnished rooms. It uses seeds
93000–93005 in hallways, coworking spaces, conference rooms, cycling
studios, fitness rooms and yoga studios, plus 93000–93023 in gymnasiums.
The sampler admitted all 333 selected people across 14 actions, including
54 walkers and 65 seated participants. Ten of 12 pickup proposals
produced a pickup. The count of actions reflects this test mixture.

## Seat fit and foot support

The contact sweep uses mixed rooms 0 through 259, both densities at 0.7
and no cameras. It includes upright sitters at work surfaces in the main
room. For each admitted sitter it replays the earlier flat-foot solve
with the same wearer, outfit, chair and leg lengths. The two poses share
the same seat height. This is a local pose comparison. Regenerating a
whole room with the earlier solver can change who gets a seat.

Two grids of rays spaced 6 mm apart sample the dressed leg and actual
chair meshes. The top view covers the underside of the thigh near the
front edge. The front view checks the calf against the lip. Each ray uses
the full interval between the nearest and farthest sampled surfaces, so
an air gap between the thigh and calf can count as an overlap from above.
The check excludes the back of the seat, the lower shin and the armrests.
It also compares triangle winding with vertex normals near the contact.

For the same 667 sitters, the number of top-view overlaps deeper than
1 cm fell from 274 to one. The exception is person 72 in room 35. At the
largest reading the ray at local X = 114 mm and Z = −234 mm hits the
underside of the thigh about 5 mm above the pad. The calf is below the
pad. Their combined interval spans the full 25 mm of cushion on this ray.
The front view found no overlap for that sitter. Across 72,072 front
samples, the largest measured overlap was 0.09 mm. All 199,298 tested
triangles passed the normal check. The largest gap between a sole and
the floor was 2 mm. This sample includes 305 flat-footed sitters and 270
with a heel angle over 0.1 radians.

In a separate fixture spanning 96 shoe shapes and heel angles between
0.16 and 0.435 radians, the median length of tread within 2 mm of the
floor changed from 14.6 to 59.9 mm. Every pair of measurements used the
same last, heel pitch and support plane. The ankle collar moved by less
than 0.001 mm. This measures the span of samples near the floor, which can
include gaps between tread samples. It does not measure weight or force.

## Chairs, sleeves and hair

The backrest check adds conference rooms 93000 through 93010 and 93026 to
the 260 mixed rooms. These use a furnishing density of 0.65 and a people
density of 0.85. The sampler reserves space for a dressed shoulder, changes
the seat position or torso angle when needed and keeps a palm planted in
world coordinates. Only loose chairs with space behind them can slide.
The arm fit checks a sleeve against the ribs, the edge of the backrest,
both arm pads and their supports.

The initial seating pass precedes wiring. The last sleeve and backrest
adjustments follow it. In mixed rooms 393, 412 and 962, final chair
positions could obstruct an installed lead. The adjustment now tests
the routed segments and plugs. In conference room 122, chair 31 blocked
outlet 189 even with every person removed. A loose chair has to preserve
the same 25 mm margin around a floor outlet in either placement order.

The comparison retained the same 861 seated people. Before fitting the
backrests, rays through the torso and clothing found 227 people extending
at least 1 mm behind the chair. For hair the count was 64. Neither check
found any after fitting. These tests use the outside of the cushion as
the rear limit. They allow pressure against its front surface.

An independent test intersects the triangles of the chair and the dressed
body more than 50 mm above the seat. It includes armrests, even where a
backrest ray misses them. No crossing was detected in these 861 resting
poses. This check excludes the lower seat cushion and coplanar contact.

Four separate optical tests cover the chair geometry used for these fits.
They check the seat and lower frame against rendered depth and semantic
labels in rooms 450293, 450042, 450009 and 467124. All nine chairs had
matching lower surfaces. Across those chairs the largest per-chair 95th
percentile depth error on matched samples was 0.0011 mm.

The motion check sampled 150 seated people over 3,750 frames. Of
5,470,646 hair samples over the chair, none passed through its rear or
entered the dressed shoulder surface. Two cuts reached more than 5 mm into
the front of the cushion. The largest readings were 8.1 mm on person 194
in room 93010 and 11.9 mm on person 181 in room 28. These are geometric
measurements. The renderer does not simulate compression of upholstery.

## Attention at the table

The sampler chooses among occupants of the same table using a separate
seed per ordered pair. It checks facing, viewing distance, a comfortable neck
turn and the path between the two people. A rejected proposal leaves the
original pose available. The screen sampler also checks the installed panel
normal and retains an explicit hand task. Both use a fitted estimate of the
eye locations during layout so sampling never has to build a face mesh.
The stored neck turn and fixation distance let a saved room replay the pose
without resolving a partner ID.

The independent check builds the actual posed meshes. For each speaker or
listener, measure the angle from each eye to the midpoint of another person's
eyes, keeping the larger error. Count the closest alignment among visible
partners within 60 degrees of forward, 0.60 to 5 m away. This measures the
resting pose. During animation, glances and head turns can leave that region.

The 72 rooms in this check use seeds 93000 through 93023 in Conference,
Restaurant and Cafeteria at density 0.65 and human density 0.85. Of 367
matching speakers and listeners, 283 had a visible tablemate in both
runs. Of these 283, the number looking within 6 degrees of a tablemate
rose from 18 to 159. Median angular error fell from 19.62 to 2.78
degrees. Visibility can change with the head pose, even in the same seat.

The complete final sample contained 425 speakers and listeners. Among
the 334 with a visible partner, 186 came within 6 degrees and 107 were
looking more than 15 degrees away from every visible partner. For 175
deliberately directed looks, median error to the selected partner was
1.30 degrees and both eye paths cleared the scene blockers in every case.

An independent movement check uses the 12 conference rooms from the
backrest fixture. With the seated policy it sampled 33 instants per
person. Of 74 people seated at tables, 53 were active. Of those, 52
turned their head at least 1° from its starting orientation and 29 moved
at least one wrist over 10 cm between sampled poses. With the general
dynamic preset, 25 of 33 table occupants were active and 16 of those
moved a wrist over 10 cm. The two policies can select different occupants.

The supported-hand replay uses Mixed rooms 5 and 2 at generator 564.
In room 5, participant 216 rests the right palm on the table. In room
2, participant 59 rests the left. During a gesture the free wrist must
travel more than 8 cm from its fitted pose while the planted wrist and
palm stay still. The ordinary CPU test checks both sides.

The native optical replay captures eight exposures and returns to the
first. A monitor can hide the planted hand even when the face is visible,
so the camera checks the sightline to the hand as well. Each exposure
must show at least 12 person pixels whose depth unprojects within 5 cm
of the exported palm. The exported joints must follow the skinned pose
within 1 mm. Rewinding must restore RGB, depth, semantic labels and the
joint record exactly.

A separate comparison in room 93003 uses the portable render settings,
locks the observing camera and changes the requested count from one to
four. Each of three exposures matched on 19,200 depth and semantic
pixels with zero peak RGB difference.

## Standing exercises

Open office 93003 places two people near a staircase and other occupants.
Before the change, both a full stretch and a reduced stretch failed for
both people. The first conflict was with a neighbour and the second with
installed geometry. In each case the test used the empty corner of a
rotated box as part of the reservation.

The new test keeps the original proposal order. Only on a conflict does
it follow the same bone transforms in room coordinates. Each five-interval
block includes both endpoints, and the two enclosures contain the same
moving vertices throughout linear playback. The solver reserves the
intersection and still checks the camera, people and installed triangles.
The regression moves one participant onto the other to check that a
genuine obstruction prevents both clips from playing.

The paired check uses seeds 93000–93015 in OpenOffice, Gallery and
Coworking, at furniture density 0.65 and human density 0.85. It selects
the exercise once, keeps the same room and dressed bodies, and compares
the preparation rules for 493 and 494. Reduced gestures use 60% of the
proposed amplitude.

| Motion | Proposed | Admitted before | Admitted now | Original amplitude before | Original amplitude now |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stretch | 139 | 105 | 119 | 102 | 111 |
| Sway | 139 | 118 | 126 | 106 | 121 |

One room in each comparison also changed the motion of an occupant
on a support. A separate check with those support rules held fixed
reproduced the same totals for stretching. The paired test alternates
the order of preparation. In one local run the combined times for both
motions were 3.84 seconds before and 3.83 seconds after, excluding
geometry construction, camera fitting and rendering. A room with no
standing proposals contributes no time. These timings are indicative.

In room 93003 the exercise camera recorded person 122 moving in both
cases. Between the first two selected exposures the stretch changed
1,518 silhouette pixels and the sway changed 899. Across the first two
transitions, the larger count of person pixels with valid optical flow
over one pixel was 5,956 for stretching and 5,955 for swaying. Returning
to the initial exposure reproduced RGB, depth, labels and joint positions.

## Routes supplied to the motion model

The separate motion planner uses the same furnished rooms. The duration
check uses 24 seeds from 120 through 143, two cameras, human density 0.85,
furniture density 0.6 and a limit of two motion actors per room. The six
layout selections are Hallway, OpenOffice, Courtyard, Mixed, Conference
and Gallery.

At each duration the planner produced 43 requests, of which 38 included
a gait. Summing the horizontal lengths of consecutive waypoint segments
gave the following distances for those 38 requests.

| Frames | Median path | Longest path |
| ---: | ---: | ---: |
| 80 | 3.37 m | 4.14 m |
| 160 | 6.67 m | 8.18 m |
| 480 | 10.41 m | 14.76 m |
| 640 | 10.41 m | 14.76 m |
| 1,200 | 10.56 m | 14.76 m |

These measurements cover planning only. The check does not invoke model
inference. The rendered movement tests use the procedural motion path.

## Camera framing in an occupied room

The person assigned to a seat and the camera assigned to frame a person
are separate choices. For a regression case, use mixed seed 114, furniture
density 0.65, human density 0.25, clutter probability 1 and three cameras.
The first search found isolated reference views but no suitable partner.
The existing second search can now spend a blocked proposal on an earlier
view of a person from the same logical camera. It keeps the original lens,
gaze and path, then checks visibility, clearance, overlap and rig geometry
with the new reference. A view cannot move to another logical slot.

The regression checks the three views against the camera policy, including
the path lengths, the required person view, every reference edge and
group spread. Starting with zero cameras and requesting three later must
keep the people and furniture unchanged. Generating all three directly
must produce identical cameras and sampling diagnostics.

The close portrait test uses a separate pair of manually aimed cameras.
In coworking room 90102, the second camera aimed through a divider 22 cm
from the lens. The test now orbits the pair at fixed ranges until the
lines to the eyes and the framing targets clear the room and other people.
It keeps the sampled actor, the minimum shared pixel count and the
calibrated depth and position checks. Both views passed reprojection on
every person pixel. The close view counted 38,573 person pixels with
support in the other view, and the wider view counted 6,204.

## Clothing visibility in a crowd

Having a skeleton inside the camera frustum does not establish that its
clothes are visible. In lecture hall 86, two stationary 640 × 384 cameras
view the class from opposite sides of the aisle. The test repeats the
exposure after substituting an opaque green material for the upper
garments. The camera poses, calibration, depth, semantic labels and
co-visibility must stay identical. The substitution is confined to the test.

For each seated person, an independent rasterization predicts the depth
of the upper garments. A desk or other surface more than 1 mm nearer
excludes that pixel. For the remaining probes, the test checks for the
person label and a depth match within 1 mm, then checks the colour response.
It checks each wearer with at least 32 exposed probes separately so a
large shirt in the foreground cannot hide a failure farther away.

| Camera | Seated people tested | Exposed probes | With support in the other view | Green responses |
| --- | ---: | ---: | ---: | ---: |
| Left | 18 | 8,679 | 2,700 | 8,519 |
| Right | 18 | 10,363 | 3,419 | 10,055 |

Both views covered the same 18 people. Of 19,042 probes, 19,037 agreed
with depth and semantics, and 18,574 also showed the colour change.
This check measures upper garments in one furnished room. It does not
measure every layer of clothing or guarantee visibility in all rooms.

## Repeat locally

Use the repository toolchain. The following checks work without a graphics
device. Limit the test thread count on a shared workstation.

```sh
zeroverse_human_tests() {
  cargo test --locked -p bevy_zeroverse --features human_motion --lib -- \
    --test-threads=1 --nocapture "$@"
}
zeroverse_human_tests humans:: human:: human_motion::
zeroverse_human_tests lash_root_pigment_preserves settling_the_sleeves_cannot easing_the_chair_back
zeroverse_human_tests isolated_breakroom_anchor crowded_breakroom
zeroverse_human_tests fitted_table_gestures_leave_either_supported_hand_in_place
zeroverse_human_tests --ignored seated_bound_audit seated_worktop_census fitted_screen_attention
zeroverse_human_tests upright_sitter missing_pan_data perched_shoes_roll sideways_and_failed_reaches
zeroverse_human_tests --ignored dressed_thighs_clear_the_front_of_installed_seats
zeroverse_human_tests --ignored display_gaze_census fitted_cheek_population benchmark_fitted_pigment_maps
zeroverse_human_tests --ignored tablemate_sightlines
zeroverse_human_tests --ignored meeting_motion_in_occupied_rooms
zeroverse_human_tests standing_stretches_keep_their_actual_sweep
zeroverse_human_tests --ignored fitted_standing_population
zeroverse_human_tests --ignored population_of_worn_fringes_has_complete_supported_sections
zeroverse_human_tests compact_suite_cafe_keeps elevated_shoes_touch_their_support
zeroverse_human_tests --ignored broad_full_human_occupancy_preserves_geometry_and_layout
zeroverse_human_tests --ignored dressed_seated_census dressed_seated_mixed_room_census
zeroverse_human_tests --ignored desk_motion_fitted_population fitted_lip_population
ZEROVERSE_CHECK_POSE_BOUNDS=1 zeroverse_human_tests --ignored fast_furnished_room_panel
export ZV_EYE_COUNT=96
ZV_PORTRAIT_LEGACY=1 zeroverse_human_tests --ignored measure_fitted_aperture measure_resting_mouth
zeroverse_human_tests --ignored measure_fitted_aperture measure_resting_mouth measure_near_and_far_attention
zeroverse_human_tests --ignored benchmark_worn_portraits benchmark_root_fade benchmark_actor_face_charts
zeroverse_human_tests --ignored benchmark_actor_mouth_maps benchmark_coiled_fibre_templates cached_human_fields_cpu_benchmark
zeroverse_human_tests --ignored measure_human_routes_by_clip_duration
zeroverse_human_tests bright_and_dark_forehead adults_keep_both_smooth lines_require_a_fitted
zeroverse_human_tests --ignored clipper_hairline_census backrest_contact_population
zeroverse_human_tests front_roots_follow_the_skull folded_arms_and_loose_hair
zeroverse_human_tests close_seats_clear_the_sleeves fitted_roots_turn_with_the_head
zeroverse_human_tests --ignored seated_locks_clear_both_the_jacket_and_the_chair_during_turns
zeroverse_human_tests height_controls_run_at_the_hairline combed_crowns_have_only_one_part tapered_part_rejoins
zeroverse_human_tests flat_stitching_keeps_the_fitted_cut tight_office_chairs
zeroverse_human_tests hair::coverage scalp_openings_are_present thick_blazer_spans local_tension_keeps
zeroverse_human_tests --ignored qualify_overhanging_cloth
zeroverse_human_tests pigmentation_is_diverse local_silver_follows
```

The following native tests need a Vulkan device. A software adapter works.
Use a fresh output directory so two runs never overwrite the same images.

```sh
out=$(mktemp -d)
zeroverse_human_tests --ignored formed_and_padded_frames_in_lecture_rows
zeroverse_human_tests --ignored standard_and_tablet_frames_in_lecture_rows
zeroverse_human_tests --ignored star_levelers_in_conference_room
zeroverse_human_tests --ignored fitted_chair_cushions_and_bolsters
ZEROVERSE_PART_LINE_PNG="$out/part.png" zeroverse_human_tests --ignored combed_parts_render_from_above_and_in_profile
ZEROVERSE_RELIEF_PNG="$out/skin.png" zeroverse_human_tests --ignored fine_facial_folds_follow_the_wearer
ZEROVERSE_CLIPPER_PNG="$out/taper.png" zeroverse_human_tests --ignored silver_tapers_render
for case in arm elbow high low drape
do
  ZEROVERSE_CHAIR_PNG="$out/$case.png" ZEROVERSE_CHAIR_FIT="$case" \
    zeroverse_human_tests --ignored seated_hair_and_elbows_at_the_backrest
done
ZEROVERSE_PAN_PNG="$out/seat-19.png" \
  zeroverse_human_tests --ignored seated_legs_and_shoes_seen
ZEROVERSE_SEAT_COWORKING=1 ZEROVERSE_PAN_PNG="$out/seat-156.png" \
  zeroverse_human_tests --ignored seated_legs_and_shoes_seen
ZEROVERSE_REACH_PNG="$out/reach.png" \
  zeroverse_human_tests --ignored a_supported_palm_stays_on_the_table
ZEROVERSE_REACH_SEED=2 ZEROVERSE_REACH_PNG="$out/reach-left.png" \
  zeroverse_human_tests --ignored a_supported_palm_stays_on_the_table
for seed in 93006 93009
do
  ZEROVERSE_PORTRAIT_FILL=1 ZEROVERSE_PORTRAIT_SEED=$seed \
    ZEROVERSE_FACIAL_PNG="$out/face-$seed.png" \
    zeroverse_human_tests --ignored seated_expressions_change_first_surface_rgb_and_depth
done
ZEROVERSE_POPULATION_PNG="$out/coworkers.png" \
  zeroverse_human_tests --ignored four_sampled_coworkers_render_their_own_faces_and_clothing
ZEROVERSE_HANDS_PNG="$out/hands.png" zeroverse_human_tests --ignored seated_hands_render_at_gesture_distance
ZEROVERSE_JAW_PNG="$out/jaw.png" zeroverse_human_tests --ignored trimmed_cheeks_and_lip_edges
ZEROVERSE_ORBITS_PNG="$out/eyes.png" zeroverse_human_tests --ignored fitted_eyes_and_visible_lid_margins
ZEROVERSE_PORTRAIT_PNG="$out/portrait.png" zeroverse_human_tests --ignored room_portrait_keeps_calibration
ZEROVERSE_CLASS_PNG="$out/class.png" ZEROVERSE_CLASS_CONTROL_PNG="$out/green.png" \
  zeroverse_human_tests --ignored upper_garments_are_visible_on_the_same_students
ZEROVERSE_FAST_PNG="$out/stretch.png" zeroverse_human_tests --ignored standing_stretch_rewinds_rgb_depth_flow_and_projected_pose
ZEROVERSE_SCALP_PNG="$out/scalp.png" zeroverse_human_tests --ignored receding_hair_and_exposed_crowns
ZEROVERSE_COLLAR_DETAIL=1 ZEROVERSE_COLLARS_PNG="$out/collars.png" \
  zeroverse_human_tests --ignored naturally_sampled_collars
ZEROVERSE_MEETING_STRIP="$out/meeting.png" \
  zeroverse_human_tests --ignored meeting_participants_move_and_rewind_at_the_same_exposures
zeroverse_human_tests --ignored seated_gaze_changes_only_color seated_exchange_skin_and_pose_seek_together
zeroverse_human_tests --ignored changing_camera_count_preserves_observed_dynamic_geometry
```

Each conference portrait has three expressions across the top and matching
exposures with the face held still underneath. The optional fill is fixed
for both rows. To inspect consecutive RGB frames, set
`ZEROVERSE_PORTRAIT_STRIP` to a separate PNG path, set
`ZEROVERSE_PORTRAIT_CENTER` to `blink` or `speech`, and repeat the expression
test with seed 93009. That run exports a 33-frame strip instead of the
comparative grid. The meeting strip shows the same 33 instants from two
cameras, one row per view.
