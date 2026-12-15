# Service counters and dining circulation

Generator 482 places the service counter and its pastry case or tray return
as a pair where space allows. The customer's edge is local +Z. The pair can
face any of the four directions, with either order of fixtures and a
separate recess for the second fixture. Recovery tries positions without
resampling sizes. A failed pair leaves no partial reservations. A small bay
can still fit the fixtures separately.

Queues, menus, bins, seating and dining rows use the installed positions.
An order point has a full-width approach even without a queue. The staff
side needs room to work and to turn around an end of the counter. A side
installation can also need a crossing to the main aisle. The generator
reserves these connections before fitting tables. Cafeteria rows use
dining chairs that people can sit in. Lecture rows retain their folding-seat designs.

Restaurant side stations allow loose dishes, plate stacks, folded cloths,
cups and dry glassware. Glasses use the same stock as their dining room.
The guest edge keeps a 225 mm strip free for passing dishes.

Starting with generator 486, café pastry cases reserve space behind the
rear handles. The case needs 0.91 m for staff and the main counter needs
1.00 m. Both lanes start 50 mm from the cabinet. If a recessed case comes
too close to the wall, the pair can move inward together. The rear
clearance stays optional in older records. Front-loading tray returns
and gallery cases keep their existing placement rules.

## Seeded comparison

Use `IndoorManifest::generate_with_humans` for seeds 487000–488023, with
zero cameras. For offset *i* from the first seed, choose café, cafeteria,
restaurant or public suite by *i* modulo four. Cycle density through 0.15,
0.45, 0.75 and 1.0 every four samples and human density through 0, 0.15,
0.5 and 1.0 every 16 samples. The sweep checks every layout and 64 full
geometries. Generators 481 and 486 both produced all 1,024 layouts. The
256 suites included 144 dining stations. The 512 standalone cafés and cafeterias kept
all 1,024 fixture dimensions. The new placement order changes object seeds.
Use the original generator to reproduce older datasets.

| Check | Before | Revised |
| --- | ---: | ---: |
| Main counters with a solid obstruction within 0.80 m across any part of the front | 285 / 912 | 0 / 912 |
| Obstructed pastry cases or tray returns on the same test | 74 / 656 | 0 / 656 |
| Queues attached to the service face | 291 / 500 | 404 / 404 |
| Café counters facing 0°, 90°, 180° and −90° | 256, 0, 0, 0 | 91, 73, 37, 55 |
| Cafeteria counters in the same order | 256, 0, 0, 0 | 72, 55, 57, 72 |
| Distinct counter setbacks to the nearest cm in standalone cafés | 1 | 56 |
| Distinct counter setbacks to the nearest cm in standalone cafeterias | 1 | 51 |
| Accepted seating capacity in cafés | 1,514 | 1,572 |
| Accepted seating capacity in cafeterias | 2,125 | 2,521 |
| Accepted seating capacity in restaurants | 3,238 | 3,112 |
| Distinct multisets of items on restaurant stations | 4 | 77 |
| Restaurant stations carrying only dishware | 256 / 256 | 25 / 256 |

The comparison counts a queue as attached when the near edge is within
0.35 m of the face and overlaps it laterally by more than 0.33 m.
Generation additionally checks containment in the customer approach.
Some rooms no longer fit a queue or as many seats.

A separate furniture check flood-filled the program rectangle from the
first circulation reservation at 60 mm pitch using discs of radii 0.23
and 0.29 m against oriented solid footprints. All customer positions,
counter staff positions and pastry case backs were reachable for both
sizes. Positions are 0.51 m beyond the midpoint of a face with 0.11 m
tolerance. A 35 mm repeat passed for 30 selected layouts. This measures furniture
placement inside each program, excluding moving people, structural obstacles and
routes from the building entrance. The normal placement checks still test
structure, floor and headroom.

With the larger disc, 10 of the 339 pastry case backs were unreachable
before the new clearance rule. All ten passed the finer check. Using the
same depth as the main counter on every case had closed the staff entrance
in café 487624. The shallower case lane leaves room for a side installation
there. Across the 912 service areas the final rule reduced total seating
capacity from 8,907 to 8,903 relative to generator 485. The queue count
stayed at 404.

## Generation cost

Including the new access rules, the 1,024 zero-camera rooms averaged
41.54 ms per layout, compared with 41.31 ms before the service changes.
The medians were 20.45 and 19.33 ms respectively. These separate runs
do not establish a general speedup.

The new layouts admitted 972 people across the 64 cafeterias at full
attendance demand, up from 878. A profile of that group showed 43,687
table clearance builds. Chair insertion now constructs the paired desk or
table and the chair's local collision shapes lazily, once for that search.
Every trial still transforms them and checks the current screens, nearby
people and alternative poses. Other tables use their own solids.

To isolate reuse, replay the first 128 seeds in each block of 256 from
the sweep with and without the cache. Alternate the starting build in
the order uncached, cached, cached, uncached. Generation time for those
512 rooms fell from 24.91 to 20.61 seconds on a single low-priority core.
All 1,024 zero-camera manifest hashes and 128 three-camera hashes also
matched in the separate full comparison. Three-camera generation time
for that comparison was nearly unchanged at 27.75 and 27.85 seconds.
These development timings exclude validation, asset preparation,
rendering and training. They isolate the seating change before the new
pastry-case clearance requirement.

## Camera checks

Repeating the first 128 layouts with three cameras passed layout and full
geometry validation in every case. After removing camera records and
sampling diagnostics, all 128 serialized worlds matched the zero-camera
versions byte for byte. The native test
`lateral_service_line_agrees_with_optical_depth` aims at the service line
in cafeteria 487001. It compares the depth attachment at semantic interior
pixels against independent triangle intersections using the exported camera
calibration. Counter, tray return and queue barrier each had a 99th-percentile
error under 0.005 mm at 512 × 320 with 2× supersampling on software Vulkan.

The other check kept the sampled camera poses. Generate grocery stores
486001 and 486002 at densities 0.45 and 0.72, café 487008 at 0.75,
cafeterias 487001 and 487013 at 0.15 and 1.0, and restaurant 487014 at
1.0. Use zero human density and one still exposure with four cameras,
Auto quality, 512 × 320, 2× supersampling and sensor effects disabled.
Compare the default sampler with a second run using fisheye probability
0.6, circular probability 0.45 and elliptical probability 0.10. The
second run produced 14 fisheyes and 10 pinholes. The rigs may differ
in pose and visible content.

Count each pixel carrying a counter, queue barrier, tray return,
dishware, drink container, food, retail fixture or appliance label
once. For pixels with a co-visible peer, project the decoded world
position through each marked peer's calibration and inspect the pixel
containing that projection. The distance checks require at least one
matching semantic class within the specified 3D distance. The last
row separately repeats the symmetric tangent-plane check using the
exported view normals and positions with 5 µm of additional rounding
tolerance.

| Source pixels | Pinhole rigs | Mixed rigs |
| --- | ---: | ---: |
| Selected | 351,643 | 174,800 |
| Marked shared | 278,621 | 102,243 |
| Same class within 35 mm | 272,876 | 93,496 |
| Same class within 70 mm | 277,072 | 99,741 |
| Same class within 150 mm | 278,176 | 101,784 |
| Same class at any distance | 278,608 | 102,239 |
| At least one peer passes the surface check | 278,621 | 102,242 |

Of 8,747 mixed-rig misses at 35 mm, 8,743 still had the same
class farther away. An oblique or distant surface can span much more than
35 mm along a single pixel. The 35 mm check is a diagnostic. It does
not define co-visibility. The worst per-view 99th-percentile difference
between unprojected depth and decoded position was below 0.0021 mm.
Replays with normals enabled reproduced the class counts in all 48 views.
These checks measure geometric consistency. A class match cannot establish
object identity or the visibility of reflections or refracted light.

Counting each source and peer separately gave 699,418 marked pairs.
Four failed the decoded surface check, all in grocery store 486002.
The projected samples were within 0.00013 pixel of a pixel boundary.
In all four cases the adjacent pixel across that boundary had the same
class and passed both tangent-plane checks. Three of those source pixels
already had a passing peer elsewhere. For the remaining point, mixed
camera 0 projected a food sample into camera 1 at (216.4523, 249.99997).
The surface at (216, 250) had a 0.65 mm residual. This is consistent with
rounding near integer coordinates. The production visibility predicate
and tolerances are unchanged.

## Drinks and crockery

Generator 484 fits the outlet, tray and appliance body together. Gravity
tanks, paired or triple tanks, thermal urns and push-button fountains share
the same usable cup space. The worktop footprint includes the tap and
the grille. A powered unit has one inlet at its base. An unpowered vessel
has no floating socket. The names and icons above the outlets now
correspond to the beverages. The drink determines the liquid colour, with
separate fill levels for matching tanks. The appliance finish does not
determine its menu. The keys and curved badges share one mipmapped
sheet per room.

The seeded test
`spouts_fit_a_cup_on_the_grille_and_keep_a_consistent_selection` checks
384 appliances across minimum, wide, tall and sampled dimensions. It
exercised all four constructions and twelve beverage choices. It measures
the lowest faucet vertex above the grille, tray support, liquid containment,
the face of each badge and the positions of the selection keys. On this
stress set, 188 older fixtures left less than 95 mm of headroom. The
minimum now exceeds 105 mm. This is a fit test for a small cup. It does
not guarantee clearance for every travel mug.

Restaurant reset stations can hold individual side plates or open bowls
as well as stacked plates. Their supports use the actual dish profile.
`staff_edge_dishware_agrees_with_optical_depth` and
`dispenser_keys_and_spouts_agree_with_optical_depth` check the fitted
objects in rooms 487014 and 487013.

In the 256 standalone cafeterias from the sweep, rebuilding the same
dispenser objects under generators 483 and 484 gave these totals. The checks
include all faucet finishes and use the assembled meshes after routing.

| Dispenser measurement | 483 | 484 |
| --- | ---: | ---: |
| Less than 95 mm of headroom | 120 | 0 |
| Minimum headroom | 40.2 mm | 105.4 mm |
| Extends outside the assigned countertop area | 5 | 0 |
| Vertices | 717,276 | 692,132 |
| Material and semantic parts | 1,574 | 1,846 |

Adding printed labels and separate drinks costs about one extra material
part per fixture on average. The revised fixtures remove unused patches
and use fewer vertices. Neither count measures GPU time.

## Kitchen extraction

Generator 485 tries the sampled hood first. Where a supply cabinet, light
or pipe blocks it, the same appliance can use a slim rear, left or right
outlet. A narrower canopy is another option. The cooktop center, fuel-specific
clearance, product seed and finish remain fixed. The hood always spans at
least the cooking surface width. Each installation tries at most three
sizes and four outlets, using one set of obstacle bounds. No route can
pass through a reserved light or its suspension.

Across 256 kitchens with seeds 5200–5455, density 0.65 and human density
0.25, 213 of 278 cooking surfaces had a hood, up from 141. The first 20
rooms used three cameras and the rest used zero. All 141 previous hoods
retained their size, transform and product. Two object indices shifted.
The 72 additional installations used 34 standard outlets, 14 rear outlets,
10 left outlets and 14 right outlets. All revised layouts and geometries
passed validation. In kitchen 5217 a lateral outlet clears the structure.
In kitchen 5211 the light still blocks the flue and no hood is installed.

The native test `offset_flue_matches_the_installed_outlet_in_all_views`
projects the installed front face of the duct in 5217. All three views
returned hood semantics on that face. The 202, 258 and 213 interior
samples had a 99th-percentile depth residual below 0.001 mm per view.

## Compact kitchens

Generator 487 adds a final attempt to fit a cooking run near the ends of
the perimeter walls. The ordinary proposals leave at least 425 mm at the
ends of the run. A short wall return can have less space while still
providing a complete work area. If every ordinary position and width
fails, the generator tries both ends of each edge, including the wall
shared with the adjoining room. The retry uses the same three preparation
cabinet widths, subject to a 480 mm minimum. It preserves the sink, range,
worktop height, cabinet order and door swings.

The search reuses the stocked dimensions and structural obstacles. Fitted
depth includes moving cabinet fronts and is recomputed when the width
changes. Each position still has to clear walls, openings, other units,
the entrance and stair landings, with level floor support under the run.
The extra search is bounded by six positions per perimeter edge.

For both Kitchen and Kitchenette, generate seeds 0–511 and 1942 at density
0.85, human density 0.15 and zero cameras. The 1,026 layouts included 119
stepped floors. Kitchen 127 was the single failure before recovery. Its
67 cm counter, 125 cm sink unit and 68 cm range now fit beside the
entrance on the lower floor. The 27 cm platform and its steps remain.
All 1,026 layouts passed validation, along with full geometry checks for
seeds 0–11, 127 and 1942 in both layouts. The 1,025 already accepted
manifests retained their hashes after normalizing the generator version.
