# Architecture, window sections and trim qualification

Window sections and architectural trim are sampled in metric units and recorded
in each scene manifest. Separate random streams control wall sections, opening
returns, trim and heating fixtures. A room shares its exterior wall thickness and
skirting installation; individual openings retain their own frame and finish.

## Exterior and ceiling layout

A conventional room can have square corners, a matched pair of splays, one
splayed corner, or two splays with different depths and angles. A front recess
can shift toward either end while keeping buildable wall returns and the
executive seating clearance. Corridors, stair halls, sports halls and courtyards
use their own footprint programs.

Glazed walls can span the available elevation or group their bays between solid
end piers. Galleries and teaching rooms more often keep uninterrupted wall for
display or instruction. Cafés and showrooms more often use the full frontage.
The building sets a shared tendency. Each wall samples its arrangement and fits
the bay count and pane subdivisions to the remaining width. Locker rooms keep
their privacy sill.

Ceiling service runs can follow a side wall, cross a zone or pass through its
center. Raised fields can shift within a bay, change aspect, and have a broader
fascia along one side or two facing sides. The four returns meet edge to edge.
The resulting slabs share their elevations with the clearance and visibility
queries, including headroom over raised floors and stairs.

### Generator 407 entrance and exterior glazing

One defect affected both corridor and exterior walls. A window could extend
across the end of an interior divider, leaving the divider visible against the
middle of the glass. Each window now fits the widest contiguous bay in its
original opening. The reserved solid pier accounts for the angle and thickness
of the divider, the frame, and the projecting sill. The fitted opening drives
the wall mesh, glazing, annotations and daylight estimate. Manifests through
generator 406 retain their recorded window construction.

The room program also influences the entrance wall. Sidelights are specified
in metres from the jamb and can occur singly or in pairs. Office and reception
programs can have long glazed fronts, service rooms more often keep solid
walls, and locker rooms keep their high privacy sill. The architecture report
records the installed condition in `entry_glazing`.

For the matched comparison, seeds 0–47 were generated at density 0.65 in
Reception, OpenOffice, Conference, Kitchen, LockerRoom, Classroom, Hallway,
PublicSuite and Mixed. The independent check projects each actual divider
endpoint and its thickness onto the wall and measures any overlap with a
window opening. A separate two-camera regression at Reception seed 23 checks
the wall and the adjacent glass in lossless position, depth and semantic
images on both a corridor wall and an oblique exterior wall.
The native test `reception_junctions_render_as_solid_wall_beside_their_fitted_glazing`
also compares camera-space depth with the exported 3D positions. It accepts
`ZEROVERSE_JUNCTION_GALLERY` as an optional path for saving both RGB views.

| Matched rooms | Generator 406 | Generator 407 |
| --- | ---: | ---: |
| Corridor junctions crossed by a window | 75 / 137 | 0 / 137 |
| Exterior junctions crossed by a window | 203 / 250 | 0 / 250 |
| Rooms affected by either issue | 124 / 432 | 0 / 432 |
| Seeds with the same entrance glazing recipe across all nine profiles | 48 / 48 | 0 / 48 |

Among 48 rooms of each type, 7 reception rooms, 24 kitchens and 28 locker
rooms had solid corridor fronts. Six reception rooms and five open offices
had windows covering over 45% of that wall. Every glazed locker room kept a
high sill. Installed sidelights in the matched cohort ranged from 0.37 to
1.07 m wide, with a median of 0.61 m.

Across the matched rooms, exterior window count stayed at 2,865 and combined
rough opening area fell by 3.6%. Entrance glazing fell from 4,253 to 2,536 m²
as more rooms received solid walls or door-sized windows. These are wall
opening areas before subtracting frame and mullion area.

More solid wall also made the classroom locker fitter choose perimeter sites
almost exclusively. Larger teaching spaces now sometimes try a freestanding
row first and reserve both the door approach and the rear aisle inside the
teaching area. Across 64 classrooms at seeds 11400–11463, 45 installed banks
were wall-backed and three were freestanding. The access tests also check
walking routes to locker fronts in dedicated changing rooms.

A second cohort sampled all 33 named profiles at three furnishing densities
using seeds 64710–64721. All 182 measured junctions cleared the windows.
Across the two cohorts, 828 layouts passed the layout and functional-program
checks. Full mesh validation covered 69 rooms and 126 two-camera rigs were
admitted. The frequencies describe this sampler and these seeds.

An alternating before/after/after/before CPU benchmark generated the same 432
furnished rooms in each pass with cameras and people disabled. The pooled
time was 16.43 ms per room before and 16.36 ms after. The timer covers
CPU manifest generation.

### Generator 404 sampling check

The comparison used seeds 0–63 at density 0.65 for each of Mixed, OpenOffice,
Conference, Gallery, PublicSuite and LockerRoom. Each measurement counts the
realized features in those 384 rooms.

| Measurement | Generator 403 | Generator 404 |
| --- | ---: | ---: |
| Glazed walls with end margins differing by more than 5 cm | 0 / 1,190 | 532 / 1,186 |
| Ceiling features offset by over 2.5% in normalized zone coordinates¹ | 0 / 205 | 110 / 182 |
| Conventional footprints with a single splayed front corner | 0 / 380 | 51 / 380 |
| Front recesses displaced by over 10% of the front span | 0 / 167 | 60 / 167 |

¹ Divide the displacement on each axis by the zone span on that axis, then take
the length of the resulting 2D vector. Of the 532 asymmetric glazed walls, the
wider pier was on the left for 262 and on the right for 270.

## Construction contract

- `EnvelopeProgram.wall_thickness_m` samples 0.15–0.72 m with a log-uniform scale.
  Thickness grows outward from the usable room boundary. The shared doorway wall
  retains its existing construction. Window apertures reserve thicker corner
  caps; short edges remain solid when they cannot fit a useful opening.
- `Facade.joinery.reveal` records the wall section, lining thickness/substrate,
  finish variant and optional profiled surround. Frame setback varies within the
  wall, leaving real returns on both sides. Paint, timber, concrete, tile and
  polymer linings are geometry, with 4–14 mm thickness. Surrounds have flat,
  chamfered, stepped, round or coved sections. They remain inside the rough
  aperture and outside the clear pane rectangles.
- Window frame, sash, mullion, bead, seal and sill construction uses the recorded
  opening. Sills span the actual wall depth. Unequal panes, multiple transoms,
  different sill/header levels and independent window treatments remain active.
  `Facade::pane_rectangles()` exposes the same clear rectangles used by meshes.
- Interior swing-door partitions can have a fixed glazed transom above the door.
  The optional `Partition.door_overlight` records the frame elevations, setback,
  stock dimensions, glass gauge and divider positions. The head fits under
  the local roof, soffits and ceiling services. Single, paired and three-pane
  installations share the partition finish. Timber grain runs down the stiles and
  along the rails. The glass follows the room's
  surface/through annotation setting, while the frame and glazing seals are opaque.
- `FinishParameters.trim` controls optional base/crown height, projection,
  shoulder, tip depth, profile, substrate, finish, construction joint and corner
  clearance. Base heights span 25–420 mm and projections 6–70 mm. Sampling spans
  slim commercial strips, taller skirting and deeper plinths. Crown dimensions
  remain within the clearance reserved by tall furnishings.
- Base trim stops at apertures, projecting sills and fitted cabinetry instead of
  running through them. Corner cuts account for adjoining wall angles. Partition
  trim remains limited by its actual backing and collision reservation. Wall
  attachments use the realized trim heights.
- Optional `BaseboardHeater` objects add low convector installations: 0.55–3.20 m
  width, 0.13–0.46 m height and 75–190 mm depth. Covers have real inlet/outlet gaps,
  varied vent pitch/angle, end caps, brackets, controls and optional hydronic
  connections. Installation frequency increases smoothly with wall thickness.
  The sampler makes bounded placement attempts after furnishings and before
  humans, cameras and motion. Units use the regular solid-object clearance gates.

Absent optional wall/reveal fields retain the legacy 180 mm wall construction;
old recorded manifests do not acquire heaters. New samples have a new generator
and capture identity. Frames/trim/returns retain their window/wall semantics;
heaters export an explicit object kind, per-instance bounds and the `appliance`
semantic class. Primary-room shell bounds include the thicker wall section but
exclude exterior backdrop geometry. Glass annotation policy remains independent
of these solid opening returns.

## Reproducible checks

Focused tests exercise seeded replay and JSON round trips, finite/wound meshes,
clear pane centres, actual ray visibility through deep openings, invalid section
rejection, fitted cabinet joints, heater bounds/support/collisions and semantic
ownership. Existing architecture checks cover wall-complement area, moving
sashes, treatments, roof/floor support, coplanar surfaces and acute-corner trim.

```sh
cargo test --locked --lib architecture_population_qualification -- \
  --ignored --nocapture --test-threads=1
```

The bounded CPU study audits 64 consecutive Mixed rooms plus 13 regression seeds,
with three cameras, density 0.65 and human density 0.25. It validates layout and
complete architecture, furnishing and human meshes. A 1,024-seed parameter study
records wall/reveal, skirting/crown and interior glazing dimensions. Artifacts are
written to `out/architecture_diversity/report.json` and `parameters.json`.
Per-room timings separate manifest generation and architecture mesh construction;
they exclude material baking, rendering and readback.

The standard metrics exports include exterior wall thickness, return depth,
lining material/thickness, surround profile/dimensions, skirting/crown profiles,
heights/projections and opening subdivisions. The object metrics include heater
counts, dimensions, placement and construction parameters.

For controlled PBR geometry cutaways using the actual builders/materials:

```sh
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json LP_NUM_THREADS=2 \
  cargo run --example review_window_sections
```

This writes three images and their exact fixture parameters to
`out/window_trim/renders`. These fixtures isolate thin/medium/deep window sections,
skirting and convectors; they are not a random-room distribution or a physical
light-transport benchmark. Software Vulkan checks do not qualify hardware CUDA
throughput, browser GPU performance or photographic realism.

## Local qualification results

The 1,024 parameter draws span all five surround/trim profiles and all five
lining substrates. Percentiles use sorted empirical samples without extrapolation.
The return-depth row uses an 80 mm reference frame, isolating the wall/setback
sampler from frame-depth variation.

| Parameter | 5th percentile | Median | 95th percentile |
|---|---:|---:|---:|
| Exterior wall thickness | 163 mm | 325 mm | 652 mm |
| Room-side frame return | 26 mm | 109 mm | 374 mm |
| Base trim height | 29 mm | 99 mm | 370 mm |
| Base trim projection | 7 mm | 21 mm | 62 mm |

All 64 consecutive rooms and all 13 regression seeds pass layout and complete
mesh validation. The consecutive population includes 29 heating units across 15
rooms. Heaters remain optional, with accepted placements subject to available
solid wall/floor space. The separate 128-room placement test checks support,
collision rejection and semantic ownership.

In this two-worker CPU screen, architecture mesh construction has a 12.17 ms
median and 21.96 ms 95th percentile. Manifest generation, including three-camera
placement, has a 40.06 ms median and 189.78 ms 95th percentile. These are current
local component timings, not an end-to-end render benchmark or a measured
hardware throughput improvement.
