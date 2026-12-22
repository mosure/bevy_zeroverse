# Furniture and botany construction qualification

Plants, chairs and tables use seeded construction programs. The object ID,
semantic class, placement reserve and furniture relationships remain the same
contracts used by capture and annotations. Construction introduces no models,
external assets, GPU initialization or per-object texture atlases.

## Realized variation

Plants include 17 growth habits, with bird-of-paradise paddle leaves, palmate
fan palms and ZZ-style paired leaflets alongside the existing trees, shrubs,
ferns, vines, palms, succulents and cacti. Crown spread, leader count, node
spacing, shoot phase, angular irregularity, leaf-tip shape, curling and lobing
vary continuously within botanical constraints. Leaf attachments follow the
emitted stem segments. Planters vary their neck, belly, rounded base, shoulder,
faceting, fluting and saucer proportions. Plant selection is constrained by the
available height and canopy width, for both floor and supported placements.

Pot radius and height/diameter are sampled separately from canopy stature:
shallow bowls, nursery pots and tall cachepots share the same growth habits.
Root-volume and canopy-clearance limits remain coupled to the plant's metric
envelope. Saucers are optional, with grounded pot bases in either case. The
actual outer rim and saucer radius constrain the reserve; vining petioles clear
the sampled pot before leaf tessellation.

Supported planting runs after furniture, wall shelves and functional equipment
exist. Desks, tables, coffee/side tables, cabinets, drawer units, bookcase tops,
wall shelves and unused kitchen-counter areas participate. The full rotated
canopy must fit the real supporting top and avoid peers, overhead cabinets,
walls, sloped ceilings and installed ceiling modules. Plants on shallow shelves
scale uniformly, retaining their growth proportions. Placement uses at most 12
proposals per plant, with per-support deterministic streams and no mesh builds
or navigation searches. Explicit empty-table policies still leave tables clear.

Canopy envelopes correlate height and width with the growth habit. Ferns,
shrubs and compact nursery plants sample broad forms; snake plants, bamboo and
canes retain upright growth. Ficus and shrubs use connected secondary branches,
rubber plants carry broad alternate leaves, and umbrella plants bear compound
leaf clusters along multiple leaders. Leaf pitch varies independently of stem
direction within the available vertical clearance. ZZ-style rachises carry
paired and terminal leaflets. Fern fronds sample age-related arching and droop;
vines can climb or cascade beyond the pot rim without crossing its walls.
Palmate leaves join their basal web, with pleated veins and separated outer tips.
Leaf cuticles retain nonmetallic PBR shading with restrained wax highlights.
The [woody foliage survey](woody_crowns.md) covers stem spacing, umbrella
leaflet intersections, silhouette coverage and construction cost.

Growth, leaf tessellation, woody crowns, vines, species-conditioned sizing and
planters live in separate `plants/` modules. Fixed-size leaf buffers avoid
temporary heap allocations for each lamina. Geometry stays in the admitted
envelope; leaves are opaque, double-sided geometry with blade-aligned UVs, not
alpha cards. Assemblies retain the plant semantic class and instance identity.

Chairs combine tension mesh, spindles, shaped shells, two/three-part upholstery
backs and horizontal slats with independently chosen seat, back and frame
substrates. Shells have continuously varied waist and crest contours, with
normal vectors transformed along with their surfaces. Separate back panels
are attached to continuous structural rails. Stools have rounded/rectangular
or elliptical seats, three/four splayed legs, pedestal bases or tubular sled
frames. Footrests connect to the actual supports. Low-back and backless stools
fit their installed pan and foot support to the working surface.
[Measured seat-to-worktop clearances](indoor_metric_scale.md#seats-and-working-surfaces)

Swivel bases sample both casters and grounded glides; conference-style bases
favor glides while task-chair bases favor casters.

The [seating construction study](seating_construction_space.md) covers the expanded
chair bases, backs, arms, upholstery, sofa supports and reserved recliner
mechanisms, with fixed-envelope shape measurements and complete-room checks.

Tables combine superellipse, capsule and rounded polygon support functions.
Polygon side count, phase, rounding and blend vary independently of top size,
thickness, edge treatment and finish. All interpolated contours remain convex;
clutter and seated-person clearance use this same contour. Ten support
constructions include hairpin frames and waisted drum pedestals. Rendering and
collision emit from one shared structural program. Mounts are fitted to the
actual top, rather than its rectangular envelope.
The [worktop edge survey](worktop_edges.md) measures how much flat surface
remains for props after cutting the rim and fitting the backing.

The diagnostic object-program API records these sampled controls. Dataset
metrics include plant crown/leaf/planter values, polygon controls, pedestal
profiles, shaped chair backs and stool bases. Sampled controls are not assumed
to be statistically independent, and dormant conditional controls must not be
multiplied together to infer dataset capacity.

Plant metrics also report support-category counts, support height, pot
height/diameter and saucer presence. The object-program API includes actual
pot radius/height alongside the sampled shape controls.

## Local verification

The ignored Rust test `plant_chair_table_population_qualification` writes its
report and CPU contact sheets to `out/furniture_diversity/`. It checks 688 object
meshes (17 plant habits and ten chair families with 16 seeds each, and four
table categories with 64 seeds each), deterministic replay, semantic classes,
metric bounds, finite normals, winding and triangle budgets. It also constructs
64 consecutive mixed-room seeds with three cameras and people, and validates
complete geometry and placement. Ordinary tests check geometric clearance,
shared seating height, tabletop convexity and actual supported placements.

Within-group shape comparisons use six 24-by-24 orthographic first-surface depth
maps. The fixed object envelope and finish seed remove scale and color as
explanations for variation. Ordered greedy coverage is recorded at explicitly
defined distances; neither mesh hashes nor this geometric descriptor estimate
SigLIP volume, photographic realism or downstream learning capacity.

Contact sheets are flat-shaded CPU geometry previews. CPU construction timings
are not rendered throughput. GPU appearance, browser runtime and concurrent
training throughput require a separate qualification window.

## Botanical appearance qualification

The following command writes a
272-object audit to `out/plant_quality/audit.json`: all 17 habits, 16 seeds each,
fixed habit dimensions and finish. The report measures actual leaf surface
area, orthographic leaf coverage in the reserved canopy rectangle, shape
coverage and diagnostic CPU build times. It does not normalize a tiny crown to
fill the frame. Leafless cactus stems and closed succulent leaves are excluded
from the lamina coverage metric. These are geometric diagnostics, not claims
about perceptual independence or photographic realism.

```sh
cargo test --lib plant_quality_receipt -- --ignored --nocapture
```

This renders six recorded geometry representatives per habit using fixed PBR
studio lighting:

```sh
cargo run --example review_objects -- \
  --audit out/plant_quality/audit.json --output out/plant_quality/final
```

RGB, normal and semantic captures
share the same views; the renderer checks finite pixels and annotation counts.
Use the same source revision to create the audit and render its gallery.

Ordinary botanical tests cover 2,176 species-conditioned floor/tabletop
envelopes, 1,020 fixed/extreme-envelope builds, attached leaf bases, pot and floor
clearance for cascading leaves, finite attributes, deterministic replay and the
20,000-triangle budget. The 64-room sweep also checks emitted plant meshes,
support containment, circulation and coverage of all 17 habits. Native captures
qualify rendered appearance; a WASM compile check does not qualify browser frame
rate or device-specific appearance.

For a bounded placement study with the default clutter mixture, run:

```sh
ZEROVERSE_PLANT_REPORT=out/plant_diversity cargo test --lib \
  default_rooms_have_elevated_plants_beyond_work_desks_with_valid_meshes -- --nocapture
```

This validates 64 consecutive Mixed rooms with density 0.65, no humans or
cameras, and audits every main-room plant mesh. It saves support frequencies,
metric pot distributions, manifest construction times, and fixed-scale CPU
geometry grids (`report.json`, `pots.png`, `plants.png`). A separate support
fixture test exercises all nine furniture categories, rotations, support contact,
deterministic replay, and blocked overhead space. Pot tests measure variation
under a fixed canopy rather than confounding shape differences with plant size.

## Upright plants and fine branches

Generator 453 changes the geometry inside existing plant reserves. Bamboo
branches grow from raised nodes on the actual tilted canes. Snake plants grow
from one to three crowns, with narrower upright shoots and older outer leaves
that spread above the pot lip. Branching ficus and shrubs vary their twig
positions and the direction of each spray. ZZ plants stagger their leaf pairs
below a distinct terminal leaf. Earlier manifests retain the previous geometry.

The plant audit exposes the sampled growth parameters. Room metrics include
snake plant crowns and blade counts, bamboo cane counts and the nominal nodes
per cane. Individual canes vary their node count with height.

Run the fixed-size comparison and the native tabletop capture separately.

```sh
cargo test --lib upright_leaf_coverage -- --nocapture
ZV_UPRIGHT=plants.png cargo test --lib tabletop_bamboo_and_swords_match -- --ignored --nocapture
```

The first check compares the top and both side projections of leaf triangles
for 32 seeds per habit at 0.56 × 1.42 × 0.56 m. Each entry is mean coverage
of the canopy reserve above the pot. Side coverage averages the two axes.

| Habit | Top 452 | Top 453 | Side 452 | Side 453 |
|---|---:|---:|---:|---:|
| Bamboo | 13.0% | 35.2% | 2.8% | 12.4% |
| Snake plant | 8.9% | 12.8% | 22.4% | 22.7% |

The second check originally used two calibrated views each of bamboo on a
conference table and a snake plant on a cabinet in Mixed seed 450130.
[Generator 564](fitted_products_and_camera_admission.md#inspection-views-at-generator-564)
uses Mixed seed 450166 with bamboo on a coffee table and a snake plant
on a cabinet. It checks RGB
finiteness, plant labels and the 95th percentile of depth error against the
closest plant surface. A separate count requires more than 50 sampled rays
per view to match a leaf within 1 mm. A stem in front of a leaf can explain
the captured depth, while a prominent pot alone cannot pass.

Across the [416 room requests](procedural_shortcut_audit.md#desk-and-table-stock-generators-451-and-452),
697 potted plants and two planting beds changed in 289 rooms. The 697 plants
used 3,859,177 triangles, down from 4,548,541. Most of the savings came from
integrating raised nodes into cane profiles and using five sides on fine leaf
stalks. Across all 33,184 main-room object assemblies, the reduction was
1.06%. These counts exclude architecture, people and neighboring rooms.

## Chair supports and floor contact

Generator 454 fits non-rolling chair bases to the seat and the floor. It
preserves the seat height, chair reserve, backrest sockets and motion joints.
Splayed legs vary their section, taper and front and rear stance. Trestles
have either a raked upright or a pair of struts. A padded seat takes the load
at its actual underside. A formed seat instead uses its fixed carrier and
crossbar locations. Swivel chairs without wheels get adjustable feet.
Casters, disc bases, existing runners, lounge chairs and stools retain their
previous construction.

Teaching rows share their support design by finish order. Tablet and
rehearsal chairs can use a bent cantilever or four tubular legs. Auditorium
standards rake between the anchor plate and the hinge, with the lower beam
attached at the corresponding position on the post. Only the auditorium
family contributes to the folding-seat count. The object audit includes
`underframe` on affected chairs. The distribution report includes support
type, glide profile and dimensions, star mount height and anchor length where
applicable.

Across the same [416 requests](procedural_shortcut_audit.md#desk-and-table-stock-generators-451-and-452),
1,545 of 3,229 main-room chairs changed in 276 rooms. The following comparison
holds each object and its placement fixed and switches the geometry version.
Material and part labels were unchanged. Glides use a shared 12-sided blank
per chair and anchor bolts use hex heads. Repeated parts share construction
work within the assembly.

| Support | Chairs | Triangles in 453 | Triangles in 454 |
|---|---:|---:|---:|
| Non-rolling star | 183 | 935,294 | 871,646 |
| Splayed legs | 311 | 1,230,672 | 1,118,224 |
| Trestle | 355 | 1,383,904 | 1,282,112 |
| Tablet arm | 444 | 943,392 | 928,080 |
| Auditorium | 240 | 472,320 | 389,760 |
| Rehearsal | 12 | 21,184 | 20,808 |
| **Affected chairs** | **1,545** | **4,986,766** | **4,610,630** |

Regenerating the rooms separately changed two lecture hall layouts beyond
the version field. In seed 450293 the new frame at chair 6 admits a tucked
pose that fails against the previous mesh. In seed 450317 the previous pose
at chair 34 intersects the new frame, so the occupant takes a working pose.
Both rooms retain their headcounts. Validate each pose with the chair
geometry of its own manifest version.

The side silhouette check holds the seat at 430 × 420 mm and fixes the leg
splay, finish and seat height. It rasterizes the lower 320 mm of each base on
a 10 mm grid. Across 64 seeds each, splayed and trestle bases both went from
one occupied-cell mask in 453 to 64 in 454. Small contour changes can count,
so this measures repeatability at one scale and angle. It cannot establish
how many different designs a viewer or model can distinguish.

Run the contact, side silhouette and calibrated native view tests with the
following commands.

```sh
cargo test --lib chairs::underframe::tests -- --nocapture
ZV_LECTURE_FRAMES=lecture.png cargo test --lib formed_and_padded_frames_in_lecture_rows -- --ignored --nocapture
ZV_TABLET_FRAMES=tablet.png cargo test --lib standard_and_tablet_frames_in_lecture_rows -- --ignored --nocapture
ZV_STAR_FRAMES=star.png cargo test --lib star_levelers_in_conference_room -- --ignored --nocapture
```

## Workstation and table supports

Generator 455 fits the hardware below the top. The top outline, thickness,
finish, placement and support plane come from the existing streams. A separate
draw for each desk sets the foot profile, telescoping sleeves, glide spacing
and panel split. Raised desks can have a rocker, paired buttons or a five-key
memory controller. The controller follows the front edge of the convex top
between the mounting rails. The object audit includes `installation`, and the
distribution report includes column depth, stage count, foot and glide
heights, and the gap on split modesty panels.

Short tables get level end cuts on raked legs, paired runners with pads on
their straight runs, or two distinct brace planes with a pivot. The
stretcher meets the leg at its actual height. Cable boxes attach directly to
the underside where the frame leaves a bay. A central pedestal, drum, or
undersized bay no longer gets a box or a disconnected crossbar. The mesh and
the seated-person and chair clearance checks consume one fitted frame
program. Earlier manifests retain the old construction.

The controlled side-view check takes one 1.36 × 0.62 m worktop, 1.02 m high.
It holds the previous desk program fixed, including the post width, setback,
foot length and frame span. Varying only the seed produced 59 different
10 mm side masks of the lower 320 mm in 64 trials, up from one. This
measures contour changes at that resolution. It does not imply 59 distinct
commercial products. A separate test probes the centres of 1,920 rubber
bearings across three top sizes and five support types. In 455 every probe
passes through the corresponding frame at the top of the rubber.

Two native software Vulkan views of Mixed 450005 check the square and oval
columns in the furnished room. At 384 × 288, 617 and 586 interior desk
samples matched semantic labels and mesh rays, including 109 and 111 depth
matches on the lower assembly. The 95th percentile absolute depth error
was below 0.001 mm in both views.

### Realized furniture

The same [416 requests](procedural_shortcut_audit.md#desk-and-table-stock-generators-451-and-452)
provided 2,130 main-room desks and tables. Hold their placements fixed for
this comparison. All 2,130 older meshes replayed with matching part keys,
triangle indices, positions, normals and UVs. The new generation changed
1,766 meshes. For triangles on the original top plane (within 0.1 mm),
positions, normals, UVs and material labels matched on all 2,130 pieces.

| Family | Objects | Triangles in 454 | Triangles in 455 |
|---|---:|---:|---:|
| Desk | 1,375 | 3,550,728 | 2,871,076 |
| Table | 290 | 600,330 | 561,494 |
| Coffee table | 304 | 656,041 | 623,577 |
| Side table | 161 | 341,055 | 324,895 |
| **Total** | **2,130** | **5,148,154** | **4,381,042** |

Among 773 manufactured workstations, the material batch count stayed at
3,258 while triangle count fell 26.3%. Of 412 rear panels, 160 were split.
The 182 raised desks included 48 rockers, 57 paired controls and 77 memory
controllers. The sample covered 23 combinations of controller, column
profile, number of stages and sleeve orientation. Column depth ranged
from 41 to 112 mm and foot height from 23 to 47 mm.

For each of 1,282 four-bearing frames, cast a vertical ray through each
rubber sole's floor-ring centre. Measure the distance from the top of the
rubber to the first non-rubber surface. In 454 the 436 runner contacts had
a median centre gap of 21.1 mm and the 384 X-frame contacts had a median
gap of 21.6 mm. The 436 panel contacts lay on the bevel or missed the panel
centreline. A missed centre does not rule out partial contact at the edge.
In 455 all 5,128 probes found the frame seated in the rubber.

The construction benchmark uses all 2,130 objects in one process. After
one warmup pair, ten pairs alternated the version order. Median process CPU
time for the set fell from 1,709 to 1,559 ms (8.8%). Each pair favored 455.
This measures CPU construction with the core at development opt-level 0,
excluding scene solving, GPU preparation, lighting and capture. The paired
runner shares one swept blank, and unrotated box clearance uses centre and
half-extents directly. Some of the reduction comes from omitting hardware
that does not fit. Neither the timing nor the triangle counts predict the
end-to-end training rate.

### Regeneration

Regenerating with the fitted clearance geometry changed object records in
87 rooms and human records in 24. In 48 of the 87, the only object changes
were chair positions (median move 24 mm). Two rooms seated or admitted more
people, with 1,113 people overall versus 1,108 previously. The 12 rigs
retained all 44 cameras. In Mixed 450173 chair 18 and its occupant moved
30 mm, and the fourth camera's target moved 13 mm with a corresponding
motion change. The remaining 43 camera records were identical.

All 416 layouts passed validation. Geometry was checked for 108 rooms,
including every changed room and every sampled camera rig. Human validation
passed with each room's native version, including 291 occupants of the
87 regenerated rooms. As a diagnostic, keeping the manifest fixed and
changing only the generator version invalidated occupant fits in four
454 rooms and seventeen 455 rooms. Keep cached occupant poses and table
geometry on the same generator version.

```sh
cargo test --lib objects::tables:: -- --nocapture
ZV_DESK=desk.png cargo test --lib raised_desks_in_open_office -- --ignored --nocapture
```

A separate population check covers all 33 profiles, seeds 0 through 15,
densities 0.35, 0.65 and 0.95 in rotation, three cameras per room and
human density 0.25. All 528 layouts passed, with complete geometry checks
on 66. The 1,129 desks occupied 964 size bins at 1 cm resolution. The most
common bin contained seven desks. The fixed-size check above isolates the
repetition in the frame that the broad size distribution obscures.

```sh
cargo test --lib accepted_regularity_audit_covers_programs_and_preserves_geometry
```
