# Reproducible indoor datasets

[Capture](#capturing-a-room) · [Furnishings](#furnishing-a-room) ·
[Prefetch](#worker-scheduling-and-prefetch) · [Scene metrics](#reading-the-scene-metrics) ·
[Resume](#resuming-a-dataset) · [People](#people-and-motion) ·
[Live RGB](#live-rgb-textures-in-a-bevy-app) · [Python](#python-capture-and-storage) ·
[Lighting](#exposure-and-spotlight-shadows) · [Checks](#qualification)

## Capturing a room

Multi-view reconstruction uses four cameras and the default
[shared-surface camera policy](multiview_cameras.md), equivalent to
`--indoor-camera '{"baseline":0.5}'`. This requests at least 0.27 m pair
separation, 1.21–5.175 m reference distance and approximately 28.7% estimated
bidirectional overlap; accepted spacing depends on room geometry and visibility.
The CLI defaults to one worker, 16 rooms per chunk, one timestep, static people
and 256 GI rays/probe. These are practical starting points, not a trained optimum.
Use `--indoor-camera '{"multiview":null}'` for independent views.

[Indoor O-voxel export](ovoxel_indoor.md) captures primary-room surface geometry
and semantics for single-timestep datasets with human motion disabled.

The supported native generator is `zeroverse_gen`. Indoor captures default to
lossless float32 sRGB color tensors, with lossless geometric and semantic labels.
Legacy scene modes retain their JPEG default. An example bounded dataset is:

```sh
cargo run -p bevy_zeroverse_burn --bin zeroverse_gen -- \
  --scene-type procedural-indoor --output out/office_dataset \
  --samples 100 --workers 1 --chunk-size 16 --seed 777 \
  --indoor-layout mixed --indoor-density 0.65 --indoor-human-density 0.25 \
  --indoor-quality auto --indoor-gi-rays 256 \
  --width 640 --height 480 --cameras 4 \
  --playback-steps 1 --rotation-augmentation \
  --render-modes color depth normal semantic position \
  --color-codec raw --compression zstd --ov-mode disabled --no-ui
```

Each process owns one Bevy engine. `--workers` controls separate processes by
default. `--per-process=false --workers=1` runs one engine directly. Concurrent
capture threads sharing one engine are rejected for indoor generation because
they cannot preserve index ordering. The seed for global sample index `i` is
`base_seed.wrapping_add(i)`, independent of process count or chunk size.

## Furnishing a room

### Power and workstations

Wall outlets, desktop power strips and floor service boxes share the room’s socket
convention. A portable strip fits one or two rows of polarized, round-well or three-pin
inserts to its chassis. The openings and their backings are part of the mesh,
so RGB, depth and normals resolve the same recesses. A mains lead seats at the
contact face and reserves clearance for its plug body. The cable records the
destination object ID and zero-based `cable_target_socket`. Dedicated USB
and data ports omit the index. Archives predating socket selection use the
original first port. Metrics include insert material, width, socket count,
round-well depth and the socket indices used by cables. A floor box exposes
one or two sockets under a hinged hatch when in use. Unused boxes close flush
when the surrounding wiring permits. The distribution export records housing,
hatch dimensions and closure state for every fitted box, with lid angle and
socket pattern recorded for open boxes.

Wall switches use one to three modules per plate. Plates in a room often share
a finish and control family. The object audit's `switch_bank.modules` records
each paddle or lever angle, rotary setting, slider position or button latch.
These settings describe the visible hardware. Room metrics include
`switch_actuator`, `switch_paddle_deg`, and `switch_recess_depth_m`.

Laptops fit one to six sockets into the available chassis thickness and edge
length. USB-C, USB-A, HDMI and audio sockets have distinct apertures and
recessed interiors. The first entry in the laptop object audit's `io.ports`
is the charging and display-dock receptacle. Its `center_m` is in laptop
coordinates, and either side can carry it. Power and display leads use this
same anchor. Room metrics include `laptop_charge_side` and
`laptop_fitted_socket_count`. Older archived laptops retain their original
port markings and cable endpoints on replay.

The laptop object audit's `lid_face` gives the active screen dimensions, side
and top bezel widths, lower chin height and screen recess in metres. Lids use
bonded glass, a molded bezel, or a surround that shares the case finish.
A fitted webcam can have a compact aperture,
a wider optical window, or an open or closed privacy shutter. Some lids omit
the camera. These parts move with the screen and share its laptop annotation.
Room metrics include `laptop_bezel_construction` and `laptop_camera_window`.
`laptop_bezel_m` records the nominal design width. The fitted widths and
heights are reported by `laptop_side_bezel_m`, `laptop_top_bezel_m` and
`laptop_chin_m`.

Laptop deck speakers can flank the keyboard or occupy a long or offset recess
behind it. Compact decks reserve space for the hinge and keys. Each visible
insert has a chamfer and an opaque perforated or woven face with filtered color,
normal and roughness maps. The object audit's `speaker_bank` locates each
opening in metres from the center of the base in X and Z. Room metrics report
`laptop_grille_layout` for every laptop and the installed opening dimensions
and recess depths in metres.

Workstation mice include scroll wheels, finger-operated trackballs and side-mounted thumb balls.
An asymmetric grip follows the neighboring keyboard's operating side when available.
Object metrics report the control family, grip, control diameter, exposed fraction and trackball finish.
All parts share the mouse semantic label and object bounding box.

### Foliage and planting

Potted succulents can form a single off-centre rosette or a parent and a smaller
offset in a wide planter. The pot opening bounds both roots, and its rim height
sets the clearance for the lowest fleshy leaves. The plant object audit records
leaf count, spiral direction, profile, thickness and cup. Tapered stems retain
continuous bark texture coordinates through bends. Split-leaf plants grow young,
intact blades alongside mature leaves with asymmetric edge clefts and enclosed
openings. RGB, shadows and geometric annotations use the same perforated mesh.
The object audit records realized counts in `split_leaf_habit`. Room metrics
report blades, intact blades, clefts and openings per split-leaf plant.

Pinnate palms carry arching fronds on one to three canes with raised leaf scars.
Ferns spread from low crowns with broader, asymmetric leaflets. Frond age
affects reach, leaflet count and pigmentation. Dataset metrics record crown
and frond counts, leading crown height above soil as a fraction of living
height, and the offset between leaflet ranks in units of one leaflet pitch.
The object audit exposes these controls in `pinnate_habit`.

Fan palms grow along a spiral. Lower, older fronds spread on longer petioles
and their tips bend under gravity. Younger fronds emerge higher with a steeper
pitch and a narrower fan. Some crowns have a flush of paler new leaves.
Each leaf has a continuous pleated base, with unequal fingers that split at
different distances and shorten toward the margins. Chinese fan palms provide
a reference for the radiating segments and drooping tips. [Botanical description](https://www.mnhn.fr/en/chinese-fan-palm)

The `fan_palm_crown` object audit reports the frond count, pitch endpoints, and
mature fan span and finger-count parameters. Manifests through generator 442
replay the original fan geometry. From generator 447, each finger narrows
from the two edges of its notch to a common tip. Its width limits the height
of the central fold so even a narrow, drooping finger keeps its faces oriented.
Manifests from 443 through 446 retain their recorded tip shape.

From generator 507, nursery plants vary vein spacing and mottling from
blade to blade. Each blade samples a seeded region of its shared leaf map.
The centre vein stays on the midrib, including on folded palms and arching
ferns. Split leaves keep their existing age-dependent vein layout.

From generator 503, tropical crowns fit each curved blade to the free space
above the rim. A leaf that would exceed the reserved height or radius shrinks
as a whole around its stalk. A narrow pot can support an upright, full-length
leaf, while a broad planter can hold low, spreading growth. Split-leaf plants
keep their sampled holes and clefts. Fan palms may have a shorter offshoot
with a separate root. The frond count in `fan_palm_crown` includes both crowns.

Birds of paradise grow alternating ranks of paddles from one or two shoots.
Some new leaves are still folded. Older leaves may have a narrow tear in one
edge. The object audit records the shoot allocation, pitch, blade proportions
and weathering in `paddle_fan`. These shapes use solid stalks and curved leaf
meshes for rendering, shadows and annotations. Planter dimensions, soil and
placement draws are unchanged.

Planters sample loam, perlite mix, bark chips, expanded clay or mineral gravel.
The opening and the sampled grain size determine how many coarse pieces appear
above the fine bed. Each plant keeps a single semantic label. The object audit
records the mix, nominal coarse diameter in metres, realized grain count and the
fraction of the usable opening covered by the grains’ bounding ellipses in
`potting_medium`. The room distribution includes `plant_potting_medium` and
`plant_coarse_grains` for the plants in the room manifest. Exterior pergola
planters use the same materials. Trees planted directly in the ground generate
only their foliage and stems. Archived manifests predating generator 222 replay
their original soil geometry.

### Wall details and fittings

Wall pictures and exhibition-panel artworks share a physical mount. Front
images use the full normalized image domain. Framed prints may have a cut mat,
and floated canvases sit above a recessed channel. For wall pictures, the dataset
metrics record moulding shape and relief, mat thickness and bevel, float depth,
and whether the canvas edges carry the image.

Generator 498 also fits [murals, living walls, textiles and smaller works](interior_art.md)
to the space available. The dataset distinguishes furniture, perimeter and
partition mounts. A painted wall stays a wall in depth and semantics.

In generator 499, hallways, elevator landings and public suites reserve
3.10 m of clear height when sampling roof slopes and soffits. A service
run fits below the lowest roof corner above it. The four sides of a
recessed ceiling share the same underside height. The meshes, frame
supports and camera clearance queries use this same ceiling profile.

Ceiling pendants hang from a flex, a downrod, or three suspension wires.
Their open bulb, recessed lens, or opal bowl supplies the emitting area for
both the visible material and the lighting model. The metrics export records
the installed optic, suspension, emitting area, canopy diameter and drop.
Diffuser dimensions contribute to the distributions only for fixtures with a physical diffuser.
Static reflection probes resolve the exposed bulb or lens, including occlusion by its shade.

### Kitchens and serving stations

Kitchen extraction hoods fit their flues to the ceiling above each cooktop.
The canopy carries folded grease baffles or a perimeter intake panel and a
separate rail of puck or linear work lights. The metrics export records fitted
cassette counts, canopy and exposed flue heights, and the baffle pitch or
perimeter gap in metres.
The hood lights share a switch and dimmer. A powered rail casts one shadowed beam
onto its own cooktop. Pucks and strips appear individually in reflections. Capture
metrics include rail flux in lumens, color temperature, tint, dimmer and emitting area.
Wall art, noticeboards and screens leave the backsplash above the burners clear.

Cafeteria return stations carry molded serving trays or deep bus tubs. On shelves,
trays can nest in stacks with their feet on the floor of the tray below. In slide
racks, paired metal guides support each item's rim and constrain its yaw.
The capture metrics report bay and level counts, occupied fraction, item count,
ware dimensions and stock. The rack has the `tray_return` semantic label and
its removable contents have the `dishware` label.

For individually placed bowls, the metrics export records height divided by
the built major-axis width, outline exponent, foot height, lip radius and
whether the interior has a contrasting glaze. Flat-bottomed bowls contribute
zero foot height. The vessel and its serving have separate `dishware` and
`food` labels.

### Shared tables and seating

From generator 505, personal belongings at shared work tables tend to sit
within arm's reach of a chair. Proposals follow the usable edge of the
actual tabletop, including rounded and angled ends. People may still
leave a book or drink in the middle. Chairs guide dressing before the
room samples its occupants, so belongings can outnumber the people
present. Workshop supplies depend on the activity at the table. Shared
printers can still stand on a desk, a sideboard or a dedicated stand.
On desks and tables, extension strips favour installed equipment and
leave clearance around open drinks.

A conference room with a change of level can fit a small table on the
floor beside the steps or beyond the landing. The table and its chairs
stay at the same elevation and leave the stair approach free. Narrow
rooms can seat a pair across from one another or around a corner. A
clear centre can still take a full-size table.

From generator 511, some vases on shared tables, desks and storage surfaces
hold cut flowers or foliage. Vase variants 0–2 are empty. Variants 3–6 hold
daisies, tulips, eucalyptus and dried grasses respectively. The manifest
dimensions include the whole arrangement. The cuttings share the vase's
instance, semantic label and motion. The content survey records
`vase_contents` and the actual vessel height in `vase_body_height_m`.
Side tables with still-life subjects and exhibition plinths keep the
original open vessel.

From generator 516, exercise mats can have plain surfaces, printed alignment
marks, bands or curves. A class can share a design and still include personal
mats. The ink uses the grip texture of the underlying foam or cork. Its
triangles replace part of the top face and keep the same depth, instance and
`floormat` label. The object audit describes the motif and ink under `print`,
which is null for a plain mat.

From generator 510, a narrow public space can use a slightly smaller
furniture setback to leave room for a teaching row, exercise mat, service
counter, appliance bank or lift. Circulation and access checks use the same clearances.
Classrooms account for a full-width rear passage before planning each row.
Shallow rows can use chairs with writing tablets. In a tight yoga studio,
mats can take precedence over a storage rack. Exterior recesses can be
shallower where a workplace passage crosses the return. Courtyards add
the pole and canopy to the clearance check as soon as a table receives
a parasol. This keeps later planting and lighting clear of the cloth.

From generator 499, dining tables can be bare, set for a meal or used for
work. Each dining area shares a service level, with different numbers of
places set at each table. The table clutter controls still apply. Meal settings
leave space near the centre and follow the seats along the edge. When a room
is partly occupied, diners are more likely to sit in front of food. This
preference only exchanges candidate seats within the same dining area.
The `dining_serving` metric includes cut sandwiches, flatbreads and bagels.
These need enough space on the flat part of a plate, inside the rim. Sliced
citrus and grapes both count as `fruit`. Cutlery placed with soup uses a
spoon from the table's sampled stock.
When dishes leave little room for two hands, a diner can rest one arm on
a free part of the table, over a thigh or by the armrest. The other hand
can still gesture. Existing palm contacts and laptop tasks take precedence.

From generator 509, the horizontal slats of a chair follow one curved
back profile. Taper and waist run along the whole chair. Individual
boards retain separate rounded ends, grain and rear attachments.

From generator 508, seated workers and meeting participants can also
lower a free hand independently after chair placement. Workers favour
reaching for a clear part of the work surface. Listeners can settle over
a knee or an armrest, while speakers tend to keep a hand free to gesture.
The solver keeps planted hands in place. If the sleeve, hand or fingers
would be obstructed, the original gesture remains available.
For readers with armrests and a book at their seat, a bent elbow can
clear the outside of the armrest while the hand turns in over the lap.
At an oblique edge, a blocked elbow can lead a reach over the top once
the other arm is settled. On linked waiting seats each forearm still
has to clear the dividers and leave the through aisle open.

### Teaching boards and overhead fixtures

Freestanding teaching boards have one leaf, a fixed bank, or one or two hinged
wings. Writing can span adjacent leaves or use a separate layout on each.
Reverse faces can be writable or finished in wood, metal or plastic. Markers
and erasers rest on a level ledge and use the `stationery` semantic class.
Metrics record the installed arrangement, leaf widths, writable face count,
reverse finishes, and signed wing angles in degrees. A straight hinge
contributes zero degrees. Tool counts include empty ledges. Stand runners can
bear directly on the floor or on four rubber pads. Pad height is measured on
stands with fitted pads.

Linear ceiling lights can share a product across a room or vary between its zones.
Exposed strips and wing reflectors fit one to four tubes to the available width.
Wraparound fixtures have one continuous opal lens. The visible mesh and reflection
probes use the same emitting faces. In the metrics export,
`linear_luminaire_construction` counts installed fixtures by type.
Strip width and illuminated length are measured in metres. Pitch is recorded
only for fixtures with multiple strips.

From generator 538, the sharpest reflections on glass and polished finishes
use a small filter across cube faces. A single bright sample of a narrow
emitter can otherwise appear as a square on clear glass. The filter
compresses isolated highlights and leaves broad, evenly bright sources
intact. Diffuse lighting and the rougher reflection levels still integrate
the original radiance. The native and browser paths share the same filter.
Static probes still approximate the view from their installed positions.

Ceiling fans sample paddle, carved, swept and commercial multi-blade rotors.
Blades on one hub share a balanced cross-section and pitch. Wood blades have
separate grain cuts along their span. Two fans can share a stocked model while
retaining independent rotor phases and motion. Their downrods fit the available
headroom and their mounting pads meet the finished ceiling. The exported fan
metrics include blade family, count, chord ratios, pitch, sweep and camber.

### Work surfaces and desk accessories

From generator 517, a desk outside an office can use the same keyboard
and mouse fit as an office station. Each set refers to its main display.
Paired screens share a set. Some desks provide only a dock, and a laptop
can supply its own controls. When the stand leaves little depth, the
generator tries a compact keyboard near the user. The original tabletop
and clearance checks still apply with loose belongings switched off.
When a display has an assigned chair, tall accessories leave a working
area between them. This also applies to a fan after it turns toward the
chair and to a plant's full canopy. A planted hand reserves extra room
on its thumb side so that nearby hardware can still fit on the other side.
For a knee below the desk, the generator checks the diagonal gap to the
equipment above it. This keeps the clothing and seat movement allowance
without rejecting a person just because the padded corners overlap.

#### Worktop finishes

Laminate, ceramic and cast-mineral desks and tables share the room's PBR stock.
Each top takes a seeded cut in metres. Tables from the same order can share a
finish and cutting direction without repeating the same fleck or vein at the
centre. At a joint the material can continue across leaves or use a separate
cut. Exposed slab and formed foil carry the face pattern over the bevel.
Bonded and wood edges have their own strip, and laminate has a separate backing.
The table audit exposes `sheet_cut`. The metrics export records edge treatment,
cut origin in metres and heading in degrees. Manifest replay uses the archived
generator version to select the sheet mapping.

Desk cups use the same writing-tool geometry as loose tabletop pencils and pens.
A held tool rests on the inner floor and leans on the lip. The cup and its contents
share the holder's `stationery` label and object ID. The metrics export records
requested and fitted counts, inclination in degrees, mechanism and cup wall
thickness in metres. `held_writing_upper_end` distinguishes pencil points,
ballpoints, marker caps, erasers, push buttons and plain barrel ends. Loose tools
also record whether a barrel face or the barrel and pocket clip support them on
the worktop.

### How people fit the room

A camera observes the fitted people. Changing the camera count does
not give an actor a new conversation partner, an easier seat or a
different path. Regenerate RGB and pose labels from the same generator
version whenever a fitted pose changes.

#### Seating, gestures and sightlines

**Knees and planted feet.** A seated person's shin length limits how
high the knee can rise when the foot stays planted. The knee can pass
under the table if it clears the actual underside. The solver still
reserves room for clothing, braces, legs and other furniture. Near full
extension it falls back to the full swept volume (generator 535).

**Hands on a desk or lap.** A hand can rest along or across a thigh.
The fit leaves room for the sleeve as the palm settles. When the chair
pad blocks an outward turn, the elbow can come forward slightly. A hand
planted on the desk keeps its contact (539).

**Free arms.** A reader who cannot reach the desktop or lap can let a
hand fall outside the armrest (541), drape a forearm over its front
corner (544) or rest almost level above the cushion (545). Shorter
reaches can follow the side of the pad without lifting the elbow
excessively (547). Shoulder height, arm lengths, the dressed thigh and
the pad limit the possible angles. The generator tests these alternatives
after the ordinary reaches fail, with a separate random stream for each
arm. The assigned seat, other hand's contact and reading target stay fixed.

**Reaching and turning.** A sleeve can pull on a shirt without moving
its entire back as far as the elbow. To distinguish real collisions from
overlapping bounding boxes, the fit checks groups of dressed triangles
and their skin weights through the clip (540). A low hand moving in
from the side also has to clear the trousers. A shorter stroke or a
smaller gesture can fit when a full reach would clip the body (544).

**Looking past a neighbor.** A seated person checks the line of sight to
a page or partner against each intervening person's oriented bounds. This
leaves the empty corners free when the row turns. For a face, the check
includes the space between both eyes (542).

#### Waiting, reading and conversation

From generator 550, a visitor without a desk task may rest a raised
arm on a chair pad or a thigh, or let it hang beside the seat. People
waiting alone are more likely to settle both hands. A nearby person
in front or to one side makes a conversational gesture more likely.
The choice uses the seating arrangement and each person’s facing
direction, independently of the camera rig. The fit allows for fingers
beyond the knee and sleeve thickness at the elbow. When a seated
gesture turns the hand, its fitted finger pads can lift off the lap.
A wrist-only gesture keeps the elbow planted.

From generator 551, a standing reader away from a work surface can
turn to look at a picture, display or board. Both eyes must have a clear
view of the chosen point, and the turned pose must fit where the
person is standing. When no target fits, the visitor can relax their
hands. In a tight space they can keep their original arm positions
without staring at an object that isn’t there.

From generator 553, a standing speaker in the main room checks for
someone within sight after people have turned towards one another.
A listener can be seated, looking away, or off to the side. When a
person has no one nearby to address, they can look at an exhibit or
lower their hands. In a tight spot the speaker can turn in place or
bring both hands forward. All alternatives must clear the fitted room
and its reserved paths. If none fits, the original pose stays.

#### Walking and turning

From generator 549, a person in mid-stride can turn to follow an open
passage after the room is furnished. The fit checks the space ahead,
the next footfall and clearance for the arms. In tight spaces a shorter
stride or a pause can fit. The still pose can lift a trailing heel while
keeping the forefoot down.

For fast walking, a sharp corner costs time even if it covers little
distance. A person can start earlier or finish later by using idle time at
the two ends of the take. The floor path, interior pauses and capture
duration stay fixed. The stored route includes these timing and heading
changes. Foot placement uses the fitted leg lengths and shoe widths,
leaves a step for bringing the feet together at a stop, and curves the
swing around the planted foot. The same motion plays at any sampling
rate, including seeks between the pose keys.

#### Stationary bikes

Riders lean according to the distance and height of the grips relative
to the saddle and their body size (generator 546). From 548, the bars
curve into two rubber grips. The stem height varies independently of
the saddle setting. Each hand turns around its grip with the thumb on
the rider's side. Narrower grips leave room for the elbows to swing out.

If a wrist bends sharply, the rider tries sitting up a little. Both
hands must still reach their grips and the larger bend must decrease.
This extra fit happens before animation starts. Knee bend follows the
hip-to-ankle line and toe angle throughout the stroke. Saddle, pedal
and hand contacts use the same equipment dimensions as the visible
geometry. A rider who cannot complete a full turn can rock the pedals
through a shorter arc or stay at rest.

### Speakers and building services

Wall loudspeakers can sit flush or tilt down on a pivoting bracket. Speakers on
furniture rest on their cabinets. Exposed drivers, woven acoustic cloth and
perforated steel all share the `speaker` label and the cabinet's instance ID.
The grilles use filtered color, roughness and surface relief over an opaque
backing. Metrics export `speaker_mount`, `speaker_face` and
`speaker_downward_pitch_deg`.

Exposed ducts carry directional, opposed-blade or crossed-return registers.
Outlets on a duct share blade stock and finish. Their dimensions and positions
fit the space between hangers. Metal louvers, the flange and the recessed
backing all use the `ceiling` label. The metrics export records register pattern,
finish, installed face dimensions in metres and station along the duct.

Sprinkler heads on one exposed pipe run share a frame finish, bulb tint and
slotted deflector. Branches can follow one side, alternate sides or change
sides in pairs. Every part carries the `ceiling` label. The
`ceiling_sprinkler_*` metrics count layouts and finishes per run, signed
lateral offsets per head, and spacing in metres between consecutive heads.

Ceiling detectors mount on a continuous ceiling or tile face. A shallow sleeve seats the housing
on pitched plaster. Paired devices can share a manufactured model and are spaced according to the room area.
Optical housings have open radial inlets backed by a recessed chamber. Heat
probes have an open guard, and status lenses have their own material. All
parts retain the `fire_detector` class and instance ID. Metrics include the
face design, inlet count, angular opening fraction, diameter and chamber setback.

### Drinks and table settings

Mugs can sit directly on a table or off-centre in a dished saucer. From
generator 500, a narrow space favors a bare mug. The saucer shares the
reserved footprint with a shorter cup. The rim, body and handle fit together
before the layout places people or samples cameras. The cup foot rests on
the saucer well, and liquid follows the inside of the cup, including faceted
rims. Takeaway cup sleeves use smooth, fluted or embossed paper stock,
with optional roaster ink, shaped cut edges and a glued lap. The artwork wraps
once around the stock. Unsleeved cups and fitted lids with open sip ports also occur. These parts share the cup's `drink_container` label
and instance ID. Metrics record saucer support height and offset, lid rise and
port offset, sleeve press, cut and overlap width, and the beverage and fill
fraction for cups that contain a drink. Bottle fill statistics use the visible
liquid level in nonempty transparent bottles. Can construction records the
opening and printed or bare wall of the generated can.

Beverage cans have scored lids or physical pour openings with an attached folded
panel. The oval score follows the available lid diameter and leaves room for
the rivet and seam. An open can shows its interior floor or a liquid surface below the rim.

From generator 502, clear, aqua and amber bottles share the same glass and
water finishes as drinking glasses. A filled bottle has a shallow meniscus.
Its edge meets the dry and submerged walls at the sampled fill height. Reusable
bottles can have exposed steel, paint, two-tone gradients or bands of brushed
steel. The knurled grip surrounds a smooth spout or push button on sport and
button caps. Product labels wrap once around
the container and share the container’s semantic class and instance ID. Metrics
include `can_score_area_mm2`, `can_panel_fold_deg` for open cans, `can_visible_fill_fraction` when
drink is present, `bottle_body_finish` and `bottle_cap_flutes` for bottles, and
`bottle_visible_fill_height_m` for filled transparent bottles.

From generator 506, reusable bottles can have straight or tapered sides,
a gradual flare, a stepped base for a cup holder, a gently barrelled
body or a waisted grip.
The die has its own seed stream. A different colour or closure can occur on
any of these bodies. Opaque labels on clear bottles are visible from both
sides, including through the shoulder above the liquid. Through-glass
annotations still see the label when the transparent wall is omitted.

From generator 520, glassware stands on a narrow bearing ring. The
recess underneath varies by manufacturing lot. Clear bottles also have
a rounded heel outside the bore. Glass colour and absorption vary across
rooms within the flint, aqua and amber finishes. The optical thickness
approximates the path through the curved sides. Surface depth and
through-glass labels still come from the actual meshes.

In generator 502, dressed tables, napkins and towels have metric weave
repeats with warp and weft relief. A venue may use a second dye lot with
the same weave and swapped ground and accent colours. Each loose towel
has its own cut of the roll, including the hems and returns. A dressed
table contributes `Fabric` to `table_top_surface` with `table_linen_weave`,
`table_linen_dye` and `table_linen_max_drop_m`. Its `table_top_thickness_m`
measures the rigid core under the cloth. Older manifests retain their
original cloth materials.

Table settings, cupboards, basins and drying racks share the same plate
geometry. Plates have a recessed underside, a foot ring, a rolled rim and
round, oval or softly squared outlines. A stack can be centred or slightly
staggered. Each foot rests in the well below it. Dataset metrics for loose
and served plates include stack pitch, lateral offset, outline, foot dimensions
and contrasting ceramic rim finishes.

## Worker scheduling and prefetch

Sequential CLI generation enables `--indoor-prefetch=true` and
`--indoor-prefetch-depth=3`: up to three future rooms are constructed on the CPU
while the GPU captures the current room. Depth accepts 1–4; lower values reduce
CPU asset residency. Geometry,
material maps and camera planning use the same seeded functions as serial
generation. The future room is installed only after its seed and every
construction input match the next request. GPU uploads, lighting readiness,
motion inference and annotation capture keep their existing barriers. There is
no lookahead after a worker's final sample. Set `--indoor-prefetch=false` to
disable this additional CPU asset residency on memory-constrained machines.
This setting can change on resume because it does not change the dataset.

Direct `LiveDataset::get`, Python indexed capture and the interactive viewer do
not speculate about the next request. Rust callers driving the headless channel
can set `AppFrameRequest::prefetch_indoor` to the number of future consecutive
rooms needed (0 disables; values are capped at 4). Requests must reduce this
count near the end of a finite run. CPU file encoding remains bounded and overlaps rendering.
The [three-view 512×512 throughput report](generation_throughput.md) includes
capture and complete-export timings, process-count comparisons and pixel checks.

### Worker supervision

Finite indoor jobs using `--per-process=true` replace each child after at most
256 captured scenes by default. Set `--max-scenes-per-process 16` for a shorter
lifetime, or `--max-scenes-per-process 0` to disable replacement; the alias
`--scenes-per-child` is also accepted. At most `--workers` children are alive at
once. The default does not affect other scene types or direct
`--per-process=false` generation. An explicitly positive limit with direct mode
is rejected. Python's persistent in-process engine is not restarted by this CLI
option.

Child replacement limits process lifetime; it does not establish that the engine's
unbounded live heap reaches a plateau. Peak memory still depends on scene and image
sizes, chunk size, and concurrent workers, and every replacement pays engine/GPU
startup costs. Final distribution metrics currently retain numeric samples for
quantiles, so that parent-side phase grows with dataset size; use
`--indoor-metrics=false` for large jobs when those post-generation statistics are
unnecessary. Short child jobs can produce partial chunks even before the final
job. Chunk indices reserve each job's complete span, and global sample indices and
seeds remain unchanged. The limit and worker count are scheduling choices and may
change on a compatible resume. `worker_lifecycle.jsonl` records each parent run,
child PID, reused worker slot, job ID, assigned sample/chunk spans, and terminal
status without retaining an ever-growing in-memory job list.

For an unattended job, `--worker-stall-secs 300` gives each child five minutes
to capture a sample, finish a chunk or exit. Set the limit above the slowest
expected cold start, sample, write and shutdown. It defaults to zero (disabled).
The parent checks each worker independently, including with `--no-ui`. It
counts advances in the loopback progress reports on its own monotonic clock.
Duplicate reports and reports from a previous job in the same slot do not
extend the deadline. A report delivery failure can also trigger the limit.

The separate `--timeout-secs` governs individual samples inside the renderer.
If the renderer itself stops responding, the parent can still cancel and reap
the workers. It exits with an error identifying the stalled PID and sample
range and records `"reason":"worker_stalled"` on that child's cancellation.

On Linux with glibc and x86-64, spawned indoor workers default to streaming
memory copies for larger GPU uploads. The child receives
`GLIBC_TUNABLES=glibc.cpu.x86_non_temporal_threshold=32768:glibc.cpu.x86_rep_movsb_threshold=1073741824`
only when that environment variable is absent. Any user-supplied value is
preserved; `GLIBC_TUNABLES= zeroverse_gen ...` selects the system defaults.
This is a measured optimization on the qualified NVIDIA/Vulkan workstation,
not a portable speedup guarantee. It does not change tensor values, the capture
contract, the parent process, direct generation, or Python's in-process engine.
Those direct paths can opt in by setting the variable before process startup.

A failed child or process-launch error stops new launches and kills/reaps remaining
children. Completed files remain on disk. If parallel work leaves a gap after a
failure, resume refuses the incomplete index sequence; it does not silently skip
failed scenes or overwrite surviving outputs.

### Time and capture identity

`--playback-step` is **normalized trajectory progress**, not seconds. Three
steps with increment `0.5` capture the start, midpoint, and endpoint. Each sample
contains `[time, camera, height, width, channels]`; the Rust in-memory view list
is time-major. Exported `time` records trajectory progress. Optical flow and
motion-vector capture export numeric forward correspondence to the next captured
timestep, including animated meshes, with separate validity and visibility masks.
The final timestep has zero vectors and masks. See the [temporal annotation
contract](optical_flow.md). [Co-visibility](co_visibility.md) instead measures
shared surface visibility across cameras at the same timestep.

`generation_config.json` records the base seed, generator version, capture-engine
identity, image size,
grammar, density, quality, augmentation, modalities, trajectory schedule,
storage encoding, and geometric conventions. Each sample carries its full
scene manifest, camera calibration, and per-sample `indoor_render_metadata`
with effective lighting/GI settings, transport backend/statistics, annotation
policy, and capture transport. GI settings and the renderer/dependency protocol identity are part of the resume contract.
Native capture uses CPU light clustering for reproducible accumulation; each
sample records the actual `light_clustering` policy. Native capture compiles
pipelines synchronously on the render thread to finish compiler tasks before
worker shutdown. GPU submissions/readback and the CPU writer remain asynchronous;
`pipeline_compilation` records this distinction.
A dataset made by an older capture engine remains readable, but appending with an
incompatible engine requires a new output directory. `--indoor-gi-rays` selects
64–16384 rays per probe: 256 is the efficient default; 1024 reduces measured
probe integration noise at higher GPU cost. Portable mode omits GI.

## Reading the scene metrics

Successful finite generation also
writes `metrics/metrics.json`, scene/object/camera CSVs, `windows.csv`, and SVG distributions
and heatmaps for the **complete exported seed population**. Disable these
post-generation statistics with `--indoor-metrics=false` when unnecessary.
Planned object counts are distinct from projected visible counts. Heatmaps
use unaugmented room coordinates, with neighbor-room instances counted
separately; see the policies embedded in the metrics JSON. Exterior metrics count
primary-room facade walls/openings separately from the internal glass partition.
`windows.csv` records wall-local rough openings, mullion columns, frame/inset
dimensions, shade coverage and near-full-height classification. Architecture
metrics and `architecture.jsonl` record polygon outlines, roof slopes, floor
patches, pillars, arches and mezzanines; see the [architectural evaluation](architecture_v22.md).

### Doorways and wall finishes

From generator 496, a solid partition beside a doorway uses continuous plaster
from floor to ceiling. A sill and its rails interrupt this surface only where
the wall has glazing. Regenerate RGB and geometric annotations together when
upgrading. Older manifests retain the original split at the nominal sill.

Single and paired swing doors record their installation in `program.swing_hanging`.
The leaf closes against stops inside the frame. The stationary hinge pin and the
moving leaf share the rotation axis used for motion, navigation and schematics.
The metrics export records face setback, stop projection, hinge length and hinges
per leaf. Older door records with this field absent replay their original geometry.

For doors with vision panels, `door_vision_shape` counts the openings in individual
leaves. Width, height, center height, corner radius and cutout area describe the
installed opening before the bead and gasket are fitted. The optional
`program.vision_light` records shaped glazing stock. An absent field on a vision
panel gives the original square-cornered opening.

#### Entrance fittings and leaf hardware

From generator 521, the entrance sign and manual alarm station have separate
seeded draws. Larger floors, wider entrances and shared routes raise the odds.
The mount still has to fit. The `entrance_fittings` metric counts the installed
combination (`Both`, `SignOnly`, `PullOnly` or `Neither`) per room with an entry.
These statistics describe scene appearance only and do not certify code compliance.

From generator 556, the entrance can carry these fittings in sports halls and
courtyards too. A doorway on a sheltered gallery is more likely to be marked
than one on an open terrace. Suspended signs need a roof above their full
footprint. Pull stations need shelter, a solid backing and space to reach
them. Sports halls can also carry wall alarms and elevated speakers above
the playing area. These installations use the same seeded wall order and
mounting checks as other rooms.

From generator 522, `program.sliding_grip_clearance_m` measures the gap from
the jamb to the near edge of the recessed pull when closed. The leading leaf
carries the pull on a telescoping door. The pocket and the surrounding solid
stile move together. The corresponding metric is `door_sliding_grip_clearance_m`.

From generator 523, `program.panel_stock` describes the relief, rail widths
and field layout of a recessed door. Narrow leaves can drop the vertical
divider. `door_panel_profile` counts doorways and `door_fields_per_leaf` counts
the panels actually built on each leaf. Missing grip and panel specifications
preserve the original geometry when replaying older manifests.

Generator 524 samples interior doors from streams keyed by the room seed and
partition index. A suite can share trim, leaf finishes, handle styles or panel
patterns. Mounting height, size, veneer cuts and opening angle still belong to
each door. The resulting choices are stored in the partition's existing door
record. A regenerated room may have different sightlines and camera poses.
Keep the manifest, RGB and geometric annotations from the same generation.

#### Glazing, arches and camera clearance

From generator 525, seals close the narrow joints beside interior door frames.
Glazed partitions use separate panes between fitted posts and rails. Equal,
alternating and graduated pane widths can occur within the same building.
Wall signs use the installed pane edges to check their backing. The metrics
`partition_pane_width_m` and `partition_pane_height_m` measure clear glass
on either side of the doorway, excluding overlights and the frame itself.

From generator 526, a glazed divider can have a privacy band, a fade, etched
lines or a pair of narrow stripes. The optional
`program.finishes.interior_glazing.divider_film` record stores the pattern and
its heights above the floor. Both faces and all panes sample one vertical
strip, including across a horizontal rail. Full quality varies transmission
roughness. Portable uses the same coverage in its blended glass. The panes
keep their physical surfaces and window labels under either finish.
`partition_glass_finish` counts each glazed installation once. The lower and
upper edges are recorded in `partition_film_lower_m` and `partition_film_upper_m`.
A fade continues below its lower edge at full strength.

From generator 528, the camera sampler uses the fitted divider panes, posts,
rails and seals for its first-surface estimates. Rectangular doorways have
separate header and casing bounds. Walking and camera clearance still use
the padded obstacle volumes. Generators 528 and 529 approximate curved
arches with narrow steps and omit small bevels in the optical model.

From generator 529, window rails meet the stiles at square ends. The rounded
profile runs along the stock. Moving sashes retain their perimeter clearance
and seals. The entry wall can carry its fixed glazing nearer either face.
`shared_glazing_setback_m` measures the distance from the main room’s wall
face to the frame centre, once per glazed installation.

From generator 530, an interior arch has a continuous soffit and jambs.
The opening can have a plain plaster return or a projecting timber, metal
or polymer lining. The room shares a trim specification. The texture cut
varies along a run of openings. Horizontal and vertical pieces of window
and door stock also use individual metric texture coordinates tied to each
piece, including moving sashes. The metrics `partition_arch_clear_span_m`
and `partition_arch_clear_rise_m` describe the finished opening.
`partition_arch_lining` counts unlined and trimmed openings separately.
`partition_arch_trim_projection_m` applies only where trim is present.

Camera sightlines use the fitted arch profile, door stops and rounded
sections of the doorway frame. The straight and curved parts meet at the
same elevation in both the render and the optical test. Travel clearance
still reserves space around the entire opening.

#### Corridor signs and partition joints

From generator 532, a corridor shares one type treatment on its suite signs.
Plain numbers, a border, an edge stripe, a vertical spine, a header or a
caption can appear on either light or dark stock. The lettering can use
rounded tabular digits or angular proportional figures. It scales to the
fitted plaque. The finish seed controls the style independently of the room
number and activity. The signs share one opaque, mipmapped 256 × 256 print
sheet. A sign keeps the same dimensions, location and semantic label when
the print changes.

From generator 533, a divider that ends against a glazed wall sits on a
full-depth post. Opposing dividers can share one post. Glass and cross rails
stop on either side, and nearby mullions give way to the post to avoid narrow
slivers. The fitted panes also determine where signs can attach and which
surfaces a camera can see. Skirting turns the corner at each return. Painted
partitions may have taped seams or visible joints between modular panels.

From generator 534, raised beads and glazing bars share a single profile
with sloping shoulders on both faces. The optical index uses those same
shoulders. Panes seated in opaque joinery keep their two optical surfaces
and omit the concealed glass edge strips.

From generator 537, raised trim on an opening frame is part of the post
or rail. The grain runs continuously over the rounded shoulders. The
`face_bead_fraction` gives its width at half height, relative to the frame
width. `face_bead_depth_m` gives its maximum projection into the room.

#### Masonry courses and bonds

Exposed masonry replaces the room-side wall face up to its finish line. Fired
brick and concrete block have metric course pitches, recessed mortar, and
separate mineral finishes. `wall_lining_stock` and `wall_lining_arrangement`
count installed walls. In addition to stacked, alternating and third-lap
courses, modular fired brick can show short faces (headers). English bond
alternates rows of short and long faces. Flemish bond alternates them within
each row and centers headers above the long faces below. The pattern continues
across openings and around adjoining lined walls. Within modular fired-brick
installations the sampler chooses English bond 25% of the time and Flemish
bond 29% of the time. Long-format brick and concrete block use single-width
courses. The optional manifest field
`courses.header_bond` selects the pattern. When absent, `bond_offset` describes
the original single-width courses. `wall_lining_header_face_width_m` measures
the flat header face between its beveled edges. Lining dimensions, joint widths
and joint depths are in metres. Both masonry and mortar carry the wall semantic.
[Brick Industry Association, *Bonds and Patterns in Brickwork*](https://www.gobrick.com/media/file/30-bonds-and-patterns-in-brickwork.pdf)

### Rugs and floor coverings

The `rug_cut` and `rug_binding` distributions describe installed products.
`rug_binding_width_m` measures the physical edge band. For sink mats,
`sink_mat_toe_gap_m` measures the distance from the nearest rotated corner
to the cabinet front. Lateral offsets and yaw are relative to the sink.
Whole-rug dye layouts range from open fields to single or repeated medallions.
Rows can run in either direction on nearly square cuts. On runners at least
twice as long as they are wide, the row follows the length. Its scale and offset fit inside the
sampled border and its zero, one or two framing stripes. High/low pile rugs
carry the motif into the normal and roughness maps. The installed-rug
histograms `rug_medallion_count`, `rug_guard_stripes` and `rug_pattern_pile`
count features present in the installed material. Medallion diameters are
fractions of the rug UV chart along and across the row.

### Seating and personal items

Chair seat construction distinguishes crowned upholstery (0), upholstered waterfall
edges (1), separate front bolsters (2), pressed plywood (3), carved timber (4)
and moulded polymer (5). Formed seats report centre thickness, lateral and rear
rise, front drop and signed width taper. A positive taper narrows the rear.
Seats from the same table order can share a shell design, with individual
grain cuts and occasional replacement chairs. The centre of a formed seat is
0.47 m above the floor. For stools, `stool_seat_height_m` is the installed seat's
centre height, and `stool_seat_to_rail_drop_m` measures the drop to the top of
its footrest. Low tables, dining tables and counter-height worktops can have
different stool heights. Cafés and cafeterias can mix high tables with stools
and ordinary dining sets in one room. A seated person's pose records the stool
support in local metres, including whether the front footrest is curved.

From generator 499, `bag_initial_placement` distinguishes bags resting
`on_chair` from those on the floor `beside_seat`. The `bag_placement_source`
metric separates `seat_belonging` items fitted after attendance settles
from the original `furnishing` stream. Both can put bags beside a seat.
Standing and reach space at wall controls stays clear. A bag on a vacant chair
references it through `support`, reports `seat` as its `support_plane`
and keeps its own object ID. When a chair rolls or swivels, its
`carried_object_ids` include the bag. The motion
planner checks clearance for both objects together. A bag beside a chair
stays independent. It affects camera clearance and visibility, while the
chair represents that location when sampling furniture to frame.

From generator 501, a stowed bag reports `in_locker` as its placement and
`locker_shelf` as its source. Closed fitted bags can have plain, pleated,
gusseted, elasticated or reinforced ends. The seams and folds share the
body mesh and its existing binding material. `bag_end` counts both ends
per closed bag and `bag_reinforced_base` records its base treatment once.

For sled and cantilever chairs, `chair_runner_section` distinguishes tubular
metal from laminated bent plywood. Width, thickness and nominal bend radius
are in metres. Tight frames limit the bend at the seat to keep both bearings
supported. A positive `chair_runner_front_rake_depth_fraction` means the
front upright leans toward the rear as it rises to the seat. Floor glides
fit the straight portion of each runner. These parts share the chair instance
and semantic label in every view.

On rolling office and conference chairs, `chair_caster_construction` counts
one installed set per chair. An open twin wheel carries its axle on a central
yoke. A hooded pair has a moulded guard with side skirts. A single broad roller
runs in a fork around a recessed hub. Chairs at one table can share wheel stock,
with individual replacements. Each caster retains its own swivel heading.
The wheel diameter spans 48–72 mm across the three designs.

For upholstered seats, `chair_back_mount` counts one backrest mounting assembly
per chair. `chair_back_mount_stock_width_m`, `chair_back_mount_section_depth_m`
and `chair_back_mount_nominal_bend_radius_m` describe the stock before fitting
the bend to the cushion clearance. For paired round tubes, width is the diameter
of one tube. For a forked spine, width is the central carrier width.

For upright chairs with arms, `chair_arm_pad_stock` counts one pair per chair.
Soft-touch and upholstered pads have a moulded underside. Rigid polymer and
timber rests have thinner edges. Pairs can share tooling across a table order,
while the fore-aft adjustment varies by chair. `chair_arm_pad_gauge_m` measures
the centre thickness in metres. Positive taper narrows an end, while negative
taper widens it into a paddle. Positive lateral sweep moves each nose away from the seat.

### Displays and electronics

Desktop monitors and wall televisions sample flush, recessed and slightly raised glass.
Their front frame, optical face and rear electronics enclosure share edges across the
entire panel curvature. Each installed unit contributes one sample of its fitted aspect,
bezel width and panel thickness. `display_glass_fit` counts installations by fit.
`display_glass_offset_m` measures the signed distance forward
from the bezel. `display_case_edge_bevel_m` measures the outer edge bevel, and
`display_rear_shoulder_fraction` records how much of the ledge slopes toward the rear mount.
Desktop stands connect through an underside socket or a rear standoff. Rear uprights
fit between the tilted case and the back of the reserved desktop footprint.
Shallow desktop reservations limit screen curvature before fitting the tilt. If a fitted
monitor is resized into a shorter space, its adjustable stand lowers enough to keep
the tilted glass inside the reserved height.

`display_case_finish_process` and `display_case_tone` count each installed display housing
once, including timber cases. Polymer cases carry a fine molded grain. Metal cases can
expose brushed or bead-blasted aluminium, or carry a dielectric powder coat.
`display_case_nominal_roughness` reports the central perceptual roughness of these
manufactured finishes. The same finishes are available on laptop, keyboard, mouse,
tower, printer and thermostat housings. Material seed and detail control their relief.

Laptop and freestanding keyboard audits report `keycap_profile`. Laptops use
shallow keys. Freestanding boards can also use uniform or sculpted keysets with
a lower home row and different face angles toward the number and modifier rows.
Typing keys have finger troughs. Spacebars, including the two halves of split
keyboards, have flat tops or lengthwise thumb crests. The legends stay on the
same key atlas for all profiles. Generator 444 introduces this geometry. The row
shapes follow published keyset profiles. [Signature Plastics family specifications](https://spkeyboards.com/blogs/product-guides/keycap-family-specs)

Face-up phones report their camera mount (bezel, display punch or sensor pill),
its horizontal position and width. Face-down phones report the optical cluster
and flash location. The six rear layouts are a corner plate, horizontal bar,
round or oval surround, vertical pill, individual rings, and a diagonal pair.
`phone_rear_optics_x_fraction` and `phone_rear_optics_z_fraction` locate the
mean of the visible optical centers in handset widths and lengths from the
center of the back. Negative X is left and negative Z is toward the top in a
portrait rear view. A horizontal bar can span the phone while its lenses sit
near one end. `phone_folded_telephoto_window` records a rectangular aperture.
`phone_individual_lens_radius_m` reports the outer collar radius per lens
(the bounding radius for a rectangular window). `phone_display_state` counts
visible sleeping, clock-only and active displays. `screen_luminance` records zero for a sleeping phone.
Sleeping and clock-only phones are excluded from handset application-layout counts.

Wall clocks share a seeded local time consistent with the room's sampled daytime
or evening lighting. Individual quartz movements can drift up to eight seconds.
The distribution report records `clock_time_seconds`, `clock_dial_style`, and the applicable
`clock_minute_rail` or `clock_24_hour` setting. These are snapshot times. Analog
hands and bezels contribute real depth. Printed indices, reflective LCD digits,
and lit LED segments share the dial surface and its clock semantic label.

Projection screens record their stock format, mounting mechanism and deployment.
Image width and height measure exposed cloth. Both are zero when the screen is
stowed. Full image height and stock format describe the fully deployed image.
Placement checks sightlines from the primary viewing area independently of the
capture cameras. Large teaching and conference rooms can have paired screens
on a shared mounting line. Standby tabletop projectors require a fully exposed
screen and a clear optical path to its center. From generator 442, the
distribution report distinguishes the projector's outer barrel radius from
`projector_clear_lens_radius_m`. The latter measures the exposed glass.
`projector_vent_side` and `projector_key_layout` count installed products.
`projector_slot_orientation` and `projector_vent_depth_m` describe each bank
of cooling slots, including both banks on a two-sided case.

### Everyday objects and built-in furniture

Open notebooks report their fitted cover width and depth in metres, the fraction
of pages on the left, and the ruling shared by the two facing leaves. Both
leaves use the `paper` semantic class. Writing is part of the paper color map
and follows the same curved surface used for depth and normals.

Tabletop tissue dispensers report their casing, draw state and mouth dimensions
in metres. Folding cartons also report the installed print. Open dispensers
report the remaining pack height as a fraction of the casing and the exposed
draw height in metres. The case and cut edge use the box semantic label. The
refill and protruding sheet use the paper label and share the dispenser instance.

Banquette backrests report their installed construction. Sewn backs also report
foam thickness, tuck depth and channel or diamond repeat in metres. Their fabric
chart follows the padded surface across the seams. Seats, backs and brackets
share the bench semantic class and the furnishing instance.

Benches in courtyards, sports halls and circulation spaces can have a solid
panel, a raised rail, horizontal slats, a continuous upholstered back or
separate back pads. Slats mount to the two rear uprights. A transverse rail
behind the divided pads supports every section. Individual molded seat cushions
each receive one pad on a divided back. A continuous seat can carry two to four.
Seat height, backless models and fitted garden dining sets keep their existing
sampling. From generator
448 the object audit exposes the fitted `backrest`, with its rake, width,
thickness and openings in the local bench frame. `bench_backrest` counts the
installed designs, including backless benches. `bench_backrest_gap_m` measures
only openings between separate pieces. The slatted and upholstered families
draw on examples from [Landscape Forms](https://www.landscapeforms.com/products/rest-bench)
and [Arper](https://www.arper.com/us_EN/60210-20zinta-20composition-20-233.html).

Perimeter heaters report their installed construction in `heater_construction`.
Rooms can have a coordinated heating series or independently sourced units.
Pressed panels record channel pitch, relief and spacing between paired banks.
Tubular radiators record pitch and clear space between tubes. These distances
are in metres. Casings, floor supports and supply/return fittings belong to
the same appliance instance.

Rolling carts and mobile drawer pedestals report their fitted wheel diameter,
tread width and swivel trail in metres. The wheel and fixed-caster histograms
count matched sets per furnishing. Solid hubs, pierced spoke wheels and twin
casters use the same physical surfaces for RGB, depth and semantics.
The fitted equipment and room use influence a cart's lower-shelf inventory.
`cart_shelf_use` counts utility, beverage and table-service carts. `cart_shelf_stock`
counts placed groups and `cart_lower_bay_items` includes empty shelves. A stack
of plates counts as one placement. Cargo carries its own semantic surface and
moves with the cart instance.

Coffee and side tables with a lower shelf record its installed construction in
`table_support`. The height, length and width of the deck are in metres.
Slatted decks also report the board count and clear gap. The lower deck, end
rails, legs and tray edges share the table instance and participate in clearance checks.
Lower shelves can hold individually annotated books, paper pads and storage boxes.
The room's loose-clutter distribution controls their use. `table_lower_shelf_items`
counts contents per fitted shelf, including empty shelves. `table_lower_shelf_item`
counts placed instances by kind. In `objects.csv`, `support` identifies the parent
and `support_plane` identifies the contact level (`top` or `lower_shelf`).
The manifest exposes the same level through `IndoorManifest::support_plane`.
Floor objects and routed cables have an empty contact-level field.

### Storage and access

From generator 501, open cubbies and lockers with ajar, glazed or vented
doors can hold bags, small storage boxes and water bottles. Ordinary lockers
also accept closed notebooks. Changing lockers can hold folded or rolled
towels, including on the shorter shelf above a hanging rail.
The room's clutter settings control personal belongings. Each item has
its own instance and a `lower_shelf` contact with its locker. It stays on
the shelf as the door moves. A bank can mix personal items and books,
with existing book sets keeping their compartments. Upright and stacked
books draw distinct cover designs within each compartment, up to the
eight designs available in a room. Stacks on shelves and in lockers
usually show the front cover on top. A pile can also face down or mix
orientations. Closed opaque doors
at the start of a clip have no new belongings behind them.

`locker_shelf_item` counts loose items by kind. `locker_shelf_items`
counts them per primary bank, including banks with none. The count excludes
books built into the locker assembly. The room samples a limit of up to
20 loose locker items from its clutter amount. It shuffles shelf order
before placement so the first bank has no privileged position.

Bookcase metrics count clear compartments per bay (`bookshelf_levels`) and
installed bays (`bookshelf_columns`). `bookshelf_fill` is the sampled stocking
parameter. `bookshelf_usable_depth_m` measures the deck between its front and
rear edges. Rear bracing, post width and deck bearing are recorded for open
racks equipped with those members.

From generator 500, bookcases, cabinets, drawer units and wall shelves can
carry freestanding runs of books or files. Each loaded holder is one
`Books` instance with a `support` link to the furniture. Its frame and
contents stay together during playback. `shelf_stock` distinguishes books
from files and `shelf_frame` records the construction. `shelf_copies` counts
volumes per holder. `shelf_copy_height_m` and `shelf_copy_lean_rad` describe
individual volumes. A matching set can have different titles, ordered spine
marks or a few repeated copies.

On a two-sided library stack, each aisle draws face-out covers from
the eight existing book prints without replacement. A long display can
reuse the catalogue after showing every title. In the object audit,
`featured_jacket_slots` follows `featured_books` in order. Upright books
on stacks and return carts can have matching trim with different jackets.
Short groups of the same title remain possible. Cover choices use their
own random stream and leave packing, inclination and deck positions intact.

The height above the adjacent floor influences how a ledge is used. A low
ledge can hold personal items. A high ledge favors display and storage.
Nearby equipment in the same zone can influence one of the selected items.
For example, a shelf near a coffee maker can carry a stack of spare plates.
A tray for documents needs a deep enough shelf within reach of a desk user.
Adding more desks at the same distance leaves those odds unchanged.
The generator fits this stock to the deck edges and projecting window
sills before adding people. Occupants and cable routes must clear these
objects, so a change in attendance leaves the display in place. Wall art,
boards and screens also check for nearby furniture that would hide much
of the face. This check is independent of the sampled cameras and permits
partial occlusion. When a group of pictures needs a clearer stretch of
wall, the group keeps its spacing, frames and print identities.

Some sideboards keep space clear for setting things down. The same
occupancy draw governs loose items and shelf stock on their tops.
Appliances and their fittings can still use them. On carts and sideboards,
fixed projectors reserve space for power early. Otherwise the installed
appliances and accessories influence the chance of a power strip.
A serving cart with only dishes rarely needs one. The layout keeps
open cups apart from the strip in either order of placement.
Coffee makers, grinders, food warmers and electric drink dispensers can
also connect to available sockets when a clear route exists. The cable
starts at the appliance's inlet. Gravity-fed dispensers have no inlet.
The recorded endpoints let replay check the same connections.

Before dressing the furniture, the layout checks the working side of loose
bookcases, cabinets and drawer units. If the front is blocked and the other
side has room, the unit can turn in place. A drawer unit between two desks
can also face the end of the aisle if its rotated base fits. Drawers use
the same full travel distance here and during motion planning. This
preference leaves fitted units and furniture with attachments in place.
People and cameras can still use the open floor in front.

### Teaching spaces and partitions

From generator 504, each side of a classroom can hold several activity
islands across its width as well as along its length. A blocked island leaves
its own area available for a smaller group or for conventional desks. Row
spacing follows the sizes of the chairs and writing surfaces. The layout
can mix individual places, two students at one continuous worktop, and
chairs with an integral tablet. A classroom can have matching timber,
upholstered, moulded or armless frames, sometimes mixed with spares
from a second set. Larger classrooms can reserve storage and locker
access first. A desk and its chairs fit together, with
each chair linked to the actual desk through `interaction_target`. Their
notebooks and laptops use the student's side of the desk. Power strips
fit around that equipment. The teaching area and circulation aisle stay
clear of the student seating. `requested_capacity` includes planned vacancies.
`accepted_capacity` counts the installed seats, independent of attendance.

Classroom tablet chairs report the writing surface's side, outline, yaw in degrees,
face and edge materials. `teaching_back_carry_opening` counts solid and pierced
backs among these chairs. Grip width and height in metres describe the clear
opening on the front skin. The RGB and geometry annotations use the same mesh
for the shell, its opening and the handed writing surface.

Sofas and upholstered armchairs report their installed frame type, stock,
number of discrete floor glides, and frame section widths and depths in metres.
A chaise depth change starts a separate frame. Cushion seams on a straight run
can share one frame. Plinths and pedestal discs bear directly on the floor and
contribute zero discrete glides. Recliner frames fit the stationary seat below the articulated back and footrest.

From generator 414, straight sofas and loveseats can have backs fitted to the
individual seat widths, evenly divided panels, or panels that taper in width
across the run. Loose throws bear on those same fitted surfaces. Sectional
returns may finish open, with a short or full arm, or with a padded back facing
across the return. Recliners have a seat cushion depth of 0.44–0.56 m, a waterfall,
lumbar-split or headrest back, and one or two linked footrest pads. The sampled
recline is a static pose. The finish seed coordinates the seat and case stock.
Each pad takes a separate metric cut from the bolt or hide. Population reports
record the cover pair, back layout, sectional end and recliner construction.

Freestanding room dividers report the installed arrangement, bay count and insert
thickness. `divider_hinge_turn_deg` records one signed turn per interior hinge,
including zero for a straight joint. A single-bay screen contributes no hinge samples.

#### The space beyond the entrance

`architecture.jsonl` also records the adjoining room's footprint and
`adjoining_elevation`. Its optional `windows.edge` indexes that footprint,
with aperture coordinates measured in metres from the edge midpoint along
the wall and up from the floor. The distribution report includes adjoining
exterior window count, rough opening area and sill height. Through-glass
annotations can see scenery beyond both the interior partition and these windows.

From generator 543, the adjoining space can also have a run of veneer,
fabric or ceramic panels, sometimes continuing around a corner. Longer
walls have more chances to receive a finish if enough area remains
around the windows. Runs use up to 36 modules before cuts. The report
records the starting edge, optional return edge and stock under
`adjoining_panels`. Edge zero is reserved for the shared doorway.
The module phase advances around the corner in metres. A new finish can
match the main room or have its own joint spacing and height.

From generator 552, a pair of lights in the adjoining space usually
spans its longer dimension. The fixtures vary in spacing and offset.
Some rooms keep an asymmetric arrangement. The brightness gradient
uses that space’s actual depth. A switched-off adjoining circuit can
come on when daylight falls short at a desk, table or seating area.
The choice depends on furnishings and estimated daylight. It does
not depend on whether someone happened to sit there. The main
circuit keeps its original switch settings.

The two spaces share a limit of one wall mural. A free plate can be used
on open plaster beyond the entrance when the main room has no mural.
The print replaces the inside finish above any panels. It retains the
wall label and depth. `adjoining_mural` gives the chosen edge, plate and
print limits. Both finishes are derived from the room manifest and are
independent of camera selection. The distribution report includes
`adjoining_panel_walls`, `adjoining_panel_pitch_m`,
`adjoining_panel_stock` and `adjoining_mural_count`.

On the entry wall, clear glass, full frost, privacy bands, gradients, etched
stripes and ceramic markings share a finish across installed bays. End bays
can be cut to fit the jamb or corner. `shared_glazing_treatment` counts one
installation or solid wall per room. `shared_glazing_bay_width_m` measures each
rough opening and `shared_glazing_thickness_m` measures the installed glass
once per wall. Frost changes RGB scattering. Opaque ceramic markings also
appear in through-glass geometry annotations. A material-seed override
resamples the glass optics and frost strength with the installed layout,
pane thickness and marking positions held fixed.

## Resuming a dataset

To append another 100 samples, repeat the capture settings with `--resume
--samples 100`. The seed can be omitted on resume: the saved base seed is
restored. The sample count means additional samples, not a target total.
Resume verifies the capture contract, counts actual records in every chunk
(including partial chunks), and rejects missing chunk/sample indices or
incomplete records. The parent checks the entire range against the resolved
capture settings and any request list before dispatch. For a new indoor job
it publishes the seed contract atomically and refuses existing indexed output.
Use a single parent per output directory during resume. Writes
publish completed chunks or sample folders atomically. Failed or missing
modalities, non-finite buffers, unexpected seed/index ordering, and geometric
alignment failures stop generation; they do not silently skip scene seeds.

### Image planes and coordinates

`--output-mode fs` produces one sample folder with `meta.safetensors`, the
manifest/color metadata, float32 NPZ image planes, and previews. Under the
default indoor `--color-codec raw`, color NPZ is authoritative and JPEG is only
a preview. `--color-codec jpeg` explicitly selects lossy JPEG quality 75 for
RGB storage. Semantic labels are always lossless float32 planes; palette PNGs
are previews. Existing legacy JPEG semantic files remain readable but their
lossy colors must not be treated as exact labels.

The renderer applies its tone map before capture. Both raw and JPEG exports
apply the sRGB transfer exactly once, without per-image contrast fitting.
Depth is linear camera-space Z in metres, normal is view-space `(n + 1) / 2`,
position is world position affine-normalized by the exported AABB, and semantic is
the linear RGB class palette. For indoor scenes, `aabb` encloses the primary room
and its structural shell and equals the default `ovoxel_aabb`, excluding exterior
context. Positions are not clamped: context outside the reconstruction box may
produce values outside `[0, 1]`. Decode with `min + position * (max - min)`.
Matrices are column-major `world_from_view`,
right-handed with camera forward `-Z`; vertical FOV is in radians. Annotation
precision is explicitly recorded per sample: `annotation_precision=1`
(`float32_geometry`) selects the native indoor MRT geometry pass, while `0`
(`float16_hdr`) identifies the legacy/fallback HDR intermediate. This field
records the render path, independently of float32 storage.

In the Auto indoor quality setting, rough architectural glass filters the opaque
HDR background before tone mapping. Each camera builds its own view of that
background. Near objects and window frames use the depth prepass where
available. Clear glass retains its sharp refraction. The surface/through glass
annotation policy still determines which physical intersection supplies depth,
normals, semantics and co-visibility.

### People and motion

Procedural people use an independent seeded stream. `--indoor-human-density`
defaults to `0.25`; zero disables people without changing room furnishings.
The manifest records pose, chair support, stature/build, clothing, skin/hair
palettes, and local joints. `human_instance_ids` align the human axis with
manifest IDs; `human_count` excludes padded rows in a chunk. Pose positions
are world coordinates. A static person's joints stay fixed as the camera
moves. For a moving person, the joints follow the sampled motion timestep.
The 21-joint bone names and parent indices are exported with poses.

See the [human appearance and motion checks](human_quality.md#portraits-and-clothing-in-generator-497)
for the fitted face, hair, clothing and speech controls behind those poses.

`object_obb_instance_ids` associate furniture and person oriented boxes with
manifest IDs; `-1` indicates padding or an unlabelled legacy instance.
People use the bundled AnnyBody reference. Static poses sample forearm and shin
length relative to total reach. The same segment lengths constrain supported
hands. Clothing fits the shaped torso, with a curved span between chest supports,
projected button bands, and separate dye and grain for trousers and inner shirts.
Pigmentation, lip sheen and brow shape vary independently of outfit. Shoes use
mirrored lasts with toe rise, an instep and laced or slip-on uppers. The manifest
records the appearance programs and the metrics export includes segment lengths,
skin undertone, lip moisture and shoe shape. Each fitted haircut samples temple
recession, peak and nape height. Combed cuts can expose a curved part in the
actual scalp geometry. Clipper length and fibre density determine the visible
scalp fraction of a buzz cut. Loose cuts vary how much of each ear they cover.
Their locks and underlayers follow the circumference of the actor's head.
The metrics export includes the applied part
width in rest metres and coverage for clipped hair. Spectacles fit to both
eye centres, the nasal bridge and the ears. Full rims, upper rims and
drill-mounted lenses vary in silhouette, wrap, tilt and finish. The manifest
stores the sampled eyewear program. Distribution metrics count spectacles worn
by people in the room and report their frame dimensions, roughness and lens
opacity. The frame and lens follow the head during playback. Garments follow
the rig during playback without cloth simulation.

From generator 514, a student can bring a loose pen, reference book
or pencil case independently of an open notebook. The table clutter
sampler still controls whether the surface is in use. The extras use
the actual desk outline and leave the first choice of space to the
neighbouring screens, paper and drinks. A kit can also replace a pen
cup on a shared table or a regular workstation when space allows.
`PenHolder` variants 0–2 are upright desk cups. Variants 3–5 are a
zipped pouch, a closed box and
an open tin. Its contents share the case's instance, motion and
`stationery` label. The content survey reports `pen_case_style`,
`pen_case_finish` and `pen_case_visible_tools`.

From generator 515, people stretching on mats may wear grip socks.
A room-level preference and individual choices vary the mix of trainers
and knit pairs, including the cuff height, toe and heel patches and trim.
The thin sole rests on the mat while the cuff shares the position and
skin weights of the ankle. Riders and treadmill users retain their laced
trainers.

From generator 519, the two hands of a worker or listener too far from a
desk can settle separately over the lap, arm pads or worktop. A free hand
can reach toward the near keys or mouse for that chair's monitor. This is
a reach in progress. No finger or key is constrained to make contact.

From generator 518, loose chairs in adjoining bays can move toward the
desk when there is space. Some stay pulled out. The chair can also slide
back under the sitter when a backrest would catch clothing or long hair.
The fit preserves the bay's passage and the chair's clearance from other
fittings. The feet keep their world-space targets as the chair slides back.

From generator 513, stools with a back carry it around the rear rim.
Camera coverage uses the same panel width, rake and thickness. Tall
stools have a wider ring or a forward rail. The pose uses that rail's
shape and height to place both feet clear of the frame. Shorter people can
rest their feet on the rail while taller people can reach the floor. Seat
fitting accounts for the front of a deep lounge cushion and the full
width of its padded arms. An upholstered desk chair uses a shorter pan
and a slimmer back while leaving the same space along the aisle. The
person can shift forward to clear the cushion, or the planner can try
pulling the seat away from the desk. Compact break-room bays use side
chairs where a lounge frame would leave too little space between the arms.

From generator 512, long sections worn in front of the shoulders follow
the fitted chest and collar. The stored hair program records
`collar_drape` for these cuts. Replaying a manifest without this field
keeps the previous front guides. The rear lengths and the fringe retain
their own support, so wearing a lock over one shoulder leaves the other
side independent.

### Writer memory

The native CLI uses a rendezvous CPU writer: one batch may be encoding while
the next is captured. There is no waiting batch queue. Maximum batch residency
is therefore two uncompressed batches, plus encoder workspace and GPU/render
assets. Choose `--chunk-size` accordingly: five RGBA32 capture planes at
640×480 with four cameras and three steps require about 281 MiB per scene
before compression (and before metadata). A chunk size of 16 can therefore
consume several GiB per batch; smaller chunks reduce peak memory. The bounded CLI
writer/RSS check is reproducible with `scripts/qualify_indoor_writer.py`.

### Live RGB textures in a Bevy app

Add the optical readiness plugin to a native or WebGPU Zeroverse app when another
system consumes live RGB textures. By default it waits for every logical room
camera. A consumer can select a subset before the first update.

```rust
use bevy_zeroverse::scene::capture_ready::{SceneCaptureReadyPlugin, SceneCaptureViews};

app.add_plugins(SceneCaptureReadyPlugin);
app.insert_resource(SceneCaptureViews::only([0, 2])?);
```

A `MessageReader<SceneReadyForCapture>` receives the room root, seed, local
generation ticket and ordered camera image handles after the GPU completes the
first qualified draw. Late subscribers can call `SceneCaptureState::ready()`.
Consumers reading in `PostUpdate` should run after `SceneCaptureReadyUpdate`.
`SceneCaptureState::stage()` describes pending preparation, invalid selections,
and waits for RGB rendering. On `Preparing(CaptureBlocker::Failed)`, the
`CaptureFailure` resource carries the diagnostic. Regeneration invalidates the
receipt even when the seed repeats. Replacing the requested view set or its
output textures re-arms it.

The barrier checks room lighting, material baking and render-asset residency.
It observes the actual Core3d outputs, all required fisheye faces and the final
RGB resolve. A queue completion callback signals when the selected textures
are usable on the same device. Hidden editor cameras wake for the initial draw
and then follow the normal viewport settings. Later frames can overwrite these
images. Use the regular dataset sampler for a frozen timestep or archive. The
texture API also works with image copiers disabled and the sampler absent.

## Python capture and storage

`BevyZeroverseDataset(scene_type="procedural_indoor", indoor_seed=777, ...)`
uses dataset index `i` to request exactly `777 + i`. Random-access requests,
shuffling, repeated indices, and DataLoader workers therefore refer to the
same scene. Set `indoor_layout`, `indoor_density`, `indoor_human_density`, `indoor_quality`, and `indoor_gi_rays` directly;
the indoor depth default is linear. One engine/configuration is supported per
process. Use DataLoader's `multiprocessing_context="spawn"` when creating
workers after initializing a GPU engine in the parent.

`chunk_and_save(..., color_codec="raw")` preserves float32 sRGB color. It keeps
partial final chunks by default. Existing outputs require explicit
`append=True` and a dataset containing **only additional samples**; this is
append, not automatic dataset-index resume. Chunk iteration assigns every
chunk exactly once across workers, retains unequal final shards, and fails on
corrupt data unless `skip_corrupt_chunks=True` is explicitly requested.
Distributed training must handle unequal shard lengths explicitly rather
than relying on silent truncation. Cache fingerprints detect changed files.

`save_to_folders` and `FolderDataset` preserve all rows/channels, manifest,
calibration, semantic labels, and stored color encoding. NPZ labels are
authoritative. The old FFI `generate` example only implements the legacy
color/depth workflow and rejects indoor requests with a pointer to
`zeroverse_gen`.

## Qualification

CPU regressions are in `crates/burn/tests/indoor_roundtrip.rs` and
`crates/ffi/python/test_indoor.py`. The GPU qualification script below retains
its CLI logs, chunks, metadata, metrics, and final `report.json` in a new output
directory:

```sh
PYTHONPATH=/path/to/built/extension:crates/ffi/python \
  python crates/ffi/python/validate_indoor_dataset.py \
  --binary target/debug/zeroverse_gen --output out/dataset_qualification
```

It checks one versus two CLI workers, partial-chunk resume, rejected overwrite
and incompatible resume, native folder/Python interchange, out-of-order and
repeated indexed Python captures, and two spawned DataLoader workers. It uses
odd image dimensions (161 × 119), two cameras, three trajectory steps, and all
five RGB/geometric/semantic modalities. Temporal and co-visibility exports have
separate [flow](optical_flow.md) and [membership](co_visibility.md) regressions.
Pixel equality across GPU drivers or rendering backends is not promised.

Recorded qualifications retain their configuration, build and adapter identity.
Re-run the commands above to qualify a deployment; archived results do not establish
current throughput, a memory plateau or cross-device determinism. The
[architectural evaluation](architecture_v22.md) reports the latest bounded scene
and annotation audit.

## Windows and exterior context

Window-opening metrics record the roller housing and drive, housing radius,
hem height and loop drop in metres. A bank can use left-hand loops, right-hand
loops or cordless operation with any housing. Cordless openings omit loop drop.

`sky_cloud_form` records the main cloud layer, `sky_high_cirrus_present`
records a separate high ice layer as 0 or 1, and `sky_map_side_texels` gives
the side length of the shared directional sky map. From generator 498
the baker filters cloud edges in linear light before normalizing for
the room's diffuse illuminance. Rooms with an open courtyard use a
192 × 192 map for layered weather, cirrus or cumulus and 128 × 128
for a single stratus layer. Clear skies stay at 64 × 64. Window-only
rooms retain their 64 or 128 texels per side. The field depends on
the architecture and weather seed. All cameras, reflections and
indirect lighting use the same decoded radiance.

The architecture distributions include the base treatment of each nearby building.
`exterior_plinth_stock` encodes continuous cladding (0), render (1), precast
concrete (2), fired clay (3) and sheet-metal flashing (4). Installed bases
report their top elevation and projection in metres. Unitized courses also
report nominal unit length. These measurements describe exterior context visible
through windows.

From generator 415, `exterior_grade_cover` records asphalt (0), weathered slab
(1), pale stone (2), gravel (3), earth (4), lawn (5) or dry grass (6). Fired
clay (7) is available for fitted paving. Soil, walks and planting plots share
a site plan while the material seed controls pigment, grain and metric repeat.

From generator 416, `exterior_landscape_trees` counts installed trees per
room. Each tree contributes `exterior_tree_habit` (0 spreading, 1 vase,
2 flat-topped, 3 conifer), `exterior_tree_height_m`, the reserved
`exterior_tree_crown_diameter_budget_m` and `exterior_tree_first_branch_m`.
The rooted-plant height distribution includes these trees. The separate
`exterior_rooted_plant_species` distribution describes the nursery stock.

### Exposure and spotlight shadows

Automatic SDR output gives high-contrast daylight scenes a highlight shoulder
above exposed white. All cameras in the room share the response. Sample metadata
records the exponent in `exposure.auto_sdr_highlight_gamma`. A value of one
leaves the ordinary tone curve intact.

From generator 495, automatic SDR also uses a partial white balance sampled
once per room. It meters electric light from the primary ceiling fixtures,
diffuse daylight and the available direct sun. All views and instants share
the result, so a moving person or a camera turn cannot change the correction.
`exposure.auto_sdr_temperature_tint` gives the two Bevy color-grading offsets,
in temperature and tint order. Zeroes mean no adjustment. Explicit curves and
linear HDR exports retain their selected response. The raster sun uses spatial
Gaussian shadow filtering for stable penumbrae across camera poses. Exposure
and light intensity retain their metric meanings.

From generator 500, ceiling spotlights reduce the shadow offset on upward
surfaces nearly parallel to the light's shadow map. Small objects can cast
shadows right up to their bases. Walls and steeply tilted fixtures retain
the usual offset to suppress self-shadowing. This adjustment uses the mesh
normal and lamp axis, independent of the camera and animation clock. It
applies to Gaussian and hardware 2×2 filtering and uses the existing shadow
maps and taps. The sun, other lights, exposure and geometry labels are unchanged.
