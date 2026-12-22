# Procedural interiors

`procedural-indoor` (also accepted as `procedural_indoor`) is a separate scene mode.
It creates geometry and textures in memory; it needs no MatSynth catalog, GLTF
furniture or environment photographs. Occupied scenes use the bundled AnnyBody
reference embedded in the executable. Zero human density omits model decoding. Cornell, object, room,
semantic room and human modes remain available.

This is a substantial procedural/PBR baseline, **not a demonstrated state-of-the-art
photorealistic renderer**. The implementation and validation below separate what
works from what has not been qualified.

The generator samples polygonal footprints, ceiling planes, floor levels,
window apertures, activity mixtures, furniture components, surfaces and lighting.
Tapered walls, chamfered corners, exterior cut-ins, archways, pillars and furnished
mezzanines share the same geometry program used by placement, camera clearance
and export. See the [architectural evaluation](architecture_v22.md) for structural
qualification and aligned rendered views. The current
[dense-room robustness audit](procedural_space_robustness.md) checks constructed
object bounds, wall mounting and prop support across 512 rooms, with native RGB
and geometric annotation evidence.

## Room attendance

Studio’s **People density** control and `--indoor-human-density` set the mean requested attendance across gathering rooms. At the default of 0.25, a lecture hall, conference room or cafeteria can be empty, between sessions or nearly full. A density of 0 disables people. At 1 the generator tries every offered place. Open offices, coworking spaces, libraries, training rooms, classrooms, cafés, restaurants and public suites containing these activities use the same policy.

Attendance is drawn once per room seed. Twenty percent of draws select an empty or full gathering, with the chance of full equal to the configured density. The other draws cover intermediate attendance continuously with the same mean. At the default density, about 12% of gathering seeds request at least three quarters of the places before rounding and clearance checks. Seated places come from installed upright chairs and individual dining-booth cushion bays. Standing places come from separate patches of supported floor, including queue space. Door approaches, circulation aisles and staff access stay clear of standing groups. Each person's final pose must fit the furniture, architecture and other occupants.

Generated room manifests expose the offered and requested seated and standing counts in `attendance`. The `humans` list contains the people actually placed and their seat IDs. The human-motion fraction and actor budget separately control how many of these people enter the motion sampler.

## Avatar appearance and pose

The adult body sampler varies stature, build and limb proportions. Nose width, lip span and chin projection vary independently of jaw breadth, cheek prominence, waist and abdomen. The upper and lower lids turn around the fitted eyeballs. A fraction of readers, desk workers and food-preparation workers aim both eyes toward their posed hands. The upper lids follow downward gaze. This initial gaze follows the head during playback. Walkers usually swing each arm opposite the advancing foot. Relaxed standing poses can leave either or both arms hanging near the hips. Resting fingers curl progressively from index to little finger. Supported palms and equipment grips use contact-specific poses.

Cheek, nose and under-eye tones, freckles and brow density vary by person. Skin and brows share one opaque mipmapped texture that stays attached through motion. Closed-mouth expressions vary with activity and hold throughout a take. Straight cuts follow a sampled comb direction across the scalp. Swept and pixie cuts can expose the forehead or wear a graduated fringe with unevenly spaced locks. Loose hair can graduate from long rear locks to shorter sections worn over either shoulder, both or neither. Coiled cuts vary temple fullness and curl definition independently of crown height.

Tops vary how closely the front hangs from the chest toward the waist, with outfit-specific ease, crew, scoop or V necklines, straight or curved hems and optional contrast binding at the collar and cuffs. Some tees, polos and knit tops use raglan sleeves, a shoulder yoke or a chest band. Woven shirts can have a contrasting yoke. These pieces share the main cloth weave. During procedural motion, cut edges, stitches, pockets and fastenings inherit the animation weights of the body triangles on which they were fitted. A hand resting against a jacket can move away without pulling its hem. Blazers and cardigans vary their opening at the collar, fastening point and hem. Blazers add a folded notched lapel, and the shirt underneath can have its own solid dye. The room manifest records each person's appearance and pose for replay. Room metrics summarize the controls on the people, cuts and outfits that use them.

## Run and inspect

```sh
cargo run --bin bevy_zeroverse -- --scene-type procedural-indoor --indoor-seed 6
cargo run --bin bevy_zeroverse -- --scene-type procedural-indoor --indoor-seed 3 \
  --indoor-layout conference --indoor-density 0.8

# CPU-only geometry/distribution audit: does not initialize a GPU.
cargo run --no-default-features --features multi_threaded --example indoor_validate -- \
  --seed 0 --audit-seeds 10000 --output out/indoor_audit

# Actual GPU RGB/depth/normal/semantic/position capture, including validation.
cargo run --no-default-features --features multi_threaded --example indoor_validate -- \
  --seed 0 --audit-seeds 10000 --renders 8 --cameras 4 --width 800 --height 600 \
  --labels --output out/indoor_final
```

Use `--human-density 0 --asset-root` pointing to an existing empty directory to test
architecture/furniture independence from external assets, and `--rotation-augmentation` to rotate the entire scene and cameras.
Native headless capture uses image targets and needs a working graphics adapter,
but no window or display server. The CPU audit does not require a graphics adapter.

The viewer starts inside the generated room. The existing regeneration control
advances the scene seed. `--indoor-layout mixed` (alias `all`) samples all 33
concrete programs. Open offices, conference rooms and coworking spaces together
receive about 21% of whole-room proposals. Explicit choices are `conference`, `open-office`,
`lounge`, `training`, `coworking`, `breakroom`, `reception`, `library`, `workshop`,
`studio`, `kitchenette`, `kitchen`, `elevator-landing`, `cafe`, `cafeteria`,
`classroom`, `lecture-hall`, `showroom`, `gallery`, `public-suite`, `restaurant`,
`fitness-room`, `cycling-studio` (alias `spin-studio`), `gymnasium` (alias `sports-hall` or `volleyball-hall`), `grocery-store`, `clothing-store`, `hallway` (alias `corridor`), `stair-hall` (aliases `stairway` and `stairwell`), `courtyard`, `yoga-studio`, `laundromat`, `rehearsal-room` and `locker-room`.

Within `conference`, 55% of seeds draw an executive boardroom. General
meeting and suite layouts also support small, nearly round tables. The same
distribution applies when `mixed` draws Conference. Executive tables grow
mainly along their two side rows, with independently varied width, one or two
end seats, joined top panels and a multi-bay frame. The room reserves level
floor for the chairs and a separate door approach behind their backs.

At density 0.65, 355 of 640 Conference rooms had an installed executive
boardroom (seeds 0–511 and 1000–1127). Quantiles describe those 355 rooms.

| Installed boardroom measure | 10th percentile | Median | 90th percentile |
| --- | ---: | ---: | ---: |
| Table length | 4.22 m | 5.87 m | 10.08 m |
| Table width | 1.70 m | 2.17 m | 2.73 m |
| Installed seats | 8 | 11 | 20 |
| Floor occupied by the tabletop polygon | 14.9% | 20.2% | 28.9% |
| Floor enclosed by the table and seated chairs | 40.0% | 49.2% | 59.8% |

These frequencies are generator design choices. Manufactured conference
tables provide a dimensional reference for the small and medium range. The
Eames line, for example, offers tops 1.52–6.71 m long and 0.76–1.52 m wide.
[Herman Miller product dimensions](https://www.hermanmiller.com/content/dam/hermanmiller/documents/product_literature/product_sheets/eames_conference_table_product_sheet.pdf)

`IndoorManifest::executive_boardroom()` and the `executive_boardroom` field in
`architecture.jsonl` report the installed dimensions, seat count, tabletop
area, seating envelope area and room floor area. The seating envelope is the
table-aligned rectangle enclosing the tabletop and settled chairs. At density
0.65, seed 1084 has a 2.51 × 2.19 m four-seat meeting table. Seed 1032 has a
5.81 × 1.94 m ten-seat board. Seed 1057 has a 14.86 × 3.69 m thirty-seat
flagship board with 40.4% tabletop floor coverage and a 66.9% seating envelope.

Kitchen profiles create connected service stations with supported cooking and storage accessories. [Procedural kitchens](procedural_kitchens.md)

Workplace zones sample a furnishing pattern from a continuous activity mixture.
A café, restaurant, cafeteria, shop, gallery or showroom can keep its public
entrance and main activity while using a side bay for storage, work or seating.
A workshop bay can fit a workbench with room to use it. Some enclosed suites
have two working doorways. An enclosed room can also have its own floor finish
and laying direction. The manifest records the fitted zone, material and
metric texture origin in `program.floor_refit`. [Room composition and variation](room_program_composition_plan.md) · [Measured room use](qualification/local_room_use.md)

Density accepts `[0, 1]`. `--indoor-human-density` controls occupancy independently (default 0.25, zero disables people). Invalid density values fail generation.

## Generation contract

`src/scene/procedural_indoor/` separates layout, geometry, surfaces, object builders,
architecture, runtime integration and validation. `IndoorManifest` is a versioned,
serializable record of the seed, dimensions, layout, styles, lighting, instances,
support relationships, camera paths and optional world rotation.

- Furniture placement blends activity priors over continuously sampled functional
  zones, partitions, spacing, object proportions and coordinated finishes.
  Supporting surfaces and circulation space constrain placement.
- From generator 558, a staff break area can combine a wall counter, a sink or
  refrigerator, dining tables and informal seating. The counter needs a solid
  wall run and a clear approach. Smaller spaces can keep just the counter.
  Lounges and coworking spaces sometimes share these facilities.
- From generator 561, some cafeterias mix communal tables with smaller groups
  of two to four seats. These tables can turn to fit narrow bays. They keep
  clear of whole rows, staff access, queues and circulation routes. Each needs
  a usable chair on both sides. Quieter venues can keep the open space.
- From generator 563, diners sometimes arrive in pairs. Restaurants favour
  sharing a table more than cafés. A pair can take two nearby seats in the
  same dining area without changing the attendance draw or displacing a
  laptop user. If the first seats don't fit, a companion can take a spare
  place near a diner who is already seated. A booth stays fixed while its
  occupants shift along the cushions to clear the table and one another.
  The venue influences flowers, potted plants and dispensers.
  Individual tables can stay bare, have drinks near the seats, or serve meals.
  The table clutter settings still control activation and amount.
- From generator 564, cafés, cafeterias and restaurants can furnish several
  tables from the same batch of chairs, add a second finish or mix in
  replacements. Seats at a table can share a back design, base and upholstery
  while retaining individual dimensions and wear. High stools and lecture
  seating keep their own fitting rules.
- Coffee tables can have loose seats, a sofa, or both. A laptop on a low table
  faces a nearby seat, while typing poses require a working-height surface.
  A sofa can seat several people. Each person's `chair` identifies the sofa
  and `pose_program.waiting_seat.bay` identifies their place on the upholstery.
  Chaise extensions and obstructed cushions stay out of the seat draw.
  Conversation partners must share a clear sightline.
- Auditorium seats tip up about a rear bearing between two floor-mounted
  supports. Folded seats are excluded from seated-human placement. Portable
  classroom chairs have a bent-tube frame and a contoured writing tablet on
  either side. The geometry audit records the seat and tablet dimensions.
  Dataset metrics include tablet handedness, seat depth and installed fold angle.
  Office caster chairs have paired tyres on offset swivel axles. The adjustment
  mechanism fits the underside of the actual pan. Fixed-height swivel pedestals
  have a plain column. Gas lifts have an exposed piston, a sealing collar and a
  left- or right-hand paddle or sleeve that rotates with the seat. Cast spokes
  taper from the hub to their wheel or glide in a shared radial cross-section.
  Dataset metrics record the mechanism, control side and hub height.
- On upholstered chairs, the backrest connects to the seat pan with paired
  tubes, bent steel straps, laminated wood stays or a forked swivel spine.
  The bend clears the cushion and meets the lower edge of the actual back,
  including individual spindles and open frames. Chairs at the same table can
  share mounting hardware. The geometry audit describes each mount, and dataset
  metrics report its style, stock width, section depth and nominal bend radius.
- Office workstations can form rear-to-rear desk banks with outward seating.
  The available depth determines whether both desks and chairs fit. Other zones
  retain separate rows, and teaching rows share a forward direction. Desks
  include telescoping column frames, offset feet and optional timber, fabric or
  metal modesty panels. The seat and body clearance queries cover these parts.
  The metrics export records the fraction of admitted desks in opposed banks
  and the measured gap between them. The [workstation and surface study](qualification/workstations_and_surface_mapping.md)
  includes realized frequencies and rendered foreground co-visibility.
- Turned objects such as planters, vessels and lamp bases use planar material
  coordinates on flat caps and rims. Curved sides follow distance along the
  profile, keeping the PBR maps continuous across changes in taper.
- Tables blend ellipse, racetrack, rounded polygon, tapered and boat-shaped
  outlines. Conference programs sample larger spans (up to roughly 10 m where
  room clearance permits), with repeated T-foot, twin-column, trestle, portal,
  panel or drum support bays joined by structural beams. Chairs follow the true
  tabletop perimeter with continuous spacing, phase and angular variation; seat
  capacity follows usable perimeter and occupancy rather than a fixed row count.
  Meeting chairs retain their sampled swivel when pushed in: clearance limits
  insertion depth instead of straightening every seat against the table edge.
  Occupied chairs carry the person's orientation and retain body/leg clearance.
  Assembly receipts and metrics record realized seats, dimensions and support bays.
  Compact tables retain their independent leg, apron and pedestal programs. Chairs
  vary seat/back curves, height, headrests, arms and bases; backless stools and
  modular upholstered seating are included. Builders also cover shelving/books,
  potted plants, bins, whiteboards, displays, computers, clocks, rugs, lighting,
  storage and tabletop drinks, stationery, microphones and phones.
  Starting with generator 562, floor planting favours walls, columns and
  furniture for low pots. Taller plants can still mark freestanding islands.
  The room samples its full set of plants first. Nearby pots can follow one
  another along the same wall, including angled walls. A move must preserve
  usable aisles, doors, access to fixtures and support under the canopy.
  Each pot stays in its own zone and on its original floor level. If the
  perimeter is busy, the sampler tries up to six nearby wall recesses or furniture ends
  before falling back to the original valid location.
  Supported belongings use area-aware count/coverage budgets, unequal task
  clusters, independent headings and a scattered component. Loose belongings
  avoid a sampled work patch; exact support outlines and inter-object clearance
  remain authoritative. Conference seats have independently selected contents
  instead of identical settings. This dressing also covers cafe/classroom
  tables without placing office appliances on dining tables. Loose dressing
  targets at most 56 total items and uses at most 288 proposals per surface;
  existing functional equipment is preserved even when it exceeds that target.
  Bags include briefcases, backpacks, totes, satchels and duffels with distinct
  shell profiles, flat carrying straps, attached pockets, closures and material
  regions. Dimensions, fullness, taper, handles and finish vary continuously;
  all components retain the bag's semantic label and instance bounds.
- Chairs sample pulled-out and pushed-in positions, including occupied seats.
  Insertion and alignment use the actual convex top and shared structural support
  program (legs, pedestal bases, braces, panels and cable trays). Seated bodies
  move with their chair; working poses sample asymmetric one- and two-hand
  reaches above the top, with bounded collision-checked alternatives. Resting
  and conversational poses remain available. Static working poses also sample
  one- and two-hand tabletop support. Palm-down
  wrist frames and fixed-length arm IK fit actual Anny hand thickness after foot
  grounding. Geometry reports record contact gaps, supported vertices and sleeve
  compression. Manifest joints describe the placement pose; rendered pose
  annotations use the grounded, contact-refined joints. Walking actors clear
  these static constraints; grasping and
  animated contact dynamics are outside this support model.
  Conservative body/clothing clearance can retain a shallower insertion when a
  sampled pose or table structure leaves insufficient room. Insertion never
  shrinks a chair or ignores table supports.
- Surface arrangements vary shared workspace offsets, handedness, spacing,
  alignment and independent item jitter. Loose accessory clusters mix with
  uniform proposals across the top. Input devices follow the display's working
  side; supported props still pass top-outline, peer-overlap and ceiling checks.
- The polygonal envelope and sloping ceiling determine wall meshes, exterior
  apertures, inset frames, mullions, sills, shades and fixture heights. Window
  area can span multiple facades, with tall, ribbon or stacked openings.
  Window textiles have independently sampled dye and lining. Unlined, dimout
  and blackout stocks reuse the woven PBR maps. Roller fabric feeds over the
  head rail at constant weave scale, and Roman folds drape between lift lines.
  Woven-wood sliding screens park on separate tracks. Gaps between their
  splints admit light and reveal the background in RGB and geometric annotations.
  The daylight meter accounts for the width occupied by stacked panels.
  An internal glazed partition connects the furnished neighboring room.
- Arched portals, pillars, acoustic treatments, trim and ventilation add structural
  detail. Sunken bays occur most often in lounges. They can have a broad stepped
  front or a narrower, offset stair with solid floor on either side. The room
  reserves a level landing at each end. Empty seating bays may receive a sofa or
  bench against the back wall. Kitchen work zones keep their floor free of
  depressions. Tread edges and retaining faces share the floor annotation and
  can use different finishes. Mezzanines include supports, stairs, guards and
  furnishings. Glass and solid guard panels fit
  between post-mounted edge clips or continuous channels. Metal jaws and rubber
  gaskets grip both faces. Channel ends follow the stair rake. Each installation
  records the hardware dimensions, finish and clip heights or channel setback.
  Opaque perimeter walls can carry veneer, acoustic fabric, ceramic slab, brick
  or concrete block linings. The manifest records their installed height,
  module pitch, recessed joints and finish. Panels end at the actual openings
  and share the wall semantic class.
  From generator 568, one eligible wall can carry closely spaced upright
  veneer or fabric ribs. The gaps expose a recessed backing. Ribs follow
  the roof and stop at openings. Pitch increases on long walls to bound the
  mesh size. Look for `Ribbed` in `wall_lining_arrangement` or call
  `WallLining::is_ribbed()` on the recorded lining.
  From generator 574, pitch sets the range of gap widths and the gap
  limits recess depth. Both dimensions vary even on wide battens. The
  manifest stores the resulting profile in metres.

  From generator 565, a painted feature wall may have a low dado, an upper
  colour, a broad stripe, a vertical bay or an arch on uninterrupted plaster.
  Some rooms keep whole-wall finishes. A common height can tie two walls
  together, and nearby window sills or heads can set the paint line.
  The design uses the room seed. It can use plain paint or textured stock.
  Openings, lining and ceiling shape limit the available area, and a mural
  takes precedence. The renderer divides the inside face along paint edges,
  preserving the wall label and the original surface depth. The
  `wall_paint_layout` metric counts designs on the finished walls after
  mural placement. The `paint_*` dimensions are measured in metres.

  Interior columns can be cast concrete, painted plaster, timber veneer or sheet
  metal. Wrapped shafts can have recessed horizontal joints and a separate base.
  Their texture coordinates follow the perimeter in metres and their tops follow
  the local ceiling slope.
- Suspended acoustic grids use square lay-in, square tegular or beveled tegular
  boards on painted metal T runners. The manifest records board thickness, edge
  drop, web clearance, runner width and the installed mineral-fiber facing.
  Fine-fiber, pinhole and fissured boards use metric color, normal and roughness
  maps with independent cuts from the same stock. All parts retain the ceiling
  semantic label. Recorded grids from earlier manifests retain their original shape.
- Flat rooms can have a wall-to-wall acoustic ceiling. Its grid follows the
  footprint through alcoves and chamfers. Square and rectangular stock uses
  600, 609.6 or 625 mm modules with balanced border cuts. Compatible panel
  lights fit complete bays on the existing circuit. The other service bays
  contain four-way supply diffusers or slotted return grilles with real openings.
  The manifest records their locations and dimensions in `ceiling_installation.room_grid`.
  Recessed fixtures keep their lamp instance IDs for annotation. The border
  layout and supply diffusers draw on commercial installation details.
  [Suspended ceiling installation guide](https://www.armstrongceilings.com/pdbupimages-clg/225619.pdf/download/general-installation.pdf) ·
  [Four-way diffuser section](https://www.titus-hvac.com/file/273/PCS-AA-SUB.pdf)
- Wood, flooring, fabric, paint, foliage, concrete and other surfaces have distinct
  material roles and correlated construction/finish samplers. Each supported
  substrate blends four physical process regions with continuous scale and finish
  variation. Generated 256²/512² maps use metric UVs, linear normal/roughness data,
  sRGB albedo and full mip chains. Flooring includes varied timber/mineral
  installations, heathered carpet yarns, colored flecks and rug pile. Carpet
  pile influences roughness and relief. Broadloom runs continuously. On modular
  carpet, dye and pile follow each cut tile. Installations include parallel pile,
  opposing courses, quarter-turned square tiles and non-directional layouts.
  Rectangular planks can reverse end for end while retaining their yarn scale.
  Material manifests record the installation and pattern registration. Mineral
  floors can use matching or contrasting grout. Mesh parts remain batched by
  material and semantic class within each instance, with bounded texture slots.
- From generator 560, carpet dye lines can form staggered courses, diagonal
  latticework, chevrons or paired stripes. The main floor also varies across
  the room. Brushed pile, timber tones and polished or scuffed areas can
  continue across stock repeats. Wear near entrances follows actual openings.
  The renderer samples a single 128² or 256² mipmapped finish per room in
  metric coordinates. It shares the stock normal and packed occlusion maps.
  Stair treads and independently refitted floors keep their own finishes.
  These optical changes leave the mesh and geometric annotations unchanged.
- Daylight, overcast and evening vary sun direction/intensity, luminaire output,
  exposure and color temperature. Shadowed lights, transmission, a generated
  environment reflection proxy, native SSAO, FXAA and restrained bloom serve RGB.
  Wall sconces can light the wall upward, downward or at a cant. Aperture
  geometry determines their emission direction and diffuser luminance.
  Recessed downlights have reflector cups, and some panel lights have a central
  diffuser flanked by sloped reflectors. Cup depth, panel opening and louver
  spacing shape the direct beam. The same angles also feed indirect lighting.
  The irradiance bake samples the air inside the primary room and adjoining bay.
  Grid cells above sloping ceilings and outside cutouts inherit nearby indoor
  samples, keeping sunlit rooftop probes out of the interior interpolation.
  CPU and native GPU bakes reconstruct each of the six directional irradiance
  lobes from the probe and its visible grid neighbours. The weight uses linear
  RGB sampling variance. A partition blocks the connection and a resolved light
  or colour edge suppresses blending. Each connection exchanges equal amounts in
  opposite directions to conserve the total of each RGB lobe. Relocated slots copy the completed source
  estimate. This runs once per bake and only affects indirect diffuse lighting.
  RGB postprocessing is removed from annotation passes.
- Solid furniture uses rotated footprint rejection, wall margins and a clear
  doorway approach. Props have explicit supporting surfaces. Cameras use continuous
  swept collision tests against furniture/columns, not just clear endpoints.
  Paths maintain a 0.28 m clearance around nominal object envelopes, including supported props, columns and suspended lights; viewing directions are checked throughout motion.
  Underfilled lounges complete accepted sofa groups with front or side tables and
  reading lamps after service furnishing. These bounded recovery proposals retain
  the same furnishing minimum, floor/step support and collision checks.
- From generator 566, wall clock heights refer to dial centres above the
  local floor. A second clock is more likely across a partition or facing
  the opposite audience in a large room. Spacing also depends on dial size.
- From generator 571, a noticeboard can be empty, collect loose postings,
  display rows of flyers or group handwritten tasks into columns. Papers
  step down in format to clear the frame and divider. Each board has at most
  one calendar. Posters, announcements and schedules draw different topics
  from a shared pool, even when only some texture pages are requested.
  From generator 572, each sheet reserves a clear strip for the pin heads.
  `noticeboard_arrangement` describes the intended layout and
  `noticeboard_note_count` counts the sheets that fit.
- From generator 567, some wall shelves carry supplies for nearby activities.
  A tea station can have clean cups, glasses, plates or bowls even in an office.
  A ledge near desks might hold files or a small speaker. Height, depth and
  free space limit what fits. Stored cups are empty. From generator 570,
  matching stored bowls and plates share a profile within each finish.
  From generator 573, some dry mug sets rest on their rims. Handles can
  line up or turn toward the aisle when the whole row still fits. The
  metrics report `shelf_mug_contact` and `shelf_mug_handle_forward`, where
  +1 faces the aisle, 0 follows the shelf and −1 faces the wall.
- Bookcases and open cabinets hold upright rows, supported leaning rows and
  horizontal stacks. Storage units placed along an activity-zone edge face
  their openings into that zone. Leaning books rest on the shelf and bear against the next
  volume, a solid divider or a weighted bookend. A short series may share a
  trim size and jacket design while individual volumes vary in thickness.
  Loose and shelved books can carry an unfolded front, spine and back print.
  Reading copies favor paperbacks and hardbacks. Field notebooks retain wire
  bindings, elastic closures and their own covers. Closed copies may rest back
  cover up, and stacks can alternate binding thickness and spine direction. Matte, satin and laminated stocks
  vary by edition, and some prints have spot varnish registered to the ink.
  The artwork uses the binding surface in RGB and surface annotations. Dataset
  metrics count binding types, back covers facing up, and head-to-tail placement
  within loose stacks. From generator 569, neighbouring groups on a support
  coordinate jacket choices before reusing a title. Matching sets can still
  repeat. From generator 575, the tabletop gets first choice. Books for
  the shelf underneath reserve their titles before checking seat clearance.
  If a person blocks a stack, the remaining books keep their covers.
  From generator 576, the room's eight book editions also check for
  repeated wording. A later duplicate gets a different title on both
  spine and front. This check uses the material seed even when only one
  jacket is requested. The renderer still builds only the requested maps.
  Books retain the books semantic label, and bookends belong
  to the shelving that supports them. Open-frame
  bookcases have recessed decks bearing on side rails, with a diagonal brace,
  alternating bay braces or horizontal stretchers behind the rear posts.
  Usable shelf depth accounts for the frame when placing books and loose objects.
- Cameras cover seated, low, standing and elevated viewpoints, roughly 0.7–3.25 m
  above the local floor, with both near-horizontal and content-directed gaze,
  varied intrinsics and configurable travel lengths. The independent
  [baseline control](multiview_cameras.md) sets spacing and shared-view constraints.
  Cubic Bezier paths vary bend, target and roll; the full curve is clearance checked
  against the local floor, sloped ceiling, walls and obstacles.
  Even single-camera streams span
  height strata across seeds. Camera count does not change furniture; it can change
  the accepted rig when overlap and spacing constraints require a different group.

An explicit seed produces a reproducible manifest with the same generator version
and build. Regeneration uses `base_seed + scene_index` with wrapping u64 arithmetic;
changing the configured seed resets that sequence. Independent ChaCha8 streams
separate layout, cameras and surface/object detail. Pixel-identical rendering across
GPUs/drivers is not promised. Keep the manifest, generator version, code revision,
configuration and renderer identity with datasets; split by **scene seed**, not view.

## Small fixtures and exterior context

Tissue boxes sample sleeve finishes, height, aperture width and depth, sheet lean,
pleat amplitude and phase. The opening is geometric; the visible tissue is a
pinched sheet with separate front/back normals. Bins vary continuously from
round/oval to rounded rectangular profiles, with taper, rim thickness, finishes,
open/divided chambers, pedal/sensor lids and moulded ribs. Paired waste stations
have a general-waste opening and a recycling inlet for paper, bottles and cans,
or mixed recyclables. The clear opening, offset and molded lip have metric
dimensions. Open baskets can have a folded liner cuff. Station lids and ribbed
baskets can retain the liner below the rim. Its folds and bottom are physical
surfaces with the bin's instance and semantic label. Metrics record the realized
inlet, its dimensions, and which liners are visible.

Wall hardware samples gang counts, faceplate finishes, edge radii, screw covers,
rockers, toggles, rotary/sliding dimmers and push buttons. Receptacles vary their
pin layouts and optional USB inserts. Connected leads use the builder's exact
primary socket frame. These are visual models, not electrical design drawings.

Exterior windows look onto streets, planted courtyards and covered patios.
The district samples building and garden counts first. For a street frontage,
the planner can exchange up to two pairs of plot uses to give larger eye-level
openings a view of neighboring buildings. The farther street samples the
directions left open between these buildings, in proportion to the visible
width and height of each aperture. Buildings and their sidewalks must fit
outside the near plots and below the finite sky. Open greens and views through
clerestories are part of the distribution. The layout depends on the permanent
openings and the seed, so moving or adding cameras preserves the neighborhood.

From generator 559, a windowed room can overlook the street from one to three
storeys up. Offices and circulation spaces have a higher chance of an upper
floor than shops. Either can still occur at street level. Open frontages and
courtyards stay on grade. Only the surrounding site moves. The occupied floor
remains at local Y = 0, including across the doorway into the adjoining room.
The site follows the stepped outline of that room down to the street.

Higher sightlines expose rooflights, mechanical equipment and solar arrays.
Folded roof edges meet the gable face or shed wall along shared seams.
On visible pitched roofs, metal seams follow the slope and tile courses
overlap downhill. Their relief and roughness are filtered together as the
roof recedes. The ridges in these finishes do not change geometric depth.
Chimney stacks and roof plant break up the more distant rooflines.
Some neighbouring facades use staggered brickwork or larger concrete
blocks. Joint depth, bond, unit dimensions and mortar colour vary by site.
The distant walls share filtered colour, relief and roughness maps across
their tints so the number of brick courses adds no geometry.
The distant street mixes recessed windows, balconies, shaded shopfronts and
trees. Some stretches open onto planted retaining walls or lower buildings
with roof gardens. Low shrubs grow in patches between the taller trees.
Denser streets are more likely to stay built up.
Some ground-floor sites also face a continuous street. In the metrics,
`exterior_storeys_below_room` counts complete storeys,
`exterior_floor_above_grade_m` includes the threshold above the pavement,
and `exterior_perimeter_street` records whether the distant row was built.
`exterior_planted_plot_fraction` gives the share of that row's lots set aside
for planting, including roof gardens. It is zero when there is no row.
`exterior_solar_probability` gives the local probability of selecting a
solar array before checking roof space and pitch. Some streets have none.
At dusk, some bays show a broad ceiling light or a smaller pool of light
lower on the wall. Curtains, shades and frames break up the glow.
These distant windows use shared textures and add no light or shadow passes.
In bright rooms looking onto a darker street, the exterior surfaces receive
less of the room's indirect light. Direct sunlight and interior lighting
are unchanged.
Sealed windows on distant buildings are opaque backings with a window label.
Through-glass annotations can see them through the room's transparent glazing.

An open garden can stay low or support a larger tree above its understory.
Broadleaf crowns spread, fork upwards or flatten near the top. Woodland
conifers carry layered needle sprays. Space between limbs lets a moving camera
see buildings, ground and sky at their respective depths.

Pergolas have load-bearing posts and beams with open rafters, tilted louvres or
partially covered fabric bays. Their shade cloth sags between supporting
battens. Plant heights respect the installed headroom. The metrics export
includes roof headroom, batten pitch, louvre angle, fabric coverage and the
area-weighted fraction of sampled horizontal window directions intersecting
building plots (`exterior_ground_storey_frontage_fraction`). This last measure
describes placement. Captured depth and semantics measure what each camera sees.
Exterior meshes carry `#exterior` for primary-room O-voxel exclusion. A finite
sky surface supplies depth on unobstructed rays.

The sky seen through these openings varies with viewing direction. Clear skies
have a blue upper dome, haze near the horizon and a brighter region around the
sun. Cloudier skies sample broad patches of cloud and brighten toward the
zenith, following the altitude dependence of the CIE overcast sky. The same
sampled beam transmission controls the strength of the direct sun. Each room's
sky is normalized to its metered diffuse daylight in linear RGB.
[CIE overcast sky definition](https://cie.co.at/eilvterm/17-29-111)

The room manifest records beam transmission, haze, cloud frequency and the
cloud seed under `program.domain.photometry.sky_distribution`. From generator
417, patches of high cirrus can cross blue sky or show through gaps in a lower
cloud deck. Their orientation, coverage and filament spacing vary by room.
In cumulus skies the sunward edges brighten while thicker interiors take on
cooler shaded tones. Fine lobes fade towards the horizon.
The generator bakes detailed skies at 128 × 128 and smooth skies at 64 × 64.
All cameras, reflection probes, diffuse indirect lighting and the Cycles
reference use that room's radiance map. Translating a camera preserves cloud
direction while the finite sky geometry supplies metric depth and position.
Older manifests replay their original directional or uniform sky.

## Dataset use

```python
from torch.utils.data import DataLoader
from bevy_zeroverse_dataloader import BevyZeroverseDataset, chunk_collate

dataset = BevyZeroverseDataset(
    editor=False, headless=True, num_cameras=4, width=640, height=480,
    num_samples=1000, scene_type="procedural_indoor",
    indoor_seed=0, indoor_layout="mixed", indoor_density=0.65, indoor_quality="auto",
    render_modes=["color", "depth", "normal", "semantic", "position"],
    depth_format="linear", playback_steps=1, ovoxel_mode="disabled",
)
loader = DataLoader(dataset, batch_size=2, num_workers=0, collate_fn=chunk_collate)
batch = next(iter(loader))
```

`indoor_manifest` is UTF-8 JSON carried as a ragged uint8 tensor. Use the provided
collator for manifests and variable-length annotations. Indoor Python indexing is
reproducible: `dataset[i]` requests `base_seed + i`, including repeated indices,
shuffled access and worker changes. Camera count does not change furniture or
previous camera samples. Split datasets by scene seed, not camera or timestep.

The canonical Rust `zeroverse_gen` CLI accepts indoor layout, density, quality,
rotation and codec settings. Indoor RGB defaults to lossless sRGB float32; depth,
normal, position and semantic planes are lossless. Worker count does not change the
scene assigned to an index. Resume validates the generation contract and actual
sample counts, including partial chunks; capture failures stop the export.
Completed finite indoor exports include per-scene counts, CSV records, calibrated
camera distributions and placement heatmaps in `metrics/`.

See [dataset configuration and export contracts](procedural_indoor_dataset.md) for
complete commands, resume semantics and tested Rust/Python interoperability.

For multi-view reconstruction, use the default [shared-surface camera policy](multiview_cameras.md), with overlap and baseline controls plus rendered-depth qualification.

## Capture and color contracts

The validation CLI writes `distribution.json`, `metrics.json`, `scenes.csv`,
`objects.csv`, `humans.csv`, `cameras.csv`, `placement_heatmaps.svg`, geometry counters and, per
seed, `manifest.json`, `capture.json`, PNG previews and little-endian `.rgba32f`
buffers. `--no-raw` omits the large raw files. Count histograms include zero-count
scenes and separate the main room from its neighbor. Heatmaps measure normalized
object centers and camera path occupancy, not visible instance counts.

`--playback-steps 3` validates the start, midpoint and endpoint of every camera
trajectory against captured transforms/FOV/near/far. Each view records actual
intrinsics, time, semantic pixel counts, RGB signal statistics and annotation
alignment. Run IDs and completion markers prevent mixing stale or partial captures
into an accepted report. `--stratified` selects the first seed in each observed
layout × lighting × floor × furniture cell, with balanced ordering for smaller
budgets; it does not filter by image appearance. It rejects absent/nonfinite buffers, degenerate RGB signal,
invalid semantic palette sizes and inconsistent geometric/camera annotations.

| Output | Meaning |
| --- | --- |
| RGB raw | Bevy tone-mapped **linear** RGB, not scene radiance |
| RGB PNG / indoor dataset exports | Fixed linear-to-sRGB transfer; no second tone map or image/channel min/max scaling |
| Linear depth | Positive camera z depth in metres; depth PNG is only a `/15 m` visualization |
| Normal | View-space geometric normal encoded as `0.5 * normal + 0.5` |
| Position | World position normalized to the selected reconstruction AABB. Decode with `min + value * (max - min)`. Visible context can lie outside `[0, 1]`. |
| Semantic | Existing semantic palette; PNG applies sRGB encoding, raw/tensor colors are linear |
| OBB / AABB | Constructed object bounds and the selected reconstruction region |
| Optical flow / motion vectors | Forward correspondence to the next captured timestep, with validity and visibility masks; see [conventions](optical_flow.md) |
| Co-visibility | Per-pixel U16 membership in up to 16 capture cameras; see [numeric contract](co_visibility.md) |
| O-voxel | Surface geometry and semantic labels in the selected region. [Static capture contract](ovoxel_indoor.md) |

The native/WebGPU studio exposes **View & playback → Depth visualization**.
The web viewer defaults to Turbo. Native/CLI and dataset defaults stay unchanged
(normalized grayscale in the viewer config; metric linear depth in indoor dataset
capture). `--depth-format turbo` (shared URL:
`depth_format=Turbo`, Rust: `DepthFormat::Turbo`, Python: `depth_format="turbo"`)
selects a smooth Turbo palette, warm near and cool far. Its scale is
`log(1 + distance_metres) / log(1 + camera_far_metres)`, fixed for each camera
rather than fitted to each frame. The selector updates live without regenerating
the scene. The original color ramp and linear/normalized formats remain available
and unchanged. Turbo explicitly outputs display color in linear RGB with the
usual hit alpha; use `Linear` for metric training targets. The underlying geometry
attachments, positions, clipping and calibration are unchanged.

Glass is treated as the first opaque geometric surface in depth/normal/position/
semantic passes even though RGB sees through it. This policy is intentional and
must be considered when training cross-modal tasks. Labels are not transparent-layer
ground truth or pixel-level object-instance IDs.

The scene AABB annotation and viewer gizmo enclose the primary room and its
structural shell by default. Set `indoor_camera.reconstruction_scope` to
`"main_envelope"` to include adjoining interior program zones. Both settings
use the same bounds for position and O-voxel export. Visible exterior context
still decodes to world coordinates, including when voxel export is disabled.
[Reconstruction scope and examples](ovoxel_indoor.md)

**Precision:** native indoor dataset capture uses a dedicated geometry pass with
its own depth test and two RGBA32F attachments. World position/linear depth and
view normals/semantic IDs bypass the RGB HDR pipeline. The established depth,
normal, normalized-position and semantic dataset planes are expanded on the CPU
without float16 quantization. `annotation_precision=float32_geometry` records
this path. Interactive annotation display and legacy modes retain the HDR16
path (`float16_hdr`). RGB still uses Bevy's HDR/tonemapping pipeline.

PNG previews remain visual previews, not the authoritative geometric tensors.
`ColorEncoding` metadata prevents repeated RGB conversion when chunks are loaded
and saved again. Dataset resumes require a matching recorded capture contract.

## Validation evidence

The [architectural evaluation](architecture_v22.md) records all 512 consecutive
layout seeds and the first 32 rendered rooms without appearance filtering: four
cameras at two times produce 256 aligned RGB/depth/normal/semantic/position views.
It reports feature frequencies, structural uniqueness, semantic coverage,
annotation alignment and CPU/GPU voxel agreement. These are bounded diagnostics,
not a photographic-realism or downstream-training qualification.

![Every consecutively rendered room, first camera](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/architecture_v22/consecutive_rooms.jpg)

Reproduce the architectural audit and report in a fresh output directory:

```sh
cargo run --no-default-features --features multi_threaded --example indoor_validate -- \
  --seed 0 --audit-seeds 512 --renders 32 --cameras 4 \
  --width 640 --height 400 --playback-steps 2 --labels --no-raw \
  --gi-rays 1024 --output out/indoor_review
python scripts/report_indoor_architecture.py out/indoor_review out/indoor_report
```

The report requires Pillow and matplotlib. Its input hashes and capture metadata
identify the evaluated build. CPU audits also export object/count distributions,
calibration and trajectory metrics, placement heatmaps and architecture programs.

Regression commands:

```sh
cargo test --lib --no-default-features --features multi_threaded
cargo test --lib --no-default-features --features multi_threaded \
  broad_density_sweep_is_valid -- --ignored --nocapture
cargo test -p bevy_zeroverse_burn --lib --test indoor_roundtrip
cargo test --test procedural_indoor_render --no-default-features \
  --features multi_threaded -- --ignored --nocapture
cargo test --test procedural_indoor_lighting --no-default-features \
  --features multi_threaded -- --ignored --nocapture
cargo test --test procedural_indoor_viewer -- --ignored --nocapture
cargo clippy --workspace --all-targets -- -D warnings
python crates/ffi/python/test_indoor.py
python scripts/test_indoor_report.py
```

For a quick check of interior details, the first command exercises wall seams,
stored cups, book reservations and sparse texture requests on the CPU. It also
checks that the inspection cameras have subjects in all six storage fixtures.
The next two render posted sheets from two directions and compare their
print, semantic label, normal and metric depth. They use the same fixture
search in an open office and a classroom.

```sh
cargo test -p bevy_zeroverse --lib --features human_motion -- --test-threads=1 \
  opposing_edges_match_exactly put_away_mugs a_blocked_lower_stack \
  choosing_other_prints two_weather_data_spines sparse_book_orders shelf_capture_subjects
cargo test -p bevy_zeroverse --lib furnished_noticeboard_print -- --ignored
NOTICE_CLASSROOM=1 cargo test -p bevy_zeroverse --lib furnished_noticeboard_print -- --ignored
```

For the native storage checks, the cameras aim at the contents of an installed
compartment. With generator 576, the bound files are in Coworking 467027,
the open cabinet with a vase and books is in Breakroom 467131, and the wall
cabinet is in Training 467234. The two book cover views look at the same
printed row from opposite angles. Run the render tests one at a time to share
the headless sampler.

```sh
cargo test -p bevy_zeroverse --lib --features human_motion \
  storage::bookcase::tests::optical -- --ignored --nocapture --test-threads=1
```

For a visual check with generator 576, choose Mixed, seed 64 and furnishing
density 0.65. In this studio, compare human densities 0 and 0.25. A seated
person needs the space in front of the coffee table's lower shelf. The
lower stack disappears, but the top book keeps its *Social Spaces* cover.
In Mixed room 7500557 at the same furnishing density with no people,
look for *Ocean Science* and *Weather Data* on either side of *Alpine Routes*.

To review the view through windows, the first command below writes a CPU
preview and report for 64 furnished rooms to `out/exterior_diversity`.
The next two measure exterior mesh construction and material preparation on
the same 192 sites. The last one uses a native renderer to check depth and
semantic labels at the edge of an oblique window opening in room 7652369.

```sh
cargo test -p bevy_zeroverse --lib exterior_population_qualification -- --ignored
cargo test -p bevy_zeroverse --lib compare_exterior_assembly_at_the_same_apertures -- --ignored --nocapture
cargo test -p bevy_zeroverse --lib installed_facade_sheets_fit_the_site_budget -- --ignored --nocapture
cargo test -p bevy_zeroverse --lib through_glass_returns_the_near_jamb -- --ignored
```

Native GPU tests need a working display/adapter. The capture test exercises an
empty asset root, odd image dimensions, rotated scenes, all five modalities, real
OBBs, asset residency and switches back to Cornell/simple rooms. Legacy semantic
room/human modes still use their existing catalog assets.

## WebGPU / Wasm

```sh
cargo build --bin bevy_zeroverse --target wasm32-unknown-unknown --no-default-features --features web
wasm-bindgen --out-name viewer --out-dir www/out --target web target/wasm32-unknown-unknown/debug/bevy_zeroverse.wasm
python -m http.server 8765 --directory www
```

Open `http://localhost:8765/?scene_type=procedural-indoor&indoor_seed=6&indoor_quality=auto`.
Use `indoor_quality=portable` for fewer effects. The page checks WebGPU availability
and reports startup failures. Typed URL parameters accept reproducible seeds.

| Profile | PBR / procedural maps | Shadow maps | SSAO | Bloom | Glazing |
| --- | --- | --- | --- | --- | --- |
| Native Auto | yes | sun/spot 2048; point 1024 | yes | yes | refraction/transmission |
| WebGPU Auto | yes | yes, 1024 | omitted | yes | refraction/transmission |
| Portable | yes | disabled; direct sun disabled | disabled | disabled | alpha blend |

These profiles are explicit settings, not automatic quality or frame-rate promises.
Portable still requires the engine's WebGPU/PBR binding limits. Browser support is
for the scene viewer and displayed modes. `image_copiers=true` is rejected on Wasm:
browser dataset capture remains disabled and unqualified. The native asynchronous
transport and float32 geometry capture are not implemented for browser dataset
readback. Native Rust/Python capture remains supported.

See [WebGPU build and qualification](procedural_indoor_web.md) for the tested browser,
launch flags, adapter limits and reproducible runtime test. A successful Wasm build
alone is not runtime evidence.

## Remaining qualification and scope

The generator uses continuously sampled polygonal footprints, ceiling planes and
floor levels, with one adjoining office. The [architectural review](architecture_v22.md)
describes its supported geometry and measured coverage. It remains a bounded
building grammar: curved exterior walls, arbitrary multi-storey connectivity,
structural analysis and building-code compliance are not implemented. The
adjoining room and mezzanine decks remain rectangular. ARDY does not synthesize
stair climbing; unsupported level transitions are excluded from motion planning.
Material, clutter and AnnyBody garment surfaces can still look synthetic.
Exterior trees are generated in the garden parcels and distant street
described above. The distant scenery is designed to be seen from the room.

Native Auto uses multi-bounce diffuse transport computed from the generated
triangles on the GPU, with an independent CPU oracle. The filtered probe volume
still approximates spatial/angular variation; it is not full-image path tracing.
Reflections use a proxy environment, and area-light visibility, specular transport,
cloth/skin appearance, complex architecture and sensor models remain limited.
See the [GI contract and controls](procedural_indoor_gi.md).

Layout tests establish sampled validity and coverage. They do not establish a match
to real office distributions or downstream ML benefit. Procedural humans remain
stylized. No comparison against leading synthetic engines or a matched real-image
benchmark establishes a state-of-the-art photographic-realism claim.

Native Vulkan and headed Chromium WebGPU are exercised on the reported adapter.
Mobile GPUs, baseline-limit WebGPU devices, Safari, Windows and macOS remain
unqualified. Browser headless screenshots are not accepted when the GPU canvas is
blank. Native asynchronous dataset capture and native diffuse GI are separate
capabilities from the browser viewer.

## Sustained generation

Readbacks occur only for requested captures. RGB and the packed float32 geometry
attachments share queue-ordered copies, asynchronous mapping and one bounded
staging allocation per attachment. No per-camera blocking GPU wait is used.
Geometry annotations are rendered once per requested camera/time, and immutable
texture generation uses a bounded native CPU pool. The dataset CLI overlaps one
CPU writer batch with the next capture; it has no unbounded work queue.

```sh
cargo run --example indoor_bench -- --scenes 1000 --warmup-scenes 64 \
  --cameras 3 --width 320 --height 240 --gpu-timings --output out/indoor_bench
# Fixed-scene control separates regeneration behavior from repeated capture.
cargo run --example indoor_bench -- --scenes 1000 --warmup-scenes 64 \
  --fixed-scene --output out/indoor_bench_fixed
```

The benchmark measures complete dataset views, CPU preparation/capture time,
GPU timestamp spans, RSS and allocator residency, asset/pipeline/entity counts,
and staging bytes. `scripts/indoor_telemetry.py` adds matching-PID GPU memory and
utilization; device-wide activity is never attributed to the generator.
`scripts/indoor_bench_report.py` validates completion and exports JSON plus memory
and throughput plots. PNG/file encoding is excluded from this engine benchmark;
canonical CLI writer tests measure that separate path.

The direct benchmark commands inherit the caller's system memory-copy policy;
record the environment alongside timings. Finite indoor CLI jobs bound worker
lifetimes to 256 scenes by default; see the [dataset guide](procedural_indoor_dataset.md).
A bounded run does not establish unlimited-process stability.

Door leaves, hardware, opening states and cabinetry use shared construction/collision programs. See [doors and cabinetry](procedural_doors.md) for the manifest, semantic and category-atlas contracts.

### Optional room motion

`indoor_motion` can animate chairs, loaded carts, doors, appliance and cabinet hardware, window coverings, retractable projection screens, folding teaching-board wings, ceiling and desk fans, and loose items on tables or shelves. By default, moving tabletop items slide or turn in place. Handheld pickups are opt-in. A separate probability lets doors, drawers, appliance and laptop lids, and board wings pause at their stop and return within a forward clip. Loose cargo on a parked cart can move on its shelf. Independent appearance controls change electronic screen content and dim powered lighting on the shared capture clock. Full-travel clearance reservations are shared with human navigation and continuous dressed-pose admission. Disabled scenes retain static batching. See [articulated motion configuration and annotation contract](indoor_motion.md).
