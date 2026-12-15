# Room services and floor coverings

Room services use ordinary procedural object identities and the existing PBR,
semantic, instance-box, depth, normal and visibility paths. Strands share a small set of bulb materials.

| Feature | Sampling and constraints |
| --- | --- |
| Exit signs | Green or red illuminated EXIT letters, variable enclosure dimensions and finish. Mounted above the actual primary entry only when solid backing and headroom permit. These are visual fixtures, not a building-code compliance simulation. |
| Fire safety | Distinct wall horns, strobes, combined horn/strobes and round metal bells; ceiling smoke/heat detectors; reachable pull stations and manual call points beside actual entrances. Enclosure proportions, vent patterns, test buttons, protective guards and red/white/ivory/dark/metallic finishes vary. |
| Speakers | Existing tabletop speakers plus one to three matched wall units; continuous enclosure dimensions include soundbars and tall multi-driver columns. Real backing and installation clearance are required. |
| String lights | Wall or ceiling anchors support one to four unequal spans with independent sag, height and transverse offset. Socket pitch follows cable length with clearance for each bulb. Long leads hang near plumb. Clipped sockets twist around the wire. White, alternating and shuffled colors share up to eight tinted emission and brightness bindings without texture uploads. |
| Passive CCTV | Dome, turret or bracket-mounted bullet housing with a tilted optical port. Perimeter proposals face into the occupied room. Public entrances, circulation and retail areas have higher installation rates. Locker rooms are excluded. |
| Conferencing cameras | Swiveling fork, side-arm and drum heads on wall shelves or compact television perches. Perches fit the physical panel rim. Pan and tilt are sampled against clear sightlines to seats. |
| Microphone arrays | Table pods, rounded boundary panels and linear arrays share a family of acoustic finishes with ceiling plates and suspended arrays. Placement uses actual seats, tabletop outlines, free space and ceiling backing. |
| Video and speaker bars | All-in-one video bars have tapered, wrapped, capped and wedge cases with central, offset or dual optics. Meeting and teaching rooms more frequently receive horizontal speaker cabinets. |
| Wireless access points | Round, square or oblong housings with a downward status window and half a metre of clear space below the radio face. Workplaces and teaching rooms favor these devices. Large rooms may receive a spaced pair of matching products. |
| Exposed ducts | Circular spiral-seam ducting, square and rectangular sections, reducers, offsets, registers, hangers and folded seams. Service lane ordering and offsets vary independently of cross-section selection. |
| Angled ceiling fixtures | Adjustable downlights/tubes and modestly inclined suspended fixtures. Visible apertures, shadowed spotlights, CPU/GPU transport, reflection geometry and reservation bounds share one orientation. |
| Area rugs | Existing small mats plus larger furniture-bearing rugs up to 7.5 × 6.5 m before fit rejection. Exact rug contours are archived as support footprints. Fully contained furniture groups and supported props are raised by the actual 4–9 mm pile height. Partial support, floor-level breaks, entry paths and existing floor details reject the proposal. People are sampled afterward against the same support surface. |
| Wallpaper | Seeded stripes, diamond lattices, oval, ogee and leaf-like motifs blend with paper/fiber/weave substrates. Metric relief and roughness remain independent of printed pigment. Existing feature-wall material slots and CPU/GPU synthesis kernels are reused. |

Semantic classes include `exit_sign`, `fire_alarm`, `fire_detector`,
`fire_pull_station` and `string_lights`; speakers retain `speaker` and rugs retain
`floormat`. Taxonomy version 10 appends colors
without changing existing class colors. Construction seeds, dimensions and
transforms remain in each object record. `rug_supports` stores the rendered
floor-covering contours so support queries do not regenerate geometry.

Generator 412 adds `security_camera` and `wireless_access_point` to semantic
taxonomy 23. These are opaque static objects. They add no capture views, lights
or render targets. Both require a bearing plate on a slab or a continuous tile
face and clear room above the floor. Exposed rafters, suspended services,
recessed lights and air terminals are checked before installation.

Generator 413 extends semantic taxonomy 24 with `conference_camera` and
`microphone_array`. The manifest distinguishes table and ceiling arrays.
Conference camera transform, seed and mount identify the physical optical axis.
These objects use the ordinary static mesh batches. Only configured dataset
cameras create views. The acoustic faces use metric albedo, normal and
roughness maps with filtered distant mips for basket weave, twill, round
perforations and elongated slots.

Ceiling-suspended strands require backing at every canopy and reserve cable,
hanger and bulb volumes against architecture, ceiling services, fixtures,
furniture and people. Their empty interior volume remains navigable. Ceiling
supports currently require a locally level mounting patch; unsuitable sloped
patches reject the proposal. Manual controls avoid door/glazing/frame extents.

A room can contain one practical strand with up to four individually shadowed
bulbs. Exposed diffusers use point sources. Recessed lenses emit along their
housing axes. Source intensity follows diffuser area and linear luminance.
Static diffuse transport uses the same sources, and reflections retain the
emissive surfaces. Fine LED strands can carry up to 36 small emitters and
contribute through mesh emission in native diffuse GI. In scenes without an
irradiance volume, including on the web, miniature bulbs illuminate nearby
surfaces with short-range clustered point lights. Their radius of influence
is capped at 28 cm and clipped at the mounting wall or roof backing. These
small sources require no additional shadow-map passes.

Installation retries, rug count and service module counts are
bounded. Rejected installations are omitted rather than moved through glazing,
architecture or existing objects. A low-headroom room can legitimately have no
exit sign above its entry. These fixtures do not model powered audio, flashing
alarms or an emergency evacuation system.

Crowded rooms can reject whole-group rugs. A bounded alternative proposes a small
lounge rug with a supported coffee table or ottoman on adjacent clear floor; it
must preserve support and clearance of the existing furniture too. Rug sampling
does not guarantee a floor covering in every room.

Rolling/swiveling furniture uses the rug contact plane and rejects sweeps beyond
its support edge. ARDY navigation currently assumes a single architectural ground
plane: raised rugs are navigation barriers, and people placed on them retain
static poses. This avoids silently sinking motion clips through their pile.
