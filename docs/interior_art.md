# Artwork and living walls

Generator 498 uses the furniture and the usable wall area when deciding
what to install. A sofa, a group of chairs or an exhibition stand can make
a larger work more likely. Existing foliage, glazing and ball sports affect
the chance of a living wall. Each room has a seeded preference for art.
The quietest quarter is less likely to add extra installations on spare
walls and dividers. This taper applies to art only. A planted divider
remains possible even in rooms with little demand for pictures.
The pieces, mounting positions and other wall equipment use separate
seeded streams.

## Where to look

* A free interval on the perimeter can hold a single print, a group,
  a folded relief, roundels, woven fabric or a planted installation.
  The fit accounts for openings, oblique walls, services and furniture.
  A small print hanging alone can grow to fit its surroundings. A narrow
  pier can hold a taller portrait when the sides have enough clearance.
  Sizing preserves the centre, aspect ratio and frame depth. A second
  picture on the same face keeps its grouping intact. Both attempts reuse
  the existing mount, so a failed fit leaves the original picture in place.
* Solid sections of an interior partition can hold a work on either face.
  Glass, room signs, door reveals, rail clearances and adjacent walls
  constrain the available rectangle. A coloured lower panel below a window
  uses the existing opaque geometry.
* A small standing picture or sculpture can use an actual ledge or furniture
  top. The manifest records the support. Table clutter controls still apply.
  Conversation tables favour lower, wider sculptures. A folded slab changes
  profile as it rises. Tilted metal discs share a central mast and each has
  space to clear the next disc.
* A gallery can feature prints, sculpture or a mixture. A showroom can
  mix printed displays with products. Some exhibition panels face along
  the path, others across it. Each side gets its own layout, from a single
  large work to a group of smaller pinups. A central pedestal sits beneath
  the board so that the post leaves the rear prints clear.
* The five living wall systems share the same growing media and installation
  geometry indoors and in courtyards. The planting can form a set of tiers,
  a cascade, separate vessels, a planted tapestry or a climbing screen.

## Images and annotations

Separate prints compete for 120 image slots per room. Exhibition displays
reserve slots for both sides. The pictures carry the `picture` label and
the support and backing carry `room_divider`. Large pictures get priority
over smaller ones when a plate would be repeated. Search is bounded, so this does not promise
uniqueness in arbitrarily dense scenes. Split canvases use one continuous
image. New subjects include lakes, waterfronts, botanical studies, birds,
portraits, street plans, contours, flowing ribbons and geometric friezes.
Shorebirds can cross open water, marsh channels and rocky headlands.
The test for repetition compares low-resolution prints after removing
differences in mean brightness and contrast.
Some painted editions carry visible brush marks. A print uses the
proportions of the aperture inside its frame.

A mural changes the material and image coordinates on an existing plaster
face. The artwork follows the wall around openings. It has no separate
object ID or front surface. To measure its projected area, intersect the
calibrated depth samples with the painted wall and restrict the result to
its plaster area. Counting picture pixels alone misses murals. The same
512-pixel mural atlas covers long walls in halls, gyms and open-plan
spaces. Spans of 15.8 to 40 metres use broad bands and blocks of colour
that stay legible at this scale.

| Coverage field | Meaning |
| --- | --- |
| `art_location` | Perimeter, partition, adjacent room or furniture support |
| `art_medium` | Paper, canvas, relief, roundels or woven fabric |
| `art_subject`, `art_broken_color` | Subject and use of broken brush colour on a print |
| `art_print_aspect` | Width over height of the image aperture |
| `wall_mural_subject`, `wall_mural_width_m`, `wall_mural_height_m` | Subject and full extent before clipping to the plaster |
| `wall_gardens`, `wall_garden`, `wall_garden_mount` | Count per room including zero, system and mounting location |

## Checks

Use the same seeds, density and camera policy for population comparisons.
Count distinct printed plates separately from panels and compare installed
areas as well as counts. For image comparisons, hold both intrinsics and
world transforms fixed. Pair a targeted view of each installation with
ordinary room views, since selecting a subject changes its apparent frequency.

```sh
cargo test --lib layout::indoor_features:: -- --nocapture
cargo test --lib materials::art:: -- --nocapture
cargo test --lib objects::presentation::artwork:: -- --nocapture
cargo test --lib objects::public::signage::exhibit:: -- --nocapture
cargo test --lib objects::public::sculpture:: -- --nocapture
cargo test --lib layout::indoor_features::optical:: -- --ignored --test-threads=1 --nocapture
```

The last command uses the renderer. It checks colour, metric depth and
semantic labels from two positions. Additional [plant checks](courtyard_quality.md#check-the-planting)
test the geometry and grounding of the stems.
