# Courtyard checks

A courtyard with different paint or slightly wider chairs can still offer
the same reconstruction task. Two checks separate changes in layout from
changes in surface finish.

## Compare the installed plans

Run `cargo test --lib audit_courtyard_repetition -- --ignored --nocapture`.
The first group uses courtyard seeds 0–511 at furnishing density 0.65.
The second group uses 3000–3511 and cycles through 0, 0.06, 0.36, 0.65,
0.98 and 1. Both use human density 0.45. The audit compares all 130,816
unordered pairs in each group before camera placement.

* Two shells match when they have the same number of exposed terrace edges,
  the same choice of decking versus paving and the same ground inset material
  or both lack an inset.
* Two furnished plans match when they agree on the presence of chairs,
  benches, tables and sculpture. Low tables count as tables. The comparison
  ignores people, neighbouring rooms, exact counts, position, size and colour.
* The continuous check scales each floor to a unit square and measures the
  area covered by a roof slab on just one of the two plans. It uses the slab
  opening before local shade from slats, a sail or tree foliage.

| Measured across pairs | Earlier layout, 497 | 498 | 498, varying density |
| --- | ---: | ---: | ---: |
| Same shell | 20.44% | 3.78% | 4.15% |
| Same furnishings | 50.38% | 18.85% | 15.25% |
| Both match | 10.24% | 0.68% | 0.67% |
| Mean change in covered area | 18.89% | 26.55% | 26.18% |

The first two columns use the same seeds and density. The control was
generated with the earlier implementation. Changing a version number on
a finished scene cannot regenerate that control. These are measures of
spatial variety. They do not measure downstream model accuracy.

## Check the planting

Run `cargo test --lib plants::landscape::crown::tests -- --nocapture`.
Two elevations measure the gaps between branches and how far the foliage
extends toward the crown. The terminal test samples 192 trees, checks the
ground and sky clearances and verifies that every flower meets a shoot.
For a second check, run
`cargo test --lib real_window_plant_pixels -- --ignored --nocapture`.
It compares depth from the optical cameras with rays intersecting the same
triangles through a real window and from a nearer position in the garden.

For mounted gardens, run
`cargo test --lib plants::bed::understory::wall:: -- --nocapture`.
The front elevation test fixes the mounting envelope at 2.73 × 1.56 × 0.346
metres. It projects each triangle onto a 72 × 40 grid and measures the area
occupied in only one of two projections divided by the area of their union.
The comparison ignores finish, wall orientation and camera placement.
Other tests trace the roots back to the actual growing medium and check
support, winding and clearance against the camera placement bounds.

The optical test
`cargo test --lib living_gardens_have_matching_metric_depth -- --ignored --nocapture`
checks two calibrated views per installation against direct intersections
with the planter and foliage triangles. Only plant pixels reconstructed
inside the mounted garden are eligible for this check.

The same planting systems also fit indoor walls. See the
[installation and print checks](interior_art.md) for what can share
a wall and how to audit the result without conditioning on room type.

## Compare patio furniture

Run `cargo test --lib patio::cafe::tests -- --nocapture`. One test measures
the area of the top faces, checks pole and service clearances, and compares
the mesh cost of 256 matched café sets. Another fixes seat width, seat
height and back height before varying the construction. It counts visible
material in the central portion of the backrest in a front projection.
The 10th and 90th percentiles of that coverage are 38% and 91%. This test
uses flat shading to exclude differences in paint and lighting.

## Inspect the views

Run the native capture tests serially on a Vulkan device.

```sh
cargo test --lib architecture::outdoors::patio::optical:: -- --ignored --test-threads=1 --nocapture
```

* Compare the inlay and distant paving against metric depth and sky labels,
  especially at grazing angles. The finite sky proxy should stay behind
  the ground.
* Check that viewpoints on both sides of a post or a shade see the
  expected support and open gaps. Seated and standing observers should see
  different parts of the street through the same parapet.
* For a patio seen through a window, check the depth and label of the
  installed table in two views. The test chooses clear panes and a camera
  position behind the glass. The production sampler remains independent
  of that diagnostic choice.
* The dynamic fixture uses a four-second clip with two camera models.
  It seeks directly to the middle exposure, checks that seated poses
  move and projects visible person pixels forward with optical flow.

Run `cargo test --lib audit_courtyard_motion_and_seat_contacts -- --ignored --nocapture`
to check the fitted motions after clearance tests. The audit measures
head turns and wrist movement relative to each seat, including the people
who were too close to other objects for a full arm gesture.

For the controls and measurements available to dataset clients, see
[Courtyards and terraces](procedural_public_spaces.md#courtyards-and-terraces).
