# Personal belongings and hanging clothes

Generator 470 changes the geometry of closed bags, loaded coat racks and
hanging merchandise. Rebuild older objects with the generator version stored
in their room manifest. Use capture-v511 for new image caches.

## What changed

Closed luggage used an analytic approximation for hardware and pocket
attachments on a polygonal shell. The approximation differed most at the
shoulders and the corners. Some backpack handles rose only a few millimetres
above the top. The new cut reserves a clear grip, including the outside of
the strap, and fits the proportions of each style to the available volume.
The geometry shares stations between the body, insert, trim and closures.
The insert replaces its body faces. It can have a shallow slip pocket,
a gusset, a divided front or a curved flap. Webbing and fabric draw from
existing dye slots. Open lined totes still use their own draped handles.

Hanging shirts, dresses, jackets and overcoats can vary their neckline,
chest, waist, hem and sleeve cut within the wire and bay clearances. Each
personal hanger gets its own cut. Graded copies of a retail line share one
pattern and one tessellation. The shell, lining, edge turns and fasteners
reuse the same cloth samples. Lapels and welt pockets follow the triangles
of the torso.

A coat stand with a clear post can hold a knit cap, a bucket hat or a felt
hat. The opening clears the hooks and the crown rests over the post. A
contrast band owns its strip of the mesh. Headwear and garments on the rack
share the rack instance and use the clothes semantic label. This change
covers loose and displayed items. It leaves worn outfits, hairstyles, body
motion and room placement policy alone.

## Reproduction

Use the existing object audit to compare versions. For object seeds 0–639,
build the same bag fixture (0.34 × 0.34 × 0.20 m) twice through
`objects::build_manifest_object`, setting the manifest generator to 469
and 470. Group by `bags::parameters(o).style`. Retain the open totes.
For each bag compute the smallest `audit::distance` to any other bag in
its style using `audit::descriptor`. Each descriptor records first surfaces
from six directions at 24 × 24 pixels. For a second test rescale each
assembled bag independently, subtracting its actual minimum and dividing
by its actual span on each axis. Recenter X and Z at zero, leave Y based
at zero, and use a unit envelope. A different finish or overall dimension
alone cannot earn credit in this second comparison.

The population check uses seeds 467000–467263. For index `i = seed - 467000`,
use Mixed for the first half and cycle through the 33 explicit profiles for
the second half. Index the densities `[0.32, 0.65, 0.90]` by
`(i + i / 33) % 3` with integer division. Index human density
`[0, 0.25, 0.60, 0.85]` by `i % 4`. Use three cameras at every fourth
index starting at zero and zero cameras elsewhere. Validate the layout,
people and geometry of every room. This deliberately stratified panel
measures fixture coverage. It is not a frequency estimate for a particular
training run.

The focused tests cover 512 bags at generated sizes, including 434 closed
bodies. Every edge in the body and insert has one incident triangle in each
direction. The test also checks grip clearance, the attachment points,
the triangle budget and that changing the dye seed preserves positions.
Among 512 separately generated racks, 228 had a center post. Of these,
39 held knit caps, 24 bucket hats and 13 felt hats. The other 152 were
uncovered. Rays from inside the opening check crown contact. The garment
tests exercise the actual hook and hanger locations, sewn edges, footprints,
size grades and independent sleeve finishes.

## Surface variation

Each number below is the median distance to the nearest other bag of
the same style. The two rightmost columns remove differences in the
finished bag's dimensions as well as any difference in dye. Each of the
640 fixtures passed the geometry audit. The scores describe synthetic
shapes only. They cannot establish a downstream accuracy gain.

| Style | Count | Fixed envelope 469 | Fixed envelope 470 | Rescaled 469 | Rescaled 470 |
|---|---:|---:|---:|---:|---:|
| Backpack | 104 | 0.031276 | 0.075711 | 0.021815 | 0.058771 |
| Briefcase | 129 | 0.020094 | 0.050687 | 0.007941 | 0.023185 |
| Duffel | 135 | 0.031702 | 0.078536 | 0.011446 | 0.052150 |
| Satchel | 147 | 0.030617 | 0.061718 | 0.012083 | 0.033540 |
| Tote | 125 | 0.104554 | 0.109180 | 0.085188 | 0.087631 |

The original tote already varied in construction. Of the 125 tote seeds,
100 used the unchanged open design. The other 25 received a closed cut.

## Room fixtures

The 264 rooms contained 108 candidate objects in 61 rooms. Of 62 bags,
39 were beside seats, 16 elsewhere on the floor and seven on furniture.
The panel contained 26 coat racks including 14 stands, six with hats.
The racks carried four jackets, five overcoats and 26 scarves.
Of 20 clothing displays, 14 used rails. Those rails held 30 collections
and 89 hanging pieces including 13 dresses. The other displays used
unchanged folded stock.

All 264 rooms passed layout, human and mesh checks, covering 1,062 people
and 198 camera placements. Of 18,362 object meshes, only 53 bags, 11 coat
racks and 14 apparel displays changed. Neither version produced a degenerate
triangle. The largest excess over a declared object envelope stayed at
1.00 mm. Room layouts, placement fields and rejection counts matched the
control. Replaying 19 rooms with a different camera count preserved all
object and person records.

All 108 fixtures rebuilt with the archived generator 469 matched the
original mesh hashes, including batch keys, index order, positions, normals
and texture coordinates. This comparison caught a change to the order of
the garment edge triangles during development. The final implementation
keeps the original order.

### Optical checks

These are deliberate inspection views of actual placements. The lens is
aimed at the fixture after loading the room. They do not measure how often
a randomly drawn camera would see the object.

```sh
cargo test --locked -p bevy_zeroverse --features human_motion --lib \
  ::fitting_tests::optical::personal_ -- --ignored --test-threads=1 --nocapture
```

Each environment variable below accepts a PNG path. The native software
Vulkan runs used lossless RGB, semantics and linear depth at 512 × 352,
2× SSAA and no sensor artifacts. Each view must have over 100 comparison
rays and 95th percentile error below 1 mm. Rays use a five-pixel stride
and require a matching semantic class in the four adjacent pixels. Only
faces carrying the clothes label are compared for the display and rack checks. The peg
stand view frames the post and crown. The table records the original run.
[Generator 564](fitted_products_and_camera_admission.md#inspection-views-at-generator-564)
uses coworking room 466239 for the backpack and satchel.

| Room seed | Target | Output variable | Matched pixels | 95th percentile depth error in mm |
|---|---|---|---:|---:|
| 467052 | Backpack | `ZV_LUGGAGE` | 3,032 | 0.00045 |
| 467052 | Satchel | `ZV_LUGGAGE` | 1,621 | 0.00048 |
| 467112 | Bucket hat | `ZV_HAT` | 700 | 0.00060 |
| 467076 | Hanging coats | `ZV_COATS` | 1,472 | 0.00060 |
| 467188 | Shop display 2 | `ZV_SHOP` | 766 | 0.00167 |
| 467188 | Shop display 6 | `ZV_SHOP` | 1,154 | 0.00191 |

### Construction costs

A separate driver reconstructed the 108 fixture sizes, object seeds,
support indices and variants. The driver uses the fixture defaults for
other fields. Allocation counts include reallocations. The byte figure
adds requested sizes and is not a peak memory measurement. A counting
allocator surrounded only the object build loop. Four groups ran in the
order 469, 470, 470, 469. Each invocation discarded one pass and timed six
more. The table shows median process CPU time across the 48 warm passes per
version. Each pass builds every object in the row. The last row uses the
median of the sums across the three groups. The core used optimization
level zero and the driver level one.

| Objects | CPU ms 469 | CPU ms 470 | Allocations 469 | Allocations 470 | Triangles 469 | Triangles 470 |
|---|---:|---:|---:|---:|---:|---:|
| 62 bags | 21.66 | 7.17 | 3,582 | 2,265 | 94,344 | 52,326 |
| 26 racks | 15.95 | 16.37 | 2,609 | 2,441 | 95,672 | 97,000 |
| 20 displays | 21.27 | 20.58 | 4,675 | 3,559 | 167,086 | 167,086 |
| All 108 | 60.24 | 45.20 | 10,866 | 8,265 | 357,102 | 316,412 |

Requested heap bytes fell from 40,882,657 to 31,764,494. The extra hats
increased rack batches from 91 to 101. Bag batches fell from 197 to 185.
The 112 display batches stayed unchanged.
On the actual room instances, which also contain room-assigned finishes,
the three categories used 403 batches before and 383 after the change.
The allocation probe isolates object construction. These times exclude
room layout, material baking, GPU rendering and the training optimizer.

### Whole rooms

The [66-room timing protocol](wall_lights_and_caps.md#room-timing-and-control-checks)
used seeds 467000–467065 with the density and camera rules above. The first
33 requested Mixed and the next 33 each requested a different profile.
Both executables shared one low-priority CPU. Two pairs ran with
launch order reversed. The table averages the two totals per version.
All 4,452 placements matched. Repeated builds on a given version had
identical mesh hashes. The larger room validation also shared the host.

| CPU work | 469 ms | 470 ms |
|---|---:|---:|
| 19 bags | 8.92 | 3.52 |
| 13 clothing fixtures | 12.24 | 11.67 |
| All object meshes | 2,188.43 | 2,138.20 |
| Room layout, people and cameras | 4,875.35 | 4,923.83 |
| Layout and object meshes | 7,063.79 | 7,062.04 |

Total room CPU time was essentially unchanged. The direction of the
difference reversed between pairs. This test cannot establish an effect on
release throughput, hardware GPU time or training speed.
