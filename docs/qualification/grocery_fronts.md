# Grocery shelving and shopper access

Generator 481 stocks both sides of an ambient shelf only where shoppers can
reach both faces. It checks the rear approach against the finished layout,
floor and overhead clearance. Otherwise a closed back and deeper front shelves
replace the unusable side. The wrap on a can presents its main design to the
aisle. Chilled cases and the placement of other furniture are independent of
this decision.

## Seeded comparison

Generate grocery stores 486000 through 486255 with zero cameras. Cycle
density through 0.20, 0.45, 0.72 and 1.0, and cycle attendance through
0, 0.20 and 0.70 every four rooms. Check every layout and check full geometry
when the index modulo four is one. Compare 480 with 481 at equal
settings. The 978 ambient racks in 249 of the stores kept their transforms,
item seeds and dimensions. Serialized room records matched after accounting
for the generator version and the single-sided marker.

| Observation | Before | After |
| --- | ---: | ---: |
| Single-sided racks | 0 | 496 |
| Products behind the 245 racks with directly blocked or out-of-zone rear approaches | 8,669 | 0 |
| Total shelf products | 69,836 | 53,256 |
| Vertices across the racks | 11,777,298 | 9,018,150 |
| Material and semantic parts | 6,763 | 6,763 |

The remaining 482 open islands matched their original stock and vertex
positions. The 23.4% vertex saving is specific to these fixtures.

## Optical check

The native test `shoppers_see_stock_and_the_service_side_occludes_it`
captures aligned RGB, semantic labels and depth in room 486001. A shopper
and an oblique camera see merchandise. A camera at the rear sees the solid
back. At 512 × 320 with 2× supersampling the 99th-percentile depth residual
against the fixture mesh was under 0.002 mm for the checked surfaces.
An additional three-view capture in 486002 also showed zero food or drink
pixels on the back. Both checks used Portable settings and software Vulkan.

## Shelf prices

Generator 483 adds shelf-edge tickets to a seeded subset of stores. A run
of adjacent copies shares one ticket and the same product lot has the same
price on either side. Printed and electronic layouts use a common mipmapped
sheet per shop. Each ticket is a quad. The shelf lip sits 3 mm behind the
ticket, keeping both inside the original footprint.

Across the same 256 rooms, 212 stores had tickets on 823 racks. The 14,000
tickets added 56,000 vertices, bringing the total to 9,074,150. Each marked
rack added one part. Every rack retained its stock and all room records
matched after normalizing the generator version. The 155 unmarked racks
retained their geometry.

The same optical test aims at an open island from both aisles and at an
angle. It checks resolved ink contrast and intersects the interior of the
ticket quads separately from the shelf. The three views gave 152, 144 and
47 depth samples, each with a 95th-percentile error below 0.001 mm.

The ignored test `measure_furnished_price_cards` prepares the same eight
stocked rooms with and without the labels. Each version has a warm-up,
then four timed passes in alternating order. Median CPU preparation time
for eight rooms was 34.83 s before and 34.76 s after on two low-priority
cores, with the local crate unoptimized. The variation between passes was
larger than this difference. The test prepares actual scene and material
assets and records one additional image per store. It excludes GPU work.
