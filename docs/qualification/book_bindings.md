# Bound books on shelves and carts

Generator 476 changes the binding and spine artwork. Use capture-v517 for
images generated with this revision. The room still draws from eight printed
book jackets. Copies in a set keep a common design, and unrelated titles on
a bookcase shelf still draw without replacement.

## Geometry and print

The old shelf book had a wrapped shell and a separate closed page block.
The block was 0.2 mm narrower than the available opening. Oblique views could
see into the gap between the covers and the pages. A printed book used
72 triangles, including hidden surfaces.

Paperbacks now have a flush cut. Hardcovers retain the projecting boards and
a recessed page block. The visible page edges, board lips and shoulder caps
meet at identical positions. On plain bindings a letter replaces part of the
spine face. The code shares the edges of the letter with its backing even
across material boundaries. A printed book takes 36, 52 or 60 triangles,
depending on the cut. An inlaid letter adds 56 to a plain binding.

The lighter mesh used for library aisles and return carts stays at 20 triangles
per volume. The width and depth of the shoulder vary by edition. Both meshes
map the spine artwork in proportion to distance around the shoulder, with
fixed folds at the back and front of the jacket.

Previously every book title read top to bottom and every jacket had a stripe
at the same height. Among 512 print seeds, 113 now read bottom to top and 157
use two lines. The title can stand alone or be paired with a double rule,
roundel, band or framed panel. In the first 64 prints the same 20 pixels at
row 228 carried the accent color together in 7 cases, down from 64. All pixels
outside the spine matched the previous artwork. Notebook covers retain the
original layout. The pigment and spot varnish continue to share a chart.

## Checks

The binding tests exercise 128 editions in three poses and sizes, both with
and without a printed jacket. They check paired edges with opposite winding,
the Euler characteristic, outward normals and nonzero texture area. The
library test includes sequential edition identifiers and checks the length
of the mapped shoulder on both sides. The cart test compares parked and
articulated geometry separately for the introductory and current versions.

The [264-room survey](bottle_profiles.md) includes 185 bookcases and 153
cabinets. Their inventory records matched across versions. The records
include 2,611 upright books, 987 of them leaning, and 232 horizontal piles.

Among printed volumes from sequential edition IDs 0–255, shoulder width
occupied 39 distinct bins and crown depth occupied 33. Each bin is one
percent of half the book thickness. Previously these measurements always
fell in the 30% and 23% bins respectively.

## Cost

Count triangles tagged `books` in the assemblies of shelves that use the
fitted binding. The tag also covers bound files, which kept their geometry.

| Host | Objects | Generator 475 | Generator 476 |
| --- | ---: | ---: | ---: |
| Bookcase | 185 | 289,776 | 226,740 |
| Cabinet | 153 | 18,128 | 14,056 |
| Locker | 50 | 4,932 | 3,752 |
| Total | 388 | 312,836 | 244,548 |

The 21.8% reduction applies to that part of those objects. Across the
entire survey the change saves 68,288 triangles out of 155.69 million
(0.044%). The 13 library stacks, return cart and 79 loose book stacks
retain their original triangle counts. Matching volumes can still repeat
the same title. There is no new material slot or texture per copy.

## Replay and camera checks

The full survey produced 18,362 objects, 1,062 people and 198 cameras.
All rooms passed layout, human and geometry validation. There were no
degenerate triangles. Both generators produced 140,669 material batches.
Size, pose, variant and support assignments matched. Meshes changed in
175 bookcases, 21 cabinets, nine lockers, 13 library stacks and one cart.
Rebuilding all 541 objects in the affected families, including loose
book stacks and all 61 carts, at generator 475 reproduced the old hashes of
material keys, indices, positions, normals and UVs. In 19 rooms regenerated
with a different camera count the people and object records matched exactly.

The native test
`printed_spines_align_with_exported_depth_from_opposite_angles` captures
room 467026 at 512 × 384 with 2× supersampling. Set `ZV_PRINTED_SPINES`
to an output PNG path to save the two views. On software Vulkan the two
views gave 3,020 and 2,622 interior book samples. The 95th percentile
absolute difference between unprojected depth and the nearest mesh hit
was below 0.0012 mm in each. Of those samples, 2,332 and 1,781 also matched
the printed jacket alone to within 0.1 mm. This separate count excludes
the other faces sharing the book label, including pages and plain covers.

Room 4400024 checks both sides of a freestanding library stack. The 95th
percentile depth error was below 0.001 mm on each side for the shelves and
the horizontal folios. Room 8163 checks a return cart from two angles.
All 430 sampled cart rays and 65 book rays agreed on class and depth within
that fixture's 12 mm tolerance. Set `ZV_LIBRARY_SHELVES_GALLERY` and
`LIBRARY_CART_CAPTURE` to save the respective galleries when running
`both_aisles_see_their_own_adjusted_decks_and_flat_books_at_the_exported_depth`
and `library_return_cart_color_semantics_and_metric_depth_agree`.

## CPU assembly comparison

The microbenchmark used the 480 bookcases, cabinets, lockers, library stacks
and loose stacks above. One development binary rebuilt the same installed
objects with the two manifest versions. It reversed the order every five
objects and each round. Timings use process CPU time on one pinned core with
`bevy_zeroverse` at optimization level zero. Discard one warmup and take the
median of 12 paired percentage changes. Each result was faster in 11 of the
12 comparisons.

| Objects | Median CPU time, 475 | Median CPU time, 476 | Median paired change |
| --- | ---: | ---: | ---: |
| 185 bookcases | 375.45 ms | 334.86 ms | −11.35% |
| All 480 fixtures | 621.64 ms | 577.62 ms | −7.25% |

Across the 480 fixtures, allocation and reallocation calls fell from 143,474
to 140,082 and cumulative requested bytes fell from 290,876,439 to
277,399,333. Material batches stayed at 7,359. The timings exclude room
layout, texture generation and rendering. They do not measure end-to-end
training throughput or release-build performance.
