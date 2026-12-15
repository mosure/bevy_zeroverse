# Storage, wall access and courtyard joints

Generator 467 and capture-v508 change shelf contents, optional wall furniture
and the tessellation of courtyard paving. Retain the recorded generator
version for archived geometry. Regenerate captures when changing versions.

## What changed

- A shelf used to draw one use per compartment. Upright books were sized to
  60–94% of its clearance, subject to a 37 cm cap. A case now has preferences
  for books, files, display pieces, order and sharing. Each level can combine
  two groups. Printed editions may still match within a supported row.
  An open bay in a cabinet uses the same fitter behind its door track.
- An upright row draws jacket slots without replacement from the room’s
  eight existing book print recipes. Each matching set draws once. Plain
  bindings remain available. Each flat stack has its own draws. Separate
  rows may share books, and distinct recipes can still sample the same
  words.
- A document file has a folded cover, paper block and clamp. A spine may
  have a flush label or a recessed finger hole. The card and metal rim
  replace their area of the cover. Files share the books annotation.
- The supplemental wall sampler tried to leave 10–27 cm behind a case while
  ordinary furniture required 30 cm. Only marked wall units now have an
  8 cm minimum. Other furniture keeps its setback. One optional product
  gets up to four sites on usable wall lengths after the main activity
  is furnished. The space in front is 64 cm for shelving and 85 cm for
  cabinets. It participates in placement checks and stays out of image
  geometry. The case itself must clear openings. Wall decorations must
  remain visible above or beside it.
- A crossing in courtyard 467257 produced two nominally identical paving
  corners separated by about 5 nm. The interpolated border now uses the
  known parcel coordinate at the crossing. The regression checks the
  archived defect, slab coverage and an area difference below 0.00001 m².

## Reproducible checks

The library tests use the `human_motion` feature. Run the following filters
with `cargo test --locked -p bevy_zeroverse --features human_motion --lib`.

| Filter | Check |
|---|---|
| `sharing_and_trim_sizes_vary` | Same fixtures and physical shelves before and after, seeds 0–511 |
| `independent_books_do_not_repeat` | Distinct printed slots in a row, retained sets and print rate |
| `bookcase_contents_fit_real` | Occupied volumes, real mesh bounds, support and replay |
| `fitted_spines_have_a_recessed_grip` | First hit on solid, recessed and labeled spines across 320 files |
| `admitted_wall_storage_faces` | Backing, approaches, bounds and glazing in 96 rooms |
| `courtyard_corner_at_a_path_crossing` | Regression for the courtyard sliver |
| `courtyard_fields_partition` | Area, winding, access and overlaps across 96 courtyard seeds |

On the 3,945 compartments in the paired bookcase test, 2,939 were occupied
before and 2,970 after. The new sampler produced 533 mixed compartments and
1,275 files. Of 6,755 upright or leaning books, 1,780 were shorter than 55%
of the available height and 383 taller than 95%. None hit the old fixed
height or depth caps. Matched sets, both lean directions and unsorted rows
remained present. The test counts a horizontal stack as one placed item.

A separate comparison held the exact dimensions and product seeds of 180
cases and 22 open cabinets fixed. Across 1,412 compartments, changing the
print selection alone preserved the placement and edition records. Of
2,508 upright books, 1,921 were printed. The 459 rows with printed books
retained 456 matching copies beyond the first copy of each printed set.

In the larger 512-case fixture, counting a matching set once, there were
5,094 upright titles. Independent draws would have produced 775 within-row
print collisions. With sampling without replacement there were none,
and 3,864 titles were printed, including 503 matching sets. Across the
264-room panel, the print change alone added 87 mesh batches and 436
triangles.

The wall test cycles six layouts at density 0.7 with no people or cameras,
seeds 467000–467095. Fourteen cabinets and four bookcases were admitted.
All had different dimensions at centimetre precision. Twelve had more
than 0.02 radians of yaw relative to their wall. These rates describe this
panel only.

## Mixed rooms and placement

The paired local survey used generator 466 as the control. For seed
`467000 + i`, indices 0–131 used Mixed and 132–263 cycled through the
33 explicit profiles four times. Density was [0.32, 0.65, 0.90] indexed by
`(i + i / 33) % 3` with integer division. Human density was [0, 0.25, 0.6,
0.85] indexed by `i % 4`. Every fourth room requested three cameras.
The survey checked layout, human envelopes, assembled geometry, and the
individual object meshes.

| Outcome | 466 | 467 |
|---|---:|---:|
| Rooms passing | 264 | 264 |
| People | 1,061 | 1,062 |
| Cameras | 198 | 198 |
| Object meshes | 18,302 | 18,362 |
| Main-room cabinets | 15 | 26 |
| Main-room bookcases | 100 | 105 |
| Mesh batches | 140,513 | 140,896 |
| Triangles | 157,253,656 | 157,401,166 |
| Degenerate triangles | 1 | 0 |

Only the 16 rooms with new wall storage changed object placement. Ten
layouts received units, including conference rooms, offices and workshops.
Rebuilding those 16 rooms and three controls with a different camera count
reproduced their objects and people exactly. New furniture can affect
subsequent furnishing, occupancy, visibility and camera decisions compared
with an old version. This test establishes camera independence within 467.

At unchanged object identity, pose and size, rebuilding 314 cabinets and
bookcases with their old generator version reproduced every baseline hash.
The hash included part keys, indices, positions, normals and UVs.
The legacy check excludes changed placements.

## Construction cost

Each unit reuses its placement vector across compartments. The vertical
contact solver and flat stack weights use bounded stack storage. Book covers
and page blocks reserve the initial batch across positions, normals, UVs and
indices. The first face normal is reused where winding already matches.

Using the system allocator with counters around object construction on
96 fixtures per category (seeds 467000–467095) gave the following results.
Requested bytes include reallocations and do not measure peak residency.

| Category | Allocation and reallocation calls, 466 | Calls, 467 | Change in requested bytes |
|---|---:|---:|---:|
| Bookcase | 83,400 | 48,394 | −19.5% |
| Cabinet | 14,642 | 11,759 | −5.7% |
| Locker | 61,707 | 43,543 | −3.8% |
| Library stack | 83,710 | 61,034 | −5.5% |

Stock and triangle counts changed for the first two categories. The last
two retain the same triangles. Repeated timings for individual categories
varied on the shared host.

## Optical checks

The native library tests below use the headless sampler and fixed inspection
cameras. With the same Cargo command as above, append the test filter and
`-- --ignored --nocapture --test-threads=1`. Set the environment variable to
a PNG path to save each RGB gallery. The first three rooms use three
512 × 384 views with 2× SSAA. The last uses two 512 × 400 views.

| Seed | Test filter | Optional gallery | Matched interior pixels | Largest p95 (mm) |
|---|---|---|---:|---:|
| 467024 | `a_shared_shelf_and_bound_files` | `ZV_COWORKING_FILES` | 17,847 | 0.001550 |
| 467075 | `an_open_cabinet_and_mixed_shelf` | `ZV_OPEN_CABINET` | 19,152 | 0.002146 |
| 467234 | `a_wall_case_in_an_occupied_training_room` | `ZV_TRAINING_STORAGE` | 19,117 | 0.002742 |
| 4400024 | `both_aisles_see_their_own_adjusted_decks` | `ZV_LIBRARY_SHELVES_GALLERY` | 6,824 | 0.000954 |

The software Vulkan runs compared unprojected depth against the nearest
triangle of the requested class on a five-pixel grid. Each retained point
had a matching semantic label at its four immediate neighbors and finite
RGB. This gives 62,940 interior samples across 22 view/class pairs.
The percentiles exclude object edges. A separate file-only test in the
coworking room agreed within 0.1 mm on 6,430 of 6,431 rays. Books share
the same label and can occlude the file-only reference.

The cold 19-person training room took 92.15 s to load in the single-core
software fixture. The other three took 6.94–28.52 s. These checks include
cold lighting preparation with the core crate unoptimized. They qualify
appearance and alignment only. Release GPU performance, temporal stability
and training throughput need separate measurements.

## CPU timing and limits

A local comparison ran 466, 467, 467 and 466 on one low-priority core.
Each arm used the same 264 rooms and seed order. The clock measured process
CPU time inside `IndoorManifest::generate_with_humans` and then each
`objects::build_manifest_object` separately. Validation, hashes, scene
assembly, lighting and drawing are outside both intervals. Counts and
object hashes matched the full survey for the corresponding version.

The table first averages the two measurements for each seed and version.
Values are milliseconds of CPU time per room.

| Work | 466 median | 467 median | 466 p95 | 467 p95 |
|---|---:|---:|---:|---:|
| Layout including people and cameras | 34.02 | 31.15 | 315.56 | 265.72 |
| Object mesh construction | 29.72 | 27.97 | 91.71 | 84.78 |
| Combined | 73.59 | 67.00 | 378.55 | 337.30 |

The combined panel took 32.54 versus 30.45 CPU seconds (−6.4%).
Individual totals were 34.76, 31.26, 29.63 and 30.32 seconds in run
order. The shared host was also running software captures during part of
the comparison. The spread between controls exceeds the pooled difference.
Treat this as a regression check on an unoptimized core build.

The slowest paired room was Conference 467072 (951 → 1,117 ms combined).
Studio 467240 also rose from 190 to 267 ms. Neither received a new wall unit.
After software rendering and compiler jobs finished, repeating those
inputs in reverse order (467, 466, 466, 467) gave 809–824 versus 914–1,094 ms
for Conference and 204–251 versus 189–262 ms for Studio, respectively.
All repeats reproduced each version's placement records and object mesh
hashes. The direction of the timing difference varied between runs.
