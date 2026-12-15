# Wall placement and content sampling qualification

This audit addresses accidental cross-category predictors in masked-image and
cross-view reconstruction data. Seeded replay remains deterministic: all views
of a scene must share the same geometry and content. Replacing deterministic
seeds with wall-clock randomness would damage replay without demonstrating
better training data.

## Findings and sampling contract

The supplied seed, **1000000010**, resolves to a Library under Mixed at density
0.65. In the recorded released source, two small pictures and a fire alarm share
a chamfered wall. Their instance seeds are different; there is no explicit rule
placing a fire alarm next to a picture or selecting picture content from an
alarm. A single room cannot establish a population-level association.

The source review nevertheless found removable coupling:

| Decision | Current contract |
| --- | --- |
| Ordinary surface dressing | Separate from the existing architecture/furniture cursor; dressing is keyed by support seed rather than a shared cursor across all tables. The main furniture sampler is retained. |
| Public-program supported contents | Support-local streams; retries on one counter do not advance the next counter's proposals. |
| Standalone art, displays, boards and clocks | Independent category counts, preserving each former marginal distribution. They no longer consume one shared category budget. |
| Wall-equipment proposals, pendant proposals and wall groups | Separate count/proposal streams. Rejection draws for one proposal do not shift the next proposal. |
| Alarms, speakers, exit signs, detectors, string lights and electrical fittings | Separate domains. A difficult exit-sign placement cannot shift the alarm/speaker random choices. Speaker products can still form a matched installation. |
| Wall admission order | Twelve installation passes have a seedable permutation. Artwork is neither always first nor always after safety/electrical fittings. Functional furniture, projector/screen pairs and ceiling reservations precede these passes. |
| Electrical/service/person clearance | Both admission directions reserve 25 mm. Late sockets and human poses cannot invalidate an earlier fixture by using a smaller broad-phase margin. The lecture-hall seed 62 regression includes the previously missed 22 mm human/speaker gap. |
| Low-ceiling alarm/speaker height | Sample the feasible interval, accounting for the actual floor/ceiling and product height. Do not clamp many samples onto an identical roof-relative height. |
| Power-strip standard | Sample once per room, independent of consecutive-seed modulo. Realistic within-room coordination is retained. |
| Displayed documents | Object identity selects the content slot; furniture-finish identity does not. Desktop, phone, television, whiteboard, artwork and printed paper use separate content namespaces. |
| Rendering and content metadata | Baking, construction labels, metrics, capacity descriptors and the furniture review example use the same surface-aware content key. |

`layout/sampling.rs` owns explicitly numbered random domains. Counts and
per-proposal child keys use distinct streams. Child keys are addressed directly
by ordinal, so retry consumption, early exits and instance numbering cannot
shift later proposal keys. All retry budgets remain finite. This is
counterfactual isolation, not a claim of mathematically independent unlimited
entropy: scene generation is still a finite seeded program.

Admission still depends on actual geometry. A window takes wall area away from
pictures; a gallery can have coordinated frames; worktop outlets follow
worktops; exit signs and pull stations follow doors. Collision exclusion can
produce accepted-placement correlations even with independent proposals. These
physical relationships are retained. In archived rectangular manifests, the
three exterior attachment walls remain distinct from the internal +Z partition;
current polygonal envelopes use their actual wall set.

## Wall power from generator 450

The earlier sampler gave a short return the same chance as a long wall and
could select the same worktop many times. Low outlets now follow the usable
perimeter after corner allowances and low openings. Each room samples a
spacing, a starting offset and a range of local deviations. Tall skirting can
lift the whole run. Plates still use the local floor and the room's socket
standard, with variable case sizes, finishes and gang counts.

Worktop service uses a separate random stream. The width and orientation of
each support determine the available stations. A working surface or powered
equipment increases the chance of service. Up to four locations compete for
one plate within a station. Only admitted plates consume clearance. The room
budget remains 32 plates including switches. Existing route checks still
require a free plug position, compatible ports and a clear cable path.

The comparison used seeds 450000–450319 at density 0.65 and human density
0.2. The first 192 used Mixed. The rest cycled through OpenOffice, Conference,
Kitchen, Kitchenette, Cafe, LectureHall, Hallway and Coworking. Short segments
under 1.6 m accounted for 9.8% of total exterior wall length before allowances.

| Across 320 rooms | Generator 449 | Generator 450 |
| --- | ---: | ---: |
| Plates on short segments, share of all wall outlets | 31.8% | 8.0% |
| Rooms with three or more outlet plates in a metre on one wall | 110 | 0 |
| Median wall outlet plates per room | 8 | 8 |
| Rooms with outlets above 0.70 m | 62 | 55 |
| Rooms with no wall outlets | 19 | 8 |
| Rooms with at least one routed wall connection | 79 | 92 |
| Cables reaching a wall outlet | 125 | 186 |

The spacing count projects onto the wall axis across all elevations. For
ongoing checks, the metrics export records `wall_outlet_plates` and
`wall_power_connections` per room, including zeros. The separate
`wall_outlet_nearest_horizontal_m` distribution measures distances between
plate centres in plan, including around corners. Singleton rooms have no
nearest pair. These measures describe placement and connectivity. They do
not estimate reconstruction accuracy.

The sensitivity check repeated generation three times per seed with each
version, using a local development build. Mean process CPU time per call
changed from 40.78 to 39.32 ms. The pooled 95th percentile rose from 127.56
to 133.89 ms. The 308 rooms without camera admission were nearly unchanged
at 77.83 and 78.07 ms respectively. Twelve rooms included a rig. This small
mixed panel does not establish a capture throughput improvement.

Run the ignored native test `installed_socket_pixels_match_the_archived_mesh_from_both_sides`
to compare camera depth and semantics against the fitted triangles. The
software Vulkan run matched all 5,140 sampled hits within 1 mm across six
views, including the raised plate in kitchen 450218.

## Wall speakers and alarms from generator 451

The previous sampler gave each wall edge equal weight, including small
returns around recesses. It requested one alarm per room and placed up to
three copies of a speaker independently. In the same 320-room panel as the
power check, 312 rooms ran the wall pass. Edges under 2 m occupied 13.4% of
their perimeter before subtracting openings, yet carried over half the alarms.

Power plates, speakers and alarms now share wall frames and a sampler for
usable lengths between openings. Each installation still checks the local
floor, ceiling, backing, furniture and other fixtures. The alarm and speaker
streams independently sample demand using the floor area, including any
mezzanine. Product size ranges are unchanged. A pair can flank an existing
wall screen or share another clear wall. Both cabinets must fit for a pair
to be accepted. Distributed cabinets can have different mounting heights.
The paired trials come out of the original 16 attempts per unit.

| Realized placement in the 312 rooms | Generator 450 | Generator 451 |
| --- | ---: | ---: |
| Rooms with zero / one / two wall alarms | 0 / 312 / 0 | 55 / 180 / 77 |
| Alarms on edges under 2 m | 163 / 312 | 64 / 334 |
| Wall speakers on edges under 2 m | 190 / 435 | 52 / 353 |
| Rooms with at least one wall speaker | 226 | 229 |
| Rooms with multiple wall speakers | 135 | 93 |
| Of those, nearest pair under 1.5 m in plan | 42 | 0 |
| Of those, mounting heights spanning over 20 cm | 34 | 25 |
| Rooms with multiple horizontal speaker bars | 52 | 10 |

Supported desktop speakers are excluded. The metrics export includes zeros
for `wall_speakers` and `wall_alarms`. Their per-unit nearest distances
(`wall_speaker_nearest_horizontal_m` and `wall_alarm_nearest_horizontal_m`)
require at least two units of the same kind. Sign, pull station and detector
placements matched the control throughout the panel. Placement uses the
sampled architecture and does not certify the adequacy of a real installation.

All 320 layouts passed. The full geometry check covered every 31st room
and all 12 rooms with rigs, 23 rooms in total. Rebuilding the 320 archived
generator-450 manifests reproduced the material groups, indices, positions,
normals and UVs of all 1,816 checked objects, including desktop speakers.
Live capture requires the current generator and `capture-v492`. Other
objects can occupy different sites after collision checks, so caches must
distinguish these versions.

On generator 451 all 12 rigs reproduced the saved manifests. Generating each
seed without cameras preserved the entire non-camera scene. Across versions,
hallway 450053 changed an occupant and its four-camera rig. Its six pairs
retained at least 45% overlap in both directions at the sampled checkpoints.
This is the placement estimator. It does not measure a pixel mask.

The ignored native test `installed_pair_pixels_match_their_individual_mounted_meshes`
uses conference room 450281. A software Vulkan run captured the projection
wall, an oblique speaker close-up and the alarm on the opposite side. At 1,655
interior semantic samples with triangle hits, all depths matched within 1 mm.

Three alternating-order runs per version measured process CPU time for the
same 320 seeds in development builds. The median changed from 15.84 to
15.90 ms, the mean from 42.08 to 43.67 ms and the 95th percentile from
145.37 to 140.04 ms. The 308 rooms without camera admission averaged 27.39
and 27.61 ms. The 12 rigged rooms averaged 419 and 456 ms. In hallway
450053, peer proposals increased from 838 to 2,598 and median generation
time rose from 239 to 542 ms. The other 11 rigs retained their reference
and peer proposal counts. No camera acceptance threshold changed.

Wall speaker and alarm geometry together fell from 1,041,202 to 942,950
triangles across the panel. On the first 32 seeds, all object meshes together
fell by only 0.21%. These results do not establish a capture speedup.

## Wall alarms and manual stations from generator 456

The grille used to consist of raised dark strips. Guarded stations had separate
bars suspended in front of the case, and some tall lenses extended
into the legend. The new case has a pierced front with recessed linings.
Grilles can have horizontal, vertical, split or oval fields. The fluted
lens, legend and openings have separate footprints. A bell uses a stepped
rim and hub. Stations have either a supported lever or an inset marked panel.
The wire guard bends back into the casing on both sides. The fit includes
the tube radius on shallow stock.

A separate product stream samples the face from the existing device seed.
Matched installations can still share a product. The size, finish, rear
datum, actuator height and placement envelopes follow the existing sampler.
The artwork uses two cached vector stamps. No texture, material group or
light was added in the measured cohort. The current object audit exposes the
sampled design under `face`. Rebuilding older manifests selects the previous
mesh path. Use `capture-v497` for new exposures.

The [416-room desk panel](procedural_shortcut_audit.md#desk-and-table-stock-generators-451-and-452)
includes 440 wall alarms and 368 manual stations. The 164 panel stations yielded 95 arrow marks and
69 bars, and 77 of 204 lever stations had paired fasteners. The grille-bearing products
include 71 horizontal, 52 vertical, 56 split and 57 oval fields. The
`grille_slots_have_open_mouths_dark_backs_and_solid_webs` test probes the
openings and the solid material between them. In
`guard_returns_embed_in_the_measured_case_on_both_sides` both ends must
enter the measured case and the entire guard must remain inside the
placement reserve, including on 116 mm wide by 32 mm deep stock.

Two ignored native tests exercised the actual RGB, semantic and linear
depth paths under software Vulkan. In room 450034,
`mounted_alarm_and_guarded_station` matched 1,461 station and 935 alarm
samples with interior semantic labels and projected triangle hits.
Both 95th-percentile errors were under 0.001 mm. The conference-room check
`installed_pair_pixels_match_their_individual_mounted_meshes` included
586 samples on the split grille product in room 450281. Its maximum depth
error was under 0.006 mm. These are depth comparisons on interior samples,
with no claim about subpixel boundaries.

### Separating product shape from installation size

For each of the eight styles, take `objects::audit::fixture` seeds 0–63
and set the style explicitly. Set `FITTED_STATION` for stations. Divide
the fixed dimensions by `body_fraction` before assembly, then register the
mesh to those fixed dimensions using its center height and rear datum.
Both versions use 50 mm depth, 125 × 155 mm alarm cases, 125 × 125 mm bell
reserves, 100 × 135 mm lever cases and 95 × 95 mm panel cases.

The table compares all 2,016 pairs within each style on the front 24 × 24
depth grid of `objects::audit::descriptor`. Distances are the mean absolute
normalized depth difference on the union of occupied cells. A silhouette
mismatch costs one for that cell. The last two columns count pairs below
0.005. In particular, a change in bell radius affects the silhouette even
with the same reserve. These scores measure visible geometry in one
direction. They cannot predict reconstruction accuracy.

| Style | Median 455 | Median 456 | Near pairs 455 | Near pairs 456 |
| --- | ---: | ---: | ---: | ---: |
| Grille | 0.0113 | 0.0300 | 548 | 1 |
| Grille with lens | 0.0149 | 0.0287 | 187 | 1 |
| Lens | 0.0169 | 0.0225 | 187 | 9 |
| Bell | <0.0001 | 0.1640 | 2,016 | 7 |
| Lever | 0.0141 | 0.0465 | 125 | 0 |
| Lever with hinge | 0.0172 | 0.0489 | 59 | 0 |
| Panel | 0.0055 | 0.0222 | 805 | 8 |
| Guarded panel | 0.0055 | 0.0283 | 805 | 2 |

### Replay and construction cost

All 416 layouts passed validation. Every regenerated manifest matched
generator 455 except for the generator version, including 44 cameras in
12 rigs. The 26 full geometry checks included every rig and every 31st
room starting at index zero. Of the 416 main rooms, 397 contained an
updated product. Comparing the
indices, positions, normals, UVs and material keys for 33,189 object
assemblies found changes only for the 808 alarms and manual stations.
The 483 ceiling detectors and 407 exit signs matched the baseline. Replaying
generator 455 through the versioned path matched all 1,698 fixture hashes
from the prior build.

| Mesh construction | Generator 455 | Generator 456 |
| --- | ---: | ---: |
| Wall alarm triangles | 662,946 | 185,205 |
| Manual station triangles | 403,716 | 155,200 |
| All main-room object triangles | 63,634,620 | 62,908,363 |
| CPU time for all 808 devices | 515.8 ms | 118.6 ms |
| CPU time for all objects in the first 48 main rooms | 1,540.6 ms | 1,508.7 ms |

Timings are median process CPU time for building assemblies from the same
loaded manifests, alternating version order and dropping one warmup pair.
The comparison uses ten device pairs and six whole-object-set pairs on one
CPU, with the core crate at development optimization level zero. Other
workstation activity can affect these times. No hardware GPU capture,
end-to-end generation or trainer speedup was measured.

## Wall installations from generator 464

The previous gallery sampler clipped many unrelated frames to the same
height. Mixed groups also always put the primary panel on the left. In
`capture-v505`, each column samples within its usable width, aspect and row
height limits. A matched series can still share dimensions. The mandatory
stack in a salon hang can occur in any column. Companion prints stay close
to either side of a board or display without reflecting text or hardware.
Sconces sample inside the intersection of their product proportions and
metric limits. The wall, opening, occupancy and TV budget checks still apply.

For seeds 464000–464263, the first 132 requests used Mixed and the rest
cycled through all 33 profiles four times. For zero-based index `i`, density
cycled through 0.32, 0.65 and 0.90 by `(i + i / 33) % 3` with integer division.
Human density cycled through 0, 0.25, 0.60 and 0.85. The zero-density
requests each used three cameras. The rest used none to isolate generation.

| Accepted placements | Generator 463 | Generator 464 |
| --- | ---: | ---: |
| Rooms with wall art | 178 | 186 |
| Prints | 862 | 817 |
| Prints exactly 22, 82 or 185 cm tall | 297 | 0 |
| Rooms sharing the most common frame height, nearest cm | 76 | 18 |
| Whiteboards, minimum height | 203, 10.3 cm | 185, 24.3 cm |
| Displays, minimum height | 143, 13.6 cm | 146, 20.3 cm |
| Sconces at a height limit | 32 of 148 | 0 of 148 |
| Sconces at a depth limit | 36 of 148 | 0 of 148 |

All 264 layouts and 198 cameras passed. Full geometry validation covered
18,631 objects and 1,029 people, with no degenerate triangles in 154,307,384.
The largest object overrun was 1.42 mm within the existing 3 mm trim tolerance.
Conference seed 464231 admitted 18 people instead of 16. Replay reproduced
the changed room. Regenerate cached scenes when adopting this identity.

### Clearance after people turn

An independent sweep of 1,056 requests (740000–741055) found a thermostat
that became inaccessible when a visitor turned in Gallery 740299. The
controller's case, standing space and reach must stay clear after a turn.
The person test also uses the air gap below ceiling microphones and access
points and the same gap as the installer for video bars and conference
cameras. These spaces do not occlude optical rays.

The sweep used the same density cycles, half Mixed and half cycling through
the 33 profiles, with cameras disabled. All 1,056 layouts passed after the
fix, retaining the individual room counts of objects and occupants (71,029
objects and 3,863 people). See also the
[seated clearance regression](seating_construction_space.md#installed-frames-and-seated-people-in-generator-464).

### Reproduction

* `constrained_runs_sample_continuous_sizes_and_both_sides` exercises 1,024
  program seeds, six spans and three installation families. Before placement
  checks, 1,980 mixed groups put the primary panel on the left and 1,974 on
  the right. Another 2,048 draws exercise the sconce limits.
* `installed_art_retains_size_height_diversity_after_clearance_and_mesh_validation`
  checks 64 Gallery and 64 Mixed requests with three cameras and people.
  Each room votes once per centimetre of frame height, even for a matched set.
  Of 114 walls with multiple pictures, 83 had centres more than 20 cm apart
  vertically, 78 had an area ratio above 1.5 and 58 had vertically stacked work.
* The ignored native test `companion_art_on_both_sides_matches_the_mounted_geometry`
  renders two 480 × 320 views of seed 464057. On software Vulkan, all six
  panels had 171 or more semantic hits with a per-panel 95th percentile
  linear depth error below 0.003 mm against the transformed triangles.

### Box geometry

Rounded blanks reuse the seven possible bevel directions in one octant.
The scalar reference test checks positions, normals, UVs and indices byte
for byte, including cut faces, rotated parts and nonuniform scales. A bevel
that rounds away on any axis falls back to a flat box to avoid invalid normals.

In an isolated Rust benchmark at optimization level 3, twelve alternating
pairs of 30,720 boxes per case gave median CPU time reductions of 44% for
flat boxes, 76% for translated rounded boxes, 38% for rotated rounded boxes
and 37% for cut rounded boxes. The first room sweep comparing the two
builders matched all 18,637 object mesh hashes. Aggregate CPU time building
those objects at development optimization level zero was effectively flat
(10.06 versus 10.10 seconds). These measurements do not establish a change
in training throughput.

## Evidence and reproduction

The local matched audit uses the frozen source at
`2bd5c20bf190350194aa4f97f9e2c212a0431d4e` and the revised working tree. It samples
seeds 0–511 separately for Mixed, Gallery, Conference and Cafe: **2,048 rooms per
sampler**, cycling densities 0.35, 0.65 and 0.90. The population audit has zero
cameras and zero people to isolate placement cost. Every room runs layout and
public-program validation; the first eight per profile also run full mesh
validation. No failed seeds are discarded.

The raw records include requested/resolved profiles, room dimensions, density,
object counts, accepted positions/yaws/sizes/variants, artwork content keys and
content parameters. The sample unit for correlation tests is a **room**, not an
object pair. Six exploratory probes per profile cover art/display/board counts
and mean art brightness/density/horizon versus alarm position/height. Permutations
preserve resolved room profile and density; 999 shuffles use a fixed analysis
seed. The 24 probes are also reported with Benjamini–Hochberg correction. These
small probes are diagnostics, not an exhaustive nonlinear shortcut detector.

```sh
cargo run --locked --example audit_placement_sampling -- \
  --rooms 512 --mesh-rooms 8 --output out/placement_sampling/after
cargo run --locked --example audit_placement_sampling -- \
  --seed 1000000010 --rooms 1 --density 0.65 --human-density 0.25 --cameras 3 \
  --mesh-rooms 1 --save-scenes --output out/placement_sampling/after-seed
cargo test --locked --lib scene::procedural_indoor::layout:: -- --test-threads=2
cargo test --locked --lib materials::content_diversity_tests
cargo test --locked --lib materials::variants
cargo test --locked --lib metrics::content
cargo test --locked --lib capacity::
```

`--save-scenes` exports full manifests, actual API schematics and artwork
albedo maps. Schematics are diagrams, not photographic captures. Local raw
records, input hashes, analysis scripts, qualification logs and seed diagrams
are retained under `out/placement_sampling/`; this study is not injected into
the project page or paper.

## Observed results

Both 2,048-room populations passed layout/public-program validation with no
rejected seeds; both 32-room mesh subsets passed. These are consecutive samples,
not a gallery selected for favorable outcomes.

| Requested profile | Rooms | Mean total objects | Mean wall art | Alarm present | Art and alarm on the same wall, conditional on both being present |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed | 512 | 76.62 | 2.95 | 98.2% | 23.9% (350 rooms) |
| Gallery | 512 | 38.78 | 4.68 | 99.0% | 34.3% (431 rooms) |
| Conference | 512 | 97.73 | 1.97 | 98.0% | 23.0% (291 rooms) |
| Cafe | 512 | 57.71 | 2.86 | 98.8% | 23.4% (337 rooms) |

The released population also showed weak associations on the selected probes:
maximum absolute within-layout/density correlation 0.074, minimum adjusted
q-value 0.840. Revised values are 0.095 and 0.528. **The measured picture/alarm
association was not established in either population.** These results support
removing the concrete coupling found in source; they do not demonstrate a
reduction in learned shortcuts or stronger real-world transfer.

The four independent standalone decoration proposal counts were checked on
4,096 seeds. Means for art/display/board/clock are 1.368/1.372/2.784/1.403,
against intended values 1.4/1.4/2.8/1.4. Maximum absolute pair correlation is
0.0505. Across 2,048 seeds, art is ahead of alarms in 1,003 cases (49.0%),
electrical fittings in 983 (48.0%), exit signs in 1,036 (50.6%) and wall groups
in 1,053 (51.4%). The counterfactual test exercises picture/group generation,
removes its geometry, then verifies unchanged alarm and outlet proposals in 64
rooms. Actual collisions are intentionally not removed from production.

There are 6,381 accepted artwork instances in the revised population. Of these,
184 reuse another artwork's content key within their room (2.88%). The bounded
cache therefore still permits repetition; the audit does not mistake seed/key
uniqueness for perceptual diversity.

Seed **1000000010** passes full layout, public-program, mesh and camera checks
with three cameras and human density 0.25, for Mixed, Gallery, Conference and
Cafe. The Mixed room has four admitted people. Its local diagnostic compares
wall placement and includes a separate full API schematic and actual artwork
albedo exports. No inference is made from one aesthetically unusual placement.

The native checks pass **127 distinct tests**, including 100 layout tests,
1,024 consecutive Mixed rooms with three cameras and human density 0.7,
material/content selection and PBR-map byte parity, construction-to-metadata
bindings, support/contact/cable/clearance checks, camera contracts, capacity
metadata, and seeded replay. Three optional manual category-gallery diagnostics
remain ignored; they are not counted as passes. Strict native all-target Clippy,
formatting and diff checks also pass.

Wall decoration, electrical and group passes cache unchanged collision bounds
locally, extending them only for accepted objects. Cache lifetime is one pass;
there is no persistent scene cache or additional texture budget. The optimization
preserved **32/32 byte-identical complete manifests** (including people and three
cameras) and **2,048/2,048 identical population records** excluding the timing
field. The changed admission passes were retested after the optimization.

Three interleaved processes per sampler each generated 512 rooms (128 seeds ×
four profiles), following short warmups. Both builds used the same pinned
nightly, optimized dev profile (`opt-level=1`, dependencies also 1, debug off).
Training remained active on the shared host.

| CPU-only measure | Released sampler | Revised sampler |
| --- | ---: | ---: |
| Median of three run-mean manifest latencies | 4.380 ms/room | 3.921 ms/room |
| Range of run-mean manifest latencies | 3.923–4.778 ms/room | 3.866–4.786 ms/room |
| Median whole-audit process CPU time, including validation/JSON export | 5.320 ms/room | 4.730 ms/room |

Run ranges overlap and adjacent paired results vary. This short shared-host
measurement found no consistent preparation slowdown; it is not evidence of a
10% production capture speedup. Full runs and process CPU measurements are in
`out/placement_sampling/timing.json`.

## Interpretation and limits

Deterministic content cannot be made impossible to memorize by adding random
jitter. Factor holdouts and downstream comparisons with correct, repeated and
mismatched reference views are needed to evaluate whether the model uses
cross-view geometry. The audit does not change the training process or assert
an improvement in MAE/CroCo transfer.

The content cache still has 120 slots per screen/art/board surface and 12 for
printed paper. Only consumed slots are baked. Same-room slot reuse remains
possible; a unique key is not proof that two images are perceptually distinct.
PBR shaders, image sizes, material-map channel conventions, semantic categories,
camera calibration and rendering algorithms are unchanged. Geometry and content
sampling change. The matched audit used generator **113**, **capture-v138**
(`indoor=56`, `finishes=23`). The combined 0.62.3 release includes the subsequent
[seed recovery qualification](rejected_seeds_20261106.md) and uses generator
**115**, **capture-v140**, including the subsequent
[furnishing expansion](furnishing_diversity_20261106.md); scene caches must use
that combined identity.

CPU timings measure manifest construction only. They do not qualify completed
capture throughput, GPU utilization, photographic realism, browser rendering or
concurrent-training performance. No local GPU renders or training changes are
part of this audit.
