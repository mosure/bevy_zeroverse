# Exterior construction qualification

Exterior scenery is generated from domain-separated scene and parcel seeds. The primary room, its cameras, adjoining room and finite sky closure keep their existing ownership and bounds. Exterior meshes retain the `#exterior` tag and remain excluded from primary-room O-voxel geometry.

The neighborhood program controls building probability (0.25–0.88), footprint scale (0.9–1.85), orientation, walkway width (0.65–2.05 m), paving pitch (0.28–1.30 m), and railing frequency. Window-directed proposals and a bounded rejection loop place at most 18 separated parcels. Buildings and planting stay clear of the room and its walkways. Larger plots are attempted first; smaller plots can fill remaining valid space.

Building programs vary connected wings, storey count and height, selective upper setbacks and offsets, flat/parapet/pitched/shed roofs, rooftop equipment, facade substrate, bay spacing, pane aspect, frame width, stagger, mullions, fins and sun hoods. Slenderness and minimum wing-width constraints avoid implausibly thin towers. The roof-height bound includes the finite annotation background. Pane widths reserve both jambs and a joint between bays; mullion end caps embed into the surrounding frame, preventing coincident glass/metal faces. Exterior walls use mineral, paint, terracotta, timber or metal finishes. Six shared finish slots per supported substrate vary pigments, texture phase and roughness without per-building textures. Distant windows are backed opaque dielectric facade proxies, with varied tint and roughness; these are not modeled building interiors.

Open gardens and planted courtyards share a woodland, tropical or dry planting palette within each neighborhood. A plot can have a single specimen, a formal border, a staggered group or an island. An established specimen can grow above lower companions. Each plant retains its species proportions as its rotated crown is fitted between neighboring roots and inside the plot. Branches, fern fronds and succulent stems meet the soil even when the primary room is unfurnished.

On a planted patio, beds and seating can face any of four directions within the admitted lot. A court can stay open, have one bench, or fit a second with its own approach. The fitter reserves 0.40–0.62 m in front of each seat and checks the planter rim and the rotated planting envelope. Seats range from 0.96–2.85 m long and 0.40–0.58 m deep. Timber slats run along or across the seat, while formed metal and precast seats can have continuous or jointed sections. The benches use the bench semantic class and share the exterior PBR finishes. Pergolas occupy their own shade plots.

Dataset distribution exports include parcel counts, near-window context fraction, building probability, parcel scale, walkway width, building width/depth, storey count/pitch, roof type (0 parapet, 1 pitched, 2 shed), wing count, bay pitch, requested window-width fractions, window-height fractions and distance. Actual aperture width is capped by the frame-and-joint clearance budget. The window-normal metric is approximate placement coverage, not measured rendered visibility.

The export encodes single specimens, borders, staggered groups and islands as 0–3 in `exterior_planting_pattern`. For in-ground plants, `exterior_rooted_plant_species` indexes the botanical species names and `exterior_rooted_plant_height_m` records the sampled envelope. For plots with three or more plants, `exterior_root_triangle_area_fraction` is the area of the largest triangle between roots divided by plot area. This measures alignment independently of plot orientation.

From generator 418, suitably sized paved lots can instead hold a picnic table with two slatted benches, or a round bistro table with two to four outdoor chairs. Some bistro tables carry a six-, eight- or ten-rib parasol on a pole through the tabletop. Natural canvas, solid dyed cloth and alternating panels share the woven material maps. Picnic layouts reserve a 0.72 m end approach. Bistro layouts allow chairs to be pulled back. The footprint test includes the canopy, and a lot too small for its selected dining group retains its planted layout. The table, chair and bench use their existing semantic classes. The parasol uses the same `other_structure` class as the pergolas.

The export records dining tables, bistro chairs and parasols per patio in `exterior_patio_dining_tables`, `exterior_patio_cafe_seats` and `exterior_patio_parasols`, and the installed canopy diameter in `exterior_patio_parasol_span_m`. Benches contribute to `exterior_courtyard_benches`. Each standalone garden bench contributes `exterior_bench_length_m`, `exterior_bench_depth_m` and `exterior_bench_approach_m`.

A generator-418 sweep of furnished courtyard seeds 0–95 at densities 0, 0.65 and 1 (cycled by seed) produced 21 entrance-only galleries, 23 L-shaped layouts, 16 opposing gallery pairs, 19 three-sided layouts and 17 cloisters. The 10th, 50th and 90th percentiles of floor area open to the sky were 32.7%, 43.9% and 57.2%. The same room dimensions with the earlier roof sampler gave 32.5%, 41.5% and 47.0%. Of these courts, 23 kept a continuous paved floor, 24 had lawn, 15 dry grass, 15 gravel, 9 brick and 10 pale stone fields. A field and its paved paths used at most 16 flush quads in the sweep. The 215 adjacent paved lots in this cohort contained 108 planted patios, 59 picnic terraces, 18 open bistro settings and 30 shaded bistro settings. Lot size and clearances affect the realized mix. In a separate paired CPU check on 24 fixed Mixed-room manifests, median full-neighborhood mesh construction took 41.5 ms with generator 417 and 36.8 ms with 418. Both versions ran in alternating order in the same native test binary. The timer covers mesh construction. Rendering and training throughput were outside this measurement.

## Courtyard planting and ground outlines

Generator 419 samples four ground outlines in furnished open courts. Curved and winding borders, chamfered terraces and formal rectangular fields use the same slab datum and floor label. The entrance route and dining pads cut the field at its actual edges. A 96-room sweep of seeds 0–95 at densities 0, 0.65 and 1 produced 23 continuously paved courts, 14 formal fields, 23 oval fields, 22 winding fields and 14 chamfered fields. The test checked triangle winding, surface area, non-overlap and clear access against the furnished room.

In the same sweep, 42 courts held a specimen tree. There were 16 spreading, 16 vase-shaped, seven flat-topped and three conifer crowns. Total heights ranged from 2.58 to 3.82 m. Meshes used a fitted soil well, a connected stem and separate branches and leaves. Each form passed a three-camera replay and full room geometry validation. Of 215 neighboring patios, 107 held dining furniture, 94 kept low planting and 14 held specimen trees. Six benches retained a clear approach on those tree patios. Each neighborhood shares a limit of three established exterior trees across its gardens and pocket patios.

Ten native software-Vulkan views covered four primary courts and neighboring patio 19. For 372 sampled plant pixels in visible crowns, 369 calibrated depths matched a leaf or branch triangle within 12 mm. Rays through openings in the same crowns reached geometry behind them. A paired CPU benchmark rebuilt the courtyard furnishings, architectural envelope and exterior geometry for 48 matched seeds, twice after warming each arm. Median times were 76.73 ms for generator 418 and 75.75 ms for 419. The respective 90th percentiles were 133.78 and 128.28 ms. These timings exclude GPU rendering and training.

## Open-sided courtyard terraces

Generator 420 samples open perimeter walls independently of the roof galleries and planting. In 96 consecutive furnished courtyards (seeds 0–95, cycling through densities 0, 0.65 and 1), 45 had an enclosed perimeter, 34 had one open side and 17 had two. All seven possible combinations of the three exterior sides occurred. Of the 68 open sides, 15 had one bay, 19 had two, 15 had three, 17 had four and two had five. Clear widths ranged from 1.86 to 4.63 m and parapet heights from 0.74 to 1.17 m. The shared entrance wall stays intact.

The masonry cutouts, motion barriers, wall attachment checks, schematic and daylight meter use the installed dimensions. Ray tests compare the nominal masonry section to its actual triangles from both sides, including oblique hits on all four reveals. Archive tests cover the new geometry and envelopes recorded before the field existed. The furnished rendering fixture captures RGB, semantic labels and metric depth at the same eight camera poses used for generator 419. Three exposures saw both the parapet and the exterior through an open bay.

On software Vulkan, both saved RGB views from seed 8 and both from seed 27 matched their 419 PNGs pixel for pixel. Four additional views compare the single outlook in seed 1 with the five-bay side in seed 2. Eyes at 1.25 m and 1.70 m saw through the full wall thickness in both rooms. Sampling every fifth row and column gave 5,741 depths more than 0.30 m beyond the outside face and 1,510 wall-labeled depths on the parapets. The ignored `courtyard_lookouts_at_seated_and_standing_heights` test reproduces those exposures.

On 48 matched courtyard seeds, an alternating CPU benchmark rebuilt the furnishings, architecture and surrounding scenery twice per version after warmup. Median build time was 82.76 ms for 419 and 82.23 ms for 420. The respective 90th percentiles were 145.03 and 122.08 ms. Median mesh size was 221,479 and 219,378 triangles. These measurements cover CPU construction. Run the ignored `measure_courtyard_open_frontages` test to repeat the comparison.

## Sky through windows

The lighting seed selects a clear lower sky, cirrus, cumulus or stratus. From
generator 417 an independent wind and density field can place thin high ice
over clear skies, broken cumulus and some thin stratus. Opaque lower clouds
occlude that layer. The generator fits the combined opacity near the sun to
the room's direct beam and normalizes diffuse irradiance to its daylight meter.
In cumulus skies the sampled cloud thickness and an adjacent sunward density
sample distinguish illuminated edges from shaded bodies. Finer lobes affect
the boundary away from the horizon.

Broken cloud edges, wisps and layered skies use a 128 × 128 map. Clear skies
and single stratus decks use 64 × 64. The map is baked once for the room and
shared by cameras, reflections and diffuse illumination. Distribution exports
include `sky_cloud_form`, `sky_cloud_cover_prior`, `sky_cloud_stretch_ratio`,
`sky_high_cirrus_present` and `sky_map_side_texels`.

Of 512 seeded weather samples, 109 included high cirrus above a clear lower
sky (23), cumulus (84) or thin stratus (2). The other 403 sampled a single
layer or a clear sky. On 20 detailed skies, sampling the same continuous field
at 4,096 independent directions per sky gave a normalized linear-RGB RMS
error of 0.081 at 64 × 64 and 0.036 at 128 × 128. Independently integrating
96 finished maps reproduced the metered diffuse light within 0.15% per channel.

Nine matched 384 × 288 software-Vulkan captures from rooms 33, 35 and 83
retained identical poses, calibration, metric depth and semantic pixels across
the change. The clear-sky control also reproduced its RGB bytes. Translating
the outdoor camera by 1.5 m changed the finite depth along all 8,441 sampled
common sky directions. The median linear-RGB difference at those directions
was zero in each room. The sky bake runs during room preparation, and every
camera and timestep reuses its texture.

An optimized x86 CPU benchmark of the sky baker averaged 0.33 ms per room
at generator 416 and 1.20 ms at 417. The new 95th percentile was 2.93 ms.
These timings cover the encoded texture and decoded transport field across
three counterbalanced passes over 96 weather seeds after one warm-up pass.

## Landscape trees

From generator 416, up to three open garden plots can each grow a landscape
tree. Woodland sites can have whorled conifers. Dry gardens favour flat crowns,
and spreading or vase-shaped trees can occur among broadleaf plantings. A tree
replaces one specimen and shares its soil bed with the remaining plants. Crown
width, clear stem height, surrounding plants and the finite sky bound determine
how large it can grow. Some plots retain low planting throughout.

Trunks, forks, shoots and leaves share the plant semantic class. Openings
between branches have real depth from either side. Placement uses the room and
parcel seeds, so the same tree can be observed from different camera rigs.

Mixed seeds 0–95 at density 0.65 produced 85 trees in 62 rooms. The other
34 rooms had lower planting or lacked a suitable garden. The sample included
31 spreading trees, 25 vase-shaped trees, 7 flat-topped trees and 22 conifers.
Heights ranged from 2.66 to 8.11 m, with a median of 4.17 m. In this cohort
35 trees exceeded the 4.5 m upper limit of the earlier nursery planting.

Across two passes over 64 matched rooms, mean CPU time to build the exterior
mesh went from 45.36 ms to 46.77 ms in the local test build. Exterior triangles increased
3.7% in aggregate. Every room used the same number of exterior mesh batches
or one fewer. All 27 rooms without landscape trees reproduced the previous
exterior mesh hash.

On native software Vulkan, rooms 35, 33, 10 and 83 each supplied a window
view and a nearby garden view. With glass set to report the surface behind it,
508 of 509 sampled plant pixels matched an independent ray hit on the tree
within 12 mm. Another 179 rays passed through crown gaps and returned depth
behind the tree. The evergreen geometry models groups of needles as folded
sprays, which keeps their silhouettes visible at window-view resolutions.

Run `rooted_trees_fit_their_plots_companions_and_sky_and_replay` for the
96-room geometry and placement check. Run
`real_window_plant_pixels_follow_the_same_three_dimensional_crown --ignored`
for the furnished window and garden captures, and
`measure_landscape_tree_cost --ignored` for the paired 64-room exterior
mesh construction benchmark.

## Ground and daylight through windows

Generator 415 separates ground finishes from façade pigments. District density
affects the mix of pavement, grass and bare ground. A garden can have an edged
bed or a shallow, irregular bank fitted around its actual roots. Walks and
courtyards retain their slab joints. At most three 64 × 64 texture sets supply
the site's albedo, normals and roughness, with 192 KiB of texels including mips.

In 64 consecutive Mixed rooms (seeds 0–63), primary cover was asphalt in 16,
lawn in 13, dry grass in 12, gravel in 11, weathered slab in 8, pale stone in 2
and earth in 2. All 64 passed the layout and geometry audit.

Native software Vulkan captures compared the same window and unglazed control
poses in three furnished lounges. Ground measurements use the floor semantic
and world positions reconstructed from linear depth. Seed 803 had 78.8 klx
direct normal sunlight and an indoor exposure of EV 7.79. In the unglazed view,
median display-linear ground luminance fell from 0.940 to 0.797 and the 90th
percentile from 0.965 to 0.813. Seed 618 had 44 lx of direct sun and used the
ordinary tone response. One interior view was obstructed. The other five
views contained measurable ground.

The automatic SDR camera estimates highlight headroom from the horizontal
daylight on an 18% matte reflector at the room's existing exposure. The
response starts above exposed white and is shared across the rig. Picking a
tone curve explicitly retains its own response. The native replay checked
identical calibration, transforms, semantic IDs and metric depth when switching
from automatic SDR to an explicit curve in seed 803. Run
`ground_in_daylight_through_windows --ignored` to repeat the optical check.

## Reproducing the local CPU audit

Run `cargo test --lib measure_directional_weather_population -- --ignored` to time 256 paired sky bakes and measure azimuthal luminance variation at 20° elevation. Set `ZEROVERSE_SKY_AUDIT_DIR` to save the measurements and two sampled maps per cloud form.

Build the library test executable, then run `exterior_population_qualification --ignored --exact` using its fully qualified test name, or filter `exterior_population_qualification --ignored`. Outputs go to `out/exterior_diversity/` by default. Set `ZEROVERSE_EXTERIOR_AUDIT_DIR` to direct them elsewhere. The audit constructs 64 mixed rooms, validates layouts and complete meshes, records realized programs and construction timings, verifies exterior tags, and generates flat-shaded CPU contact sheets from production geometry. Separate ordinary tests cover 256 building programs, deterministic replay, bounded geometry, material resolution and 128-room parcel/sky/clearance checks. A signed vertical mesh sweep verifies continuous parapet support; grounded plants must enter the soil surface. The existing coplanar-face audit also includes exterior window frames, using a translation-stable area calculation for small distant geometry.

The preview sheets are geometry diagnostics, not PBR renders. Exact mesh hash uniqueness does not establish perceptual diversity or downstream learning utility. CPU component timings do not measure end-to-end GPU generation throughput. The daylight comparison above used software Vulkan. Hardware-GPU throughput and browser appearance require separate measurements.
