# Standing conversations and shared aisles

These checks exercise [procedural human motion](../human_motion.md#where-a-person-looks) in generator 458, capture-v499. The populations intentionally contain many people. Frequencies below describe those fixtures.

## Orientation and attention

`furnished_conversation_panel` places people in 192 furnished rooms at scene density 0.65 and human density 0.85. It uses seeds 94300 through 94323 in each of open office, coworking, conference, lecture hall, cafeteria, restaurant, gallery and hallway. It measures attention before staging walkers. A candidate needs an unobstructed line between head centres, 0.8–3.5 m apart. Facing means that the inclined head points within 30° of the other person's head. The counts are per standing conversation pose. Two speakers facing each other can contribute two observations.

| Measure across 192 rooms | Generator 457 | Generator 458 |
| --- | ---: | ---: |
| All people | 1,896 | 1,896 |
| Standing conversation poses | 202 | 200 |
| With a clear peer in range | 142 | 141 |
| Facing a clear peer | 52 | 88 |
| Both facing each other | 7 | 51 |
| Walks proposed after staging | 969 | 968 |

For subsequent motion, the sampler can give either participant a different activity or send them on a walk. A listener on a gesture is a settled person who was in view at planning time. A moving person or object can still occlude them during playback.

At the high travel setting used here (0.85, up to eight actors) neither version found a settled listener for any of the 14 initial conversation proposals. Clearance can subsequently turn some walks into conversations. The orientation result above should not be extrapolated to the fraction of accepted clips with a listener.

The separate `furnished_social_rooms_admit_gestures_toward_visible_people` check disables travel and increases gesture weight to 12. It found listeners for 41 of 75 proposed conversations and waves across 64 rooms. The test takes one of those proposals through full mesh admission.

## Presenters and attendance

If a sampled presentation site is blocked, a second placement can use one of the existing standing spots. It tries up to eight already shuffled sites with an audience member looking in that direction. A successful placement counts against the original standing demand. It cannot turn an empty meeting into an occupied one.

At density 0.65 and human density 0.25, seeds 0 through 511 of Mixed went from 28 to 35 presenters after adding that fallback. Their 35 positions were distinct at a precision of 0.0001 of the room dimensions. Their headings covered 16 of 24 bins. The test also checks floor support, concentration and human placement in all 512 rooms.

The three-camera geometry fixtures include lecture hall 52, conference 71 and cafeterias 71 and 37. Cafeteria 71 now has six offered seats, so the test checks that all five requested places are occupied. Cafeteria 37 retains the separate requirement for at least ten seated people. It seated 12 of 18.

## Contact and image checks

The speech test compares 32 gesturing clips on four fitted bodies to their generator 457 controls. In 31 clips the head moved an additional 0.025 radians or more at some point in the phrase. The largest added turn was 7.49°. The hinge, hands, fingers, other body landmarks and endpoints were preserved. At 147 sampled keys the fitted face probes found no increase in penetration into the dressed torso.

In an open office, a free speaker faced a solid divider that was closer than the outer wall. The placement test checks the same ray against opaque and glazed versions of the divider. A second test seals a real window and checks the change in classification. Across 36 rooms, an orientation challenge found 65 occupied positions admitting a wall-facing stance. A bounded search could redirect 62 without moving their feet. These are deliberately constructed starting angles.

Two native 320 × 320 software Vulkan replays use a fixed inspection camera per scene. Both reproduce the first RGB, depth, semantic and joint observations after a seek. RGB changes count person pixels where any linear channel changes by more than 0.004 between the first two exposures. Flow counts use the larger number of valid person pixels moving more than one pixel on those exposures. The gallery check also compares the exported head axis to the line between the two exported heads at the middle exposure.

| Layout and seed | Action | Changed silhouette pixels | Changed RGB pixels | Person flow pixels |
| --- | --- | ---: | ---: | ---: |
| Open office 93003 | Wave | 1,533 | 3,463 | 4,569 |
| Gallery 94300 | Conversation | 1,058 | 3,260 | 3,367 |

The gallery participants were 2.49 m apart. The speaker's head pointed within 0.44° of the other person's head. The test measures head direction. Iris fixation varies independently.

The optical fixtures require a clear inspection view of the chosen actor. An exploratory override of the single-person wave test to office 93007 found no such angle, so it supplied no optical evidence. The test uses its original 93003 seed. The separate gallery fixture frames both people.

## Passing through the same space

`fitted_crossing_accepts_only_time_separated_walkers` gives two clothed people perpendicular six-metre routes. The earlier rule blocks the second walk even when delayed. The new rule keeps both walks when the starts are 79 source frames apart and blocks the second when the two reach the intersection together. The delayed test also probes the actual fitted pelvis positions at 359 instants. Each remains more than 2.5 m from the other.

`furnished_shared_aisles_panel` uses the same proposed activities and fitted bodies for the two admission rules, alternating their execution order. It selects up to 12 participants with locomotion fraction 0.92 in cafeteria, coworking, gallery and lecture hall layouts at seeds 94300 through 94305. For each pair of admitted walks it independently checks that the dressed body bounds stay disjoint during matching and neighboring blocks.

With the same generator 458 bodies and proposed routes, selecting generator 457 versus 458 for motion admission gave 68 versus 71 walks and 185 versus 188 admitted free activities. Cafeteria 94305 and galleries 94301 and 94304 each gained one walk. No room lost a walk. The admission comparison also allows the newer stationary gesture fallback to address a previously settled person. The crossing fixture above isolates timing by disabling those fallbacks.

## Fitted motions and camera independence

The [60-room fixture](fast_human_attention.md#what-changed-in-furnished-rooms) includes furnished poses, exercise equipment and floor pickups. Each version used the same 333 requests across those room seeds. The motion planner checks each proposed pose sequence against the fitted skin, support and scene geometry.

| Result after clearance | Generator 457 | Generator 458 |
| --- | ---: | ---: |
| Accepted motions | 311 | 313 |
| Walks | 29 | 31 |
| Seated motions | 46 | 47 |
| Gesture sequences with a recorded listener | 2 of 63 | 6 of 64 |

In `finalized_geometry_and_motion_are_seeded_independently_of_the_rig`, each room was requested with a single stationary camera, a four-camera moving rig with different image extents and a pair of moving ceiling fisheyes. Within each seed the mesh and motion fingerprints agreed for all three rigs. Hallway 93002 had 800 human pose keys and 48 object movements, office 93003 had 1,478 keys and 36 movements, and the static office control 93000 had neither.

## CPU cost

One run of the 192-room fixture measured the combined time spent staging and proposing fast motion. The planning cache reuses furniture and structural obstacles within each pass and refreshes the positions of other people before routing the next walker. Adding the cache before changing orientation preserved all nine proposal counters in every layout and took 665 ms in aggregate versus 1,100 ms before. The complete change took 621 ms on its slightly different proposals. Room construction took 11.60 s versus 11.97 s before.

These planning timers exclude fitting and rendering. The broader 60-room CPU fixture includes camera placement, geometry construction, fitted motion admission and checks. Two runs took 55.11 and 59.10 seconds before and 56.95 and 58.93 seconds after. The non-timing records agreed between repeats within each generator version. Across runs, the median staging and selection time per room went from 0.95–0.97 ms to 0.84–0.86 ms. Building meshes and fitting motion each took hundreds of milliseconds per room.

All times come from local tests using two low-priority cores with optimization level zero for the project crate. The full-run ranges overlap. Production throughput and concurrent GPU training performance remain unmeasured.

## Reproduction

Run the three population tests with `cargo test --locked --features human_motion --lib <test_name> -- --ignored --nocapture --test-threads=1`. Use `furnished_conversation_panel`, `furnished_shared_aisles_panel` and `fast_furnished_room_panel`. Run the crossing fixture and `speech_marks_preserve_the_fitted_neck_hands_supports_and_legacy_clock` without `--ignored`. For an optical replay use `standing_conversation_rewinds_rgb_depth_flow_and_listener_pose` with `--ignored` and set `ZEROVERSE_FAST_PNG` to a writable PNG path.
