# Walking gestures in furnished rooms

Generator 460 uses `capture-v501` and `procedural_human_motion=24`. The change affects the procedural motion engine. Existing stationary greetings keep their single target. A new walking recipient must already have a fitted, admitted walk. This keeps the second walker from depending on a route that could disappear during clearance.

## Paired rooms

The `fitted_encounters_panel` test fits bodies and stages the proposed motions once per room. It alternates which version of the admission rules runs first. Both versions see the same room, people, clothes, furniture and proposed motion. The test compares actor IDs, accepted actions, route keys and walking forms directly.

The first 48 rooms cover cafeterias, coworking spaces, galleries, lecture halls, hallways and open offices, each with seeds 93000 through 93007. The second group uses the first four layouts with seeds 94300 through 94305. Both use furniture density 0.65, human density 0.85 and 160 poses at 20 Hz. All eligible free actors can move, subject to a cap of eight in the first group or twelve in the second. The requested locomotion fractions are 0.66 and 0.92 respectively. This deliberately samples walkers heavily. Counts exclude activities tied to supports such as chairs or exercise stations.

| Observation | 459 | 460 |
| --- | ---: | ---: |
| Accepted free motions | 433 | 433 |
| Walks | 268 | 268 |
| Walks with gestures | 123 | 123 |
| Gestures directed to a stationary person | 5 | 5 |
| Gestures directed to a moving person | 0 | 5 |
| Waves or beckons with no recipient | 25 | 3 |
| Hand stretches during a walk | 0 | 15 |

A walk can contain multiple gestures. A previously solitary gesture can turn into an open palm or wave when someone approaches. Some calls for attention still occur without a named recipient in populated rooms. There is no requirement to greet an approaching person or to respond.

The five new interactions occurred in a cafeteria, a coworking space, a gallery, a lecture hall and an open office. Midpoint head-direction errors relative to the recipient’s fitted head ranged from 0.22° to 1.05°. This measures orientation, not eye contact or what a camera sees.

## CPU cost

The paired run timed `motion::prepare_world` on one low-priority CPU, with the root crate at optimization level 0 in the test profile. Both sides reused the fitted geometry. This excludes staging, initial geometry construction, rendering and training.

| Rooms | Total time 459 | Total time 460 | 95th percentile per room 459 | 95th percentile per room 460 |
| --- | ---: | ---: | ---: | ---: |
| 48 with up to eight actors | 24.11 s | 24.25 s | 967 ms | 990 ms |
| 24 with up to twelve actors | 13.47 s | 13.53 s | 889 ms | 1,002 ms |
| All 72 | 37.58 s | 37.78 s | 1,018 ms | 1,002 ms |

Total time rose 0.55%. The median of the per-room differences was +1.25 ms. The small crowded group had a slower tail in this run. One paired run on a shared machine cannot establish steady-state capture throughput.

## Clearance and replay

The solver considers up to three existing gestures. It tests the original timing and up to twelve times in each available gap. Distance, heading and travel checks precede at most four furnished visibility checks per walker. Nine head positions in the greeter's original frame cover anticipation, the gesture and release. The solver also checks the space swept between successive sightlines against room obstacles. A third person or moving object can still cross the line of sight later. The camera can also have a different view of the interaction.

The two-sided crossing fixture compared the stored target with the fitted recipient. In the middle of the gesture, the largest position difference was 1.53 cm and the largest head-direction error was 0.83°. Separate cases cover a blocked sightline, a stationary recipient presented as moving, another room region, a missing earlier route, invalid coordinates and a serialized replay.

The hand test used eight dressed bodies, both hands and 224 fitted surface samples. Compared with the plain walk, there was no measured increase in the tested face or forearm penetration, and leg joint positions matched at every tested key. The largest head step was 7.80° per 50 ms, peak wrist speed was 3.54 m/s and the largest mid-gesture head-to-hand error was 10.80°. These measurements apply to the tested poses.

## Optical replay

The native software Vulkan tests use a fixed inspection camera at 320 × 320. They capture the beginning, 52% and 81% of the gesture and then seek back to the beginning. In each of these tests both walkers moved at least 20 cm, their exported roots rewound exactly, and the greeter’s reported joints matched the replayed clip within 1 mm. The original and rewound RGB, depth and semantic planes were byte-identical. Flow counts are pixels labeled as people with valid displacement over one pixel, taking the larger of the first two exposures. Counts can include other people.

| Layout and seed | Greeter → recipient | Mid-exposure head error | Distance between heads | Person flow pixels |
| --- | --- | ---: | ---: | ---: |
| Gallery 93006 | 39 → 41 | 0.49° | 4.05 m | 2,069 |
| Cafeteria 94305 | 89 → 94 | 0.94° | 1.74 m | 6,300 |

The gallery camera looks past a glass cabinet toward the recipient. The cafeteria recipient enters from the edge of the frame. Setting `ZEROVERSE_FAST_CROWD=1` selects the cafeteria fixture in the moving-pair test.

The hand fixture in cafeteria 93001 had 27 people. The walker looked within 14.8° of their raised hand at the middle exposure. There were 2,263 person flow pixels. Returning to the start reproduced RGB, depth, semantics and pose.

The inspection tests load the room before turning on the dataset sampler. In the native multithreaded test harness, room preparation and CPU lighting now receive time to finish between app updates. The test still processes readiness and errors in Bevy, wakes at least once a second while waiting on either job and retains its 180-second room-load deadline. GPU lighting and single-threaded executors keep their usual app updates.

On one CPU core with software Vulkan, cafeteria 93001 initially exceeded the load deadline. Allowing a short wait for lighting alone also timed out. Waiting for both independent jobs brought the load to 126.17 seconds over 75 updates. The four-exposure test completed in 150.92 seconds and its three-image PNG matched the earlier two-core reference byte for byte. In gallery 93006 the load loop went from 1,129 to 11 updates compared with the intermediate lighting-only wait, with the same RGB strip. The cafeteria 94305 strip also matched. These measurements cover the native test harness. The production capture scheduler is unchanged.

## Camera independence

The portable room test `finalized_geometry_and_motion_are_seeded_independently_of_the_rig` prepared each scene with one fixed view, four moving views and two moving ceiling mounts. Geometry and pose hashes matched within each room. Hallway 93002 supplied 800 human pose keys and 48 moving mechanisms. Open office 93003 supplied 1,478 pose keys and 39 mechanisms. The static control, open office 93000, had neither. These fixtures check independence from camera sampling separately from the inspection views above.

## Reproduction

Run the ignored population test with the same build profile when comparing CPU timings. The [motion guide](../human_motion.md#replaying-motion-in-a-furnished-room) lists the native optical fixtures.

```sh
cargo test --locked --lib --features human_motion walking_recipient_tracks_fitted_head_only_after_clearance
cargo test --locked --lib --features human_motion solo_walkers_flex
cargo test --locked --lib --features human_motion fitted_encounters_panel -- --ignored --nocapture --test-threads=1
```
