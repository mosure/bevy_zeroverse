# Walking clearance and waiting gestures

Generator 459 uses capture identity `capture-v500` and `procedural_human_motion=23`. The procedural solver accepts more of the original routes through furnished spaces. Keep the original generator version when reproducing an older dataset.

## Crowded rooms

The paired test stages and fits each room once. It alternates the order of the admission rules on the same people, clothing, furniture and proposed routes. Each layout uses seeds 94300 through 94305, furniture density 0.65, human density 0.85, up to 12 participants, a locomotion fraction of 0.92 and 160 source poses. This deliberately stresses walking. The counts exclude supported activities such as exercise stations.

| Layout | Walks in 458 | Walks in 459 | Accepted free motions in 458 | Accepted free motions in 459 |
| --- | ---: | ---: | ---: | ---: |
| Cafeteria | 20 | 39 | 59 | 61 |
| Coworking | 13 | 25 | 34 | 36 |
| Gallery | 16 | 26 | 35 | 37 |
| Lecture hall | 22 | 44 | 60 | 63 |
| Total | 71 | 134 | 188 | 197 |

There were 187 proposed walks. Twenty-one rooms gained walks and three kept the same count. Admitted route lengths totaled 379 m in 458 and 703 m in 459. The newer planner kept 134 walks and admitted 53 stationary alternatives. Nine had a listener, 27 looked around and 17 performed hand stretches. The earlier planner produced 71 fallback conversations without a listener. These counts apply only to blocked walks. A separately sampled presenter or speaker may still address the room.

## Other layouts and motion tradeoffs

The [60-room mixed panel](fast_human_attention.md#what-changed-in-furnished-rooms) retained 313 of 333 motions in both versions. Walks increased from 31 to 55. Seated, cycling, treadmill, yoga and pickup counts were unchanged. Gesture sequences with a recorded listener decreased from six to two as more people continued along their routes. The planner does not force someone else to stop so a walker can have a conversation.

A separate 96-room survey used a locomotion fraction of 0.66. Of 355 proposed walks, 154 had gestures and seven had a visible bystander to greet. The test stops fitting examples after the first four successful greetings, so it does not measure the population rate after clearance.

## Clearance and replay

A box around a diagonal route in a person's rest frame can grow substantially when enclosed again in room coordinates. The new broad test transforms each active bone's fitted bounds directly into room coordinates. On a disputed block the planner evaluates the actual blended skin matrices. A sparse sample can reject an obstruction early. Accepting a refined block requires the complete palette. Both the local and room boxes contain the motion, so the planner can use their common extent for spatial queries. Each interval shares its endpoint with the next. The solver checks adjacent intervals for walkers and every interval for stationary participants. It reserves the starting pose throughout the clip.

The rotated walking fixture checks 7,394,240 vertex positions across six blocks including holds, turns, shared endpoints and the final partial block. It checks both the broad and refined bounds at source keys and halfway between keys. The crossing fixture admits two time-separated walkers and rejects simultaneous use of the intersection.

The hand-stretch test samples eight fitted bodies. Across 320 poses, the measured face and forearm penetration into the dressed torso did not increase relative to rest. It also checks both hands, the head direction, planted feet, hand speed and continuity. The contact test samples the rendered garment geometry and cannot exclude every possible self-intersection.

## Moving furniture

The first implementation kept more walks but prevented some furniture from moving. A single bounding box around a walk included space the walker never entered. The planner now uses that box only to skip distant checks. A furnishing, its rider and any cargo must miss the person's rest pose and every occupied section, regardless of timing. The planner reuses the path sections recorded for camera placement.

| Dynamic room | Accepted mechanisms in 458 | More walking with whole-route boxes | Final 459 |
| --- | ---: | ---: | ---: |
| Hallway 93002 | 48 | 40 | 48 |
| Open office 93003 | 36 | 33 | 39 |

The final check preserved the mesh and pose fingerprints from the intermediate implementation. For each room, the non-camera manifest and all pose keys were identical with one fixed camera, four moving cameras with mixed resolutions, and two moving ceiling fisheyes. A separate 32-room occupied-chair test retained 1,112 accepted mechanisms out of 1,401 proposals.

## Optical replay

Four native software Vulkan replays checked three 320 × 320 exposures and a seek back. RGB, depth, semantic labels and joint positions reproduced exactly on rewind. The flow column counts valid pixels labelled as people with displacement over one pixel, taking the higher count of the first two exposures. It includes other people in the frame.

| Room | Activity | Person pixels with flow |
| --- | --- | ---: |
| Cafeteria 94301 | Actor 84 raises a hand, follows it with their eyes and lowers it | 9,435 |
| Hallway 93002 | Actor 76 walks along the corridor | 11,815 |
| Cafeteria 93013 | Actor 177 greets actor 163 with an open palm | 6,152 |
| Gallery 94300 | Actor 61 speaks to a stationary listener | 3,367 |

In 93013 the exported mid-gesture gaze was within 0.71° of the recipient at 2.10 m. A first attempt on one low-priority CPU core reached the 180 s room-load limit during lighting preparation. On two cores the whole test finished in 138 s under the same limit. The gallery RGB strip matched the 458 control byte for byte.

## Planning time

Both admission passes used the same process, with the order rotated across seeds. The table covers motion fitting after scene geometry was built. The test ran at low priority on one CPU core with optimization level zero for the project and optimized dependencies.

| Time over 24 rooms | Generator 458 | Generator 459 |
| --- | ---: | ---: |
| Median per room | 507 ms | 515 ms |
| Longest room | 1,225 ms | 1,035 ms |
| Total | 13.42 s | 12.74 s |

In an earlier run before the last implementation cleanup the totals were 13.07 s and 13.43 s. Both runs agreed on walk counts, accepted activity counts, fallback categories and total route metres in every room. Timing varied in both directions. These results support comparable CPU admission cost. Rendering throughput and performance during hardware training were outside this test.

The complete 60-room CPU test ran in 58.96 s for 458 and 58.36 s for 459 with the same two low-priority cores. The median motion fitting time rose from 374 to 392 ms, while the 95th percentile fell from 837 to 819 ms. These were separate runs, so the small wall-time difference is insufficient to establish a speedup. A one-core repeat of 459 produced the same recorded counts, walk and pickup selections, and exercise assignments.

## Reproducing the checks

Run `cargo test --locked --features human_motion --lib <test_name> -- --nocapture --test-threads=1` for the focused checks. Add `--ignored` after `--` for the room panels and optical tests.

| Test | Scope |
| --- | --- |
| `diagonal_walk_encloses_every_fitted_surface_including_between_keys` | Direct and blended bounds for a turning walker |
| `fitted_crossing_accepts_only_time_separated_walkers` | Delayed and simultaneous crossings |
| `walkers_protect_neighboring_sweeps_and_reuse_an_empty_aisle` | Occupied route sections and empty space inside a bend |
| `finalized_geometry_and_motion_are_seeded_independently_of_the_rig` | Room, object movement and pose consistency with one, four and two cameras |
| `blocked_walkers_respect_listeners_and_allowed_actions_across_clip_lengths` | Deterministic action selection, 40 to 1,200 frames |
| `waiting_gestures_follow_the_hand_and_preserve_the_dressed_body` | Dressed contact, gaze, hand speed and support |
| `furnished_shared_aisles_panel` | Three admission rules applied to the same 24 furnished rooms |
| `fast_furnished_room_panel` | 60 rooms including exercise stations and pickups |
| `furnished_passing_greetings` | A 96-room survey of potential greeting partners |
| `waiting_hand_rewinds_rgb_depth_flow_and_projected_pose` | Cafeteria 94301, actor 84, three distinct exposures and a seek back |
| `fast_walk_rgb_semantics_depth_and_pose_rewind_together` | Hallway 93002 |
| `passing_greeting_rewinds_rgb_depth_flow_pose_and_social_sightline` | Cafeteria 93013 |
| `standing_conversation_rewinds_rgb_depth_flow_and_listener_pose` | Gallery 94300 |

Set `ZEROVERSE_FAST_PNG` to a writable PNG filename for the optical test. It uses the same renderer as the [other motion captures](../human_motion.md#replaying-motion-in-a-furnished-room).
