# Procedural attention and pose clearance

Generator 457 and `capture-v498` use the admitted facial clock for eye shifts and a separate seeded track for standing turns. [Human motion](../human_motion.md#where-a-person-looks) describes the policy and limitations.

## What changed in furnished rooms

The CPU comparison ran the same 60 furnished room seeds under generators 456 and 457. The fixture covers hallway, coworking, conference, cycling, fitness and yoga layouts at seeds 93000–93005 and gymnasiums at 93000–93023. It uses one camera, up to eight motion participants, and an elevated floor-action weight in gymnasiums. This is a targeted exercise of the solver. Its frequencies should not be used to estimate the mix of a training job.

Both versions admitted 311 of 333 motion requests. Action counts, walker identities, pickup proposals and assignments, and exercise metadata agreed. Eight admissions were standing looks. Two moved the shoulder by more than 4 mm. The other six stayed below that threshold. The panel contained 220 moving heads with fitted eye charts and a facial clock. That count measures eligibility. Eye visibility also depends on scale, occlusion and camera pose.

A separate sweep produced 96 distinct yaw sequences across four standing poses and 24 settings per pose. All kept their feet planted. The largest head step at 20 Hz was 6.5°. Reading, preparation and clearance fallbacks retained both hands in place. The contact test sampled the dressed back on 12 wearers across 1,200 keys, including the previous and current turning motion. The probes found no penetration and detected a 20 mm positive control.

## Optical checks

Two fixed 320 × 320 conference portraits were rendered with software Vulkan and a fixed fill lamp. The control held only the iris charts at rest. The comparison counted person pixels with a linear colour difference above 0.003 in at least one RGB channel.

| Room | Actor | Changed pixels on three successive exposures |
| --- | ---: | ---: |
| 93006 | 48 | 225, 32, 182 |
| 93009 | 57 | 382, 389, 409 |

Depth and semantic buffers matched exactly. The tests also checked camera poses, calibration, human poses and an exact rewind. Separate standing and walking captures checked surface flow, projected joints and rewind in rooms 93003 and 93002.

## CPU cost and reproduction

On a fitted seated speaker, 420 anterior vertices took a median 11.3 microseconds to update. The median for the complete CPU skin update was 9.65 ms with the eyes held and 9.66 ms with animated eyes. Both paths used reusable hand and face matrices. This comparison excludes rendering and GPU uploads.

On 133 supported actors, the test evaluated every key and then compared it with the calculation that skips unchanged transforms, alternating order per actor. All body and per-limb bounds matched exactly. The two paths took 4.49 s and 4.24 s respectively in aggregate. These are local CPU test-profile measurements on two low-priority cores with the root package at optimization level zero. They do not establish a GPU capture or training throughput gain.

The first and last 60-room runs below exclude the extra bound comparison. Wall time covers the entire test, including the sampled room and camera. These are individual passes on a shared host. The intermediate build with the new motion and dense clearance took 59.1 s and its 95th percentile for admission was 884 ms. The final run showed no persistent increase in that tail. The measurements are too variable to infer a general speedup from the wall times.

| Metric | Generator 456 | Generator 457 |
| --- | ---: | ---: |
| 60-room wall time | 57.4 s | 55.1 s |
| Median geometry preparation | 437 ms | 400 ms |
| Median motion admission | 395 ms | 356 ms |
| 95th percentile for motion admission | 669 ms | 652 ms |

Run the following in the repository. The optional pose-bound comparison adds work outside the recorded room preparation timers.

```sh
cargo test --features human_motion --lib procedural_indoor::humans::activity::
cargo test --features human_motion --lib procedural_indoor::humans::eyes::
ZEROVERSE_CHECK_POSE_BOUNDS=1 cargo test --features human_motion --lib fast_furnished_room_panel -- --ignored --nocapture
cargo test --features human_motion --lib eye_chart_playback_cost -- --ignored --nocapture
ZEROVERSE_PORTRAIT_SEED=93009 ZEROVERSE_PORTRAIT_FILL=1 ZEROVERSE_FACIAL_PNG=eyes.png \
  cargo test --features human_motion --lib seated_gaze_changes_only_color -- --ignored --nocapture
```

## Full-take timing for supported people

Generator 461 (`capture-v502`) separates fast facial playback from the repeating motion of a seated person, bike, mat or treadmill. The full take determines expression time. The body's current and anticipated poses still follow its own cadence. Exercise users selected through furnishing motion also follow the same timing rules as those selected by fast human motion.

In a 31.95-second test, 96 face seeds produced 96 distinct blink sequences and 55 non-neutral first exposures. Across 21,504 pairs sampled exactly one body cycle apart, 18,228 pairs had different facial actions. Changing gesture cadence and starting phase left the facial actions unchanged. Eye direction can still follow a head turn.

For 59.95-second recordings with the fast cast fraction at zero and furnishing selection at one, the previous policy stretched a few repetitions across the entire take. These are sampled movement cycles, including partial pedal strokes, before clearance. The per-second rates were also checked in 7.95-second takes.

| Station | People | Mean cycles before | Mean cycles now |
| --- | ---: | ---: | ---: |
| Bike | 29 | 2.68 | 58.54 |
| Treadmill | 2 | 2.86 | 52.98 |
| Mat | 32 | 0.71 | 9.53 |

The panel used cycling, fitness and yoga rooms 93000–93005. There are too few treadmill examples to estimate a population distribution.

For one directly selected actor per action, 1,200 samples per take agreed with the previous body phase and every fitted skeletal key matched, including fingers. Across 17 sampled poses per actor, 8,245,323 dressed vertices stayed inside the actor's sweep. The clearance test bounds jaw and eyelid rotation by the distance to each pivot times the angular excursion, includes lip, brow and tongue translations, then sweeps the result with the fitted head. The runtime reuses one matrix array for the face.

The runtime test fixed a speaker's head and sampled eight consecutive returns to the identical body phase. The 21 joint positions matched on every return. The skin and eye charts changed on all eight and reproduced the first exposure on rewind and pause.

The CPU comparison used rooms 93000–93003 in conference, cafeteria, lecture hall, fitness, yoga and cycling layouts. It selected up to 16 actors for 320 source frames and used a single camera. Both generators admitted the same 114 seated people, 21 cyclists, one treadmill walker and 30 people on mats. The number with facial motion rose from 113 to 165. The 15,347 fitted body keys remained. This removed 7,673 per-key facial matrix arrays, about 6.56 MiB of cumulative matrix storage across the fixtures, before counting the new sparse event lists and playback scratch space.

On six fitted people from room 93006, 443,095 of 732,251 adjacent vertex assignments could reuse the last exact binding. Reconstructing the skinning palette yielded identical indices and palette order. Median time for the isolated lookup loop was 14.35 ms before reuse and 7.73 ms after, over six interleaved repeats per person. These measurements used one low-priority CPU core, an unoptimized root crate and dependencies built at optimization level 1.

The table covers the geometry build and motion admission timers summed across 24 rooms. Both arms used the same executable, alternating which generator ran first in each room.

| Timing | Previous policy | Full-take policy |
| --- | ---: | ---: |
| Geometry and admission before palette reuse | 51.81 s | 53.29 s |
| Geometry after palette reuse | 30.29 s | 32.15 s |
| Admission after palette reuse | 21.30 s | 22.31 s |
| Geometry and admission after palette reuse | 51.60 s | 54.47 s |

The full-take policy added 2.9% and 5.6% across the two comparisons. A second low-priority CPU core ran other checks concurrently. These timings exclude camera placement, playback and rendering. They support a speedup for the isolated lookup loop only.

Seeded conference portraits compared the animated speaker with an otherwise identical person holding their face at rest. Rooms 93006 and 93009 both reproduced RGB, depth, semantic pixels and poses on rewind. Gaze alone changed 40, 214 and 143 person pixels across three exposures of 93006 while depth and semantics stayed identical. The optical fixtures used software Vulkan at 320 × 320. The second speaker used the optional fill light.

The cycling, treadmill and mat captures used seed 93000, with the same 320-frame policy. All three reproduced RGB, depth and semantics exactly on rewind. Recorded joint positions used the same fitted movement as the equipment. The cyclist's shoulders moved 16.4 mm with the hands fixed on the grips. The treadmill walker's fingers travelled 285 mm and the mat user's shoulders moved 238 mm during a hip hinge.

```sh
for fixture in cycle belt mat; do
  ZEROVERSE_SUPPORT_FIXTURE="$fixture" \
  ZEROVERSE_SUPPORT_MOTION='{"engine":"procedural","fraction":1,"max_actors":16,"frames":320,"locomotion_fraction":0}' \
  cargo test --lib --features human_motion supported_people_move_in_rgb_and_registered_pose_steps -- --ignored --nocapture
done
```

Run the following tests with `cargo test --lib --features human_motion`. The last two require `-- --ignored --nocapture --test-threads=1`.

- `temporal_face::` checks timing, reproducibility, equipment and clearance.
- `revisiting_the_same_body_phase` checks seeking with a stationary head.
- `paired_seating_and_exercise_admission` compares adjacent generator versions on the same furnished rooms.
- `paired_fitted_palette_replay` compares per-vertex palette indices and lookup times.

## Attention at the boundaries of free motion

With generator 462 (`capture-v503`), a short recording samples an ongoing performance. The face and the standing glance use separate seeded offsets. The same speech events drive mouth motion and the emphasis of head turns. The solver fits these motions before accepting the dressed body's sweep. No extra skeleton frames, network inference or camera draws are required. Older recordings keep their original timing.

The short-clip test compares all 40 source keys of 512 takes with the corresponding interval of a longer recording. Among 256 speaking actors, 181 had facial activity at the first key and 192 at the last. Among 256 listening actors, the counts were 110 and 153. Blink closure exceeded 50% for 18 of the 512 actors at the first key and 18 at the last. The expression test covers facial actions before projection or occlusion.

For near work, the gaze test measures the angle between the actual line of sight and the actor’s fitted work point. The control uses the same head movement and eye offsets with the work point moving with the head. Only free actors with fixed wrists and a near target use the correction. Task contact, walk routes and prop timing still come from the body clip.

Twelve reading and preparation poses, sampled at all 160 keys and the 159 midpoints between them, gave 3,828 comparisons. Mean angular error dropped from 4.55° to 1.89°. The arms remained at their fitted positions. With a stationary head and a distant target, 78 of 96 eye tracks began away from their resting direction and 77 ended away from it. Both counts were zero under the previous policy.

The standing and walking panel uses 48 motion seeds for each of four fitted poses. Facial activity was present at 113 of 192 first keys and 96 last keys. Among 48 speakers, ten were already marking speech with the head at entry and seven were still doing so at the end. The largest standing look step was 5.99° per 20 Hz source frame. The tests compare all leg keys against generator 461 and also compare the entire walking skeleton, head and arm contacts where applicable.

### CPU cost and clearance

Skinning reuses a 512-entry local table of 16-bit palette indices during each person's mesh fit. A candidate has to match all four joints and weights. Collisions fall back to the original map. Six fitted people in Conference room 93006 produced 732,251 assignments. The table found 677,253 exact repeats (92.5%) versus 443,095 (60.5%) using only the preceding binding. Every index and the full palette order matched. Over six interleaved repeats per person, median lookup time per person changed from 6.95 ms to 3.97 ms. The measurements used one low-priority CPU core with the root test crate at optimization level zero. These figures cover the lookup loop alone.

The room comparison alternates generator order across four layouts (OpenOffice, Hallway, Gallery and Coworking) using the same furnishings at seeds 93000–93003, one camera and a 0.52 locomotion fraction. Both versions accepted the same 54 free actors, including 23 walkers, with identical action assignments. The number with a non-neutral facial action rose from zero to 34 at each boundary. All 25,860,428 moving dressed vertex positions evaluated across both versions and both endpoints stayed in the recorded reservations within a 0.03 mm numerical tolerance.

The initial single pass on CPU 8 measured 19.40 s versus 20.10 s for geometry and admission combined. A second run on CPU 2 repeated each comparison in the opposite order on the same room before moving to the next one. Each policy went first once per room. The full fast motion records matched on each repeat. The totals below cover both orders.

| Wall time across 32 room builds per policy | Generator 461 | Generator 462 |
| --- | ---: | ---: |
| Geometry build | 23.478 s | 23.785 s |
| Motion admission | 14.069 s | 14.053 s |
| Combined | 37.546 s | 37.839 s |

Combined time went up 0.78% across both orders. Both arms use the current binding cache. These timings compare motion policies in a single executable and exclude rendering and training. A separate replay of a fitted speaker measured a median 15.3 µs to update 420 eye texture coordinates.

### Optical replay

The native software Vulkan checks used a standing turn in OpenOffice 93003, a speaker and listener in Gallery 94300, a walk in Hallway 93002 and a seated portrait in Conference 93006. The standing test picks the interior frame with the greatest shoulder displacement from the first captured pose, then visits the final key and rewinds. It observed 3,927 changed silhouette pixels and 17,712 changed RGB pixels. The free actors reproduced RGB, depth and semantic planes exactly on rewind, and the exported joint sequences agreed with the fitted clip. The seated portrait strip matched the generator 461 strip byte for byte.

Run the CPU and rendering checks with the following commands. The rendering fixtures require a Vulkan adapter.

```sh
cargo test --lib --features human_motion -- ongoing_expression free_attention_is_in free_actors_can_hold near_work_stays
cargo test --lib --features human_motion -- --ignored --nocapture --test-threads=1 \
  paired_free_attention_admission paired_fitted_palette_replay
cargo test --lib --features human_motion -- --ignored --nocapture --test-threads=1 \
  standing_look_rewinds standing_conversation_rewinds fast_walk_rgb_semantics_depth_and_pose \
  seated_expressions_change_first_surface
```

## Standing exercise and rhythmic motion

Generator 463 (`capture-v504`) uses the fitted shoulder and elbow frames for standing stretches and sways. Generator 462 uses the earlier wrist targets. Both paths run in one test executable, with the room's generator version selecting the solver.

The comparison uses 24 fitted people across four initial poses, both lead sides and 160 source keys per movement. At the top of each cadence range, the largest displacement in one 50 ms step among the tested hand, wrist, elbow, knee and head landmarks was 12.7 cm for stretching and 14.5 cm for swaying. The shoe bindings stayed fixed. A separate clothing fixture checks the face, forearms and thighs against the dressed torso at every source key of both movements.

| Fitted-body check | Generator 462 | Generator 463 |
| --- | ---: | ---: |
| Stretch with left and right wrist heights differing by over 8 cm relative to their shoulders at some point | 0/24 | 24/24 |
| Stretch retry cutting total hand travel by at least 15% | 24/24 | 24/24 |
| Sway retry cutting total hand travel by at least 15% | 0/24 | 24/24 |

The room comparison isolates each prompt in turn, with walking disabled. Four seeds (93000–93003) in each of OpenOffice, Gallery and Coworking use density 0.65, human density 0.85, one camera and up to eight motion participants. The same furniture and people are used in each pair. Each solver admitted 28 of 32 stretches and 29 of 32 sways. A smaller movement was needed for one stretch under each policy and for two sways with the new policy. Some individual assignments changed. Ordinary scenes mix several prompts.

The CPU timing fixture alternates the old and new solver, discards two warm-up pairs and reports the median of 16 pairs. One local run on the same fitted body measured the following times. The main crate used test opt-level 0. This isolates construction of the body poses, excluding mesh building, face animation, scene admission and rendering.

| Movement | Source keys | Generator 462 | Generator 463 |
| --- | ---: | ---: | ---: |
| Stretch | 160 | 1.00 ms | 0.90 ms |
| Stretch | 1,200 | 7.89 ms | 6.97 ms |
| Sway | 160 | 1.02 ms | 0.91 ms |
| Sway | 1,200 | 7.97 ms | 7.04 ms |

Full-room motion admission now reserves the exact number of collision triangles and reads the architecture in its existing room coordinates. Object vertices still go through their individual transforms. A local query for a door or other mechanism retains its regional filter.

On one low-priority CPU, a new–previous–new comparison held the motion solver fixed at 463. The 24 room and prompt combinations took 10.08, 10.23 and 9.73 seconds in `motion::prepare`. The two runs with the new collision builder averaged 3.1% less time than the intervening control. Peak process RSS was 548, 559 and 540 MiB, respectively. Admission counts matched the control in every room for each action. With the new builder, motion preparation averaged 9.86 seconds for the 462 solver and 9.91 seconds for 463. The difference is small relative to run-to-run variation. These timings exclude geometry construction, rendering and the training loop.

The native software Vulkan replay uses OpenOffice 93003, actor 111 and a 320 × 320 inspection view. Each action changes the silhouette, color and optical flow. The captured joints agree with the fitted clip within 1 mm. Seeking to the first exposure reproduces RGB, depth and semantic labels exactly. The walking and standing glance control galleries also match the previously saved PNGs.

```sh
cargo test --lib --features human_motion -- fast::tests::rhythm dressed_torso_and_shoulders full_room_collision_mesh
cargo test --lib --features human_motion -- --ignored --nocapture --test-threads=1 \
  rhythm::paired_standing_ standing_stretch_rewinds rhythmic_sway_rewinds
```
