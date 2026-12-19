# Optional indoor human motion

Enable **Scene → Dynamic scene** or pass `--dynamic-scene` to animate an indoor room. Kiosk enables this preset automatically. It selects fast procedural motion for 95% of eligible people, up to 12 per room and subject to clearance. Dynamic kiosk uses a population density of 0.55 unless the caller supplies one. **People → Human motion** controls the engine and actor budget.

The preset admits up to 48 independent mechanisms. Moving chairs, carts and loose items have an 85% chance to pause and retrace their cleared path. A short chair or hand-held adjustment can include a smaller second movement. Seated riders and cart contents follow their support. Among moving blinds, curtains and projection screens, 90% pause and reverse their draw. The Studio controls **Return after repositioning** and **Window covering return** set these probabilities. Screen changes, dimming and RGB sensor effects have independent controls.

In Rust, set `BevyZeroverseConfig.dynamic_scene` or `GenConfig.dynamic_scene` to `true`. Omitted policy fields inherit the preset. For example, `--dynamic-scene --human-motion '{"engine":"ardy"}'` selects the optional model, and `--kiosk --human-motion false` keeps people still while furnishings move. Set `--indoor-motion false` to disable furniture, screen and light changes. Standard captures use static room contents by default. Explicit human policies outside the preset retain their existing engine selection.

### Measured motion in fixed cameras

Two stationary 128 × 96 cameras observed each of six furnished rooms over an eight-second smoothstep traversal. The comparison used the same twelve camera poses and calibrations in all three runs. At eight one-second intervals, it summed valid forward optical-flow lengths over the source image, capped each length at 24 pixels and divided by the total pixel count. This measures the projected movement of surfaces independently of camera travel, light changes and sensor effects.

| Preset | Population density | Mean pixel travel per interval | Pixels moving over 0.5 px |
| --- | ---: | ---: | ---: |
| Previous dynamic | 0.25 | 0.1013 | 2.30% |
| Dynamic | 0.25 | 0.2038 | 3.57% |
| Dynamic kiosk | 0.55 | 0.2556 | 3.76% |

The pooled increases were **2.01×** and **2.52×**. At equal density the individual ratios ranged from 1.02× in the hallway to 3.33× in the coworking room. The other programs were open office, conference room, cafeteria and lecture hall. A camera can still look at a quiet part of an active room.

Run `cargo test --features human_motion --lib dynamic_preset_increases_visible_motion -- --ignored --nocapture` on a native Vulkan adapter to reproduce the comparison. Setting `ZEROVERSE_MOTION_REVIEW_SEED=84007` also saves synchronized RGB frames and a semantic breakdown of the open-office flow under `out/dynamic_activity`.

## Fast procedural motion for JIT capture

```sh
cargo run --bin bevy_zeroverse -- --scene-type procedural_indoor \
  --indoor-seed 93000 --indoor-human-density 0.85 --num-cameras 2 \
  --playback-steps 3 --playback-step 0.25 \
  --human-motion '{"engine":"procedural","fraction":1,"max_actors":6,"frames":160,"locomotion_fraction":0.65}'
```

The room seed determines the cast, routes, cadence, gestures and handedness. The pose solver evaluates each person on a 20 Hz timeline. Cameras sampling the same instant share that pose.

### Walking, stopping and turning

Walkers look into turns 0.24–0.80 seconds ahead, widen their steps at corners and keep the supporting shoe planted as its knee takes weight. A slow pace gives shorter steps and a smaller arm swing. At a stop the walker gathers their feet and lets their arms settle. They can shift stance during a longer pause before setting off again.

From generator 458, two fast walkers can use the same aisle at different times. For each quarter second of the clip, the planner checks the other walker's dressed body throughout that interval and the neighboring intervals. It also reserves both starting poses throughout playback. Camera placement and furnishing motion still respect the entire paths. This rule applies only to free walkers on the same room clock.

Generator 459 measures each walking interval directly in room coordinates. Turning a corner no longer reserves the empty space inside the bend for the entire clip. Stationary participants, moving furnishings, riders and cargo must clear the starting pose and every section of the route. The planner keeps the original travel distance, timing and waypoints when a walk fits. See the [crowded room comparison](qualification/walking_clearance.md).

Each actor's `walking_form.carriage` contains the sampled gait parameters. Older manifests can omit the fields introduced in later generators.

| Field | First generator | Motion |
| --- | ---: | --- |
| Base carriage | 398 | The pelvis turns with the leading foot and shifts toward the supporting leg. The shoulders rotate the other way. Arm swing can be asymmetric. |
| `response` | 399 | Knee loading, delayed arm reversal and lean through turns. One or both forearms can stay near the waist. |
| `footwork` | 400 | Cadence, step length, individual shoe angles and heel lift. The airborne sole reaches peak clearance in the first half of its swing. |
| `balance` | 401 | Weight transfer before a foot lifts, settling and restarting, chest anticipation and wrist follow-through. |
| `pace_response` | 402 | Measured route speed drives shoulder swing, elbow bend and torso pitch. A free arm opens on the backswing and flexes on the return. |

### Gestures and passing greetings

At default prompt weights, about half of proposed walkers gesture. They can wave while the other arm swings, point, present a palm or briefly use both hands to describe a width. Gesture timing follows distance travelled. When an outstretched arm meets an obstacle, admission tries the walk with an ordinary arm swing. Set `prompt_sampling.gesture` to zero for ordinary walking throughout.

A walker can look toward a stationary person along the route, greet them with the nearer hand and return their gaze to the path. Standing speakers and greeters can also hold a listener's gaze. A fixed target excludes someone who could walk away or roll with a chair.

From generator 460 a walker can also acknowledge an approaching walker whose movement has already cleared the room. The planner looks for an opening between neighboring gestures when both people are moving and can see each other. It checks the furnished sightline as both endpoints move. Neither person changes route, speed or foot placement for the greeting. The recipient keeps their existing movement and may keep walking without replying. Another moving person or prop can still briefly obscure a sightline.

When a pronounced wave has no visible recipient, walkers more often make a smaller motion or glance down and flex their fingers. Some broad waves remain in populated rooms. A gesture without a recorded recipient does not imply that someone is in sight. See the [walking interaction checks](qualification/walking_encounters.md).

When a walk is blocked, the planner first tries the same route with ordinary arm swing. From generator 459, a fallback conversation needs a visible listener. With no listener, the person can glance around or bring a hand into view, turn the wrist and flex the fingers. The manifest keeps `proposed = "walk"` and records the realized `look` or `reach` action. The hand movement uses the `hand_stretch` stroke. The gesture weight controls conversation and hand movements, while the idle weight controls glances. Setting either weight to zero excludes its fallbacks.

The actor's `gestures` record contains the stroke times, lead hand and reach. Its other fields describe how to replay the movement.

- `passing_greeting` identifies the stroke and its recipient. For a moving recipient, `moving_head_local_m` stores nine samples of their fitted head position in metres in the greeter's original local frame. Four intervals cover the time from 0.30 s before the stroke to its midpoint, and four more end 0.10 s after the stroke. The midpoint equals `listener.head_local_m`. A stationary recipient only needs that single position.
- The top-level `listener` on a gesture sequence identifies a standing speaker's or greeter's gaze target.
- `strokes[].wave_arc` sets the starting direction, inclination and cadence of a wrist, forearm or raised-hand wave. Its `rhythm` varies the speed and amplitude during the stroke. A positive `finger_roll` curls and reopens the fingers index-first, a negative value starts at the little finger, and zero or omission keeps an open palm. The thumb stays open.
- `finger_expression` sets the strength of the fitted hand shape. Each digit has two skinning pivots. Speakers and walkers can count two or three fingers, trace an oval or beckon. A point extends the index while the other fingers curl. A measuring gesture opens both hands.
- `strokes[].carry_into_next` lets a speaker keep one hand ready between nearby conversational strokes or pass the emphasis to the other hand. Longer pauses let both arms settle.

Visible skin and clearance use the same transforms. Capture exports 21 body landmarks. Earlier takes replay with the gait and hand behavior recorded in their manifests.

### Standing, seated and exercise activities

Standing people can look, converse, wave, reach, stretch, sway or bend. In gyms, a person can lift a loose ball with both hands and return it to the floor. The ball keeps its instance ID throughout.

From generator 463, fast standing motion uses the person's fitted arm lengths and stance. `prompt_sampling.exercise` can produce an overhead stretch, a chest opening or a forward reach. The arms can alternate or rise together, with a delay and a different reach on the supporting side. `prompt_sampling.dance` produces a rhythmic weight shift with knee bends and opposing hip and shoulder turns. Both movements keep the shoes planted.

`energetic_fraction` controls how often the sampler draws a faster base cadence. Stretches use 0.105–0.19 Hz or 0.17–0.26 Hz and sways use 0.34–0.66 Hz or 0.62–0.90 Hz. Timing and effort vary slightly within a take. A clearance retry keeps the rhythm and reduces the movement. People still assigned to a kitchen worktop can look around or reach. Someone staged into an aisle can use the full standing repertoire.

Standing bends and floor reaches shift weight over the planted shoes. A person can hinge at the hips, lower into a squat or combine the two. The reaching hand aims beside its shoe while the other arm balances the movement. Bends stop higher than floor reaches. Each effort samples a leading hand, target height and offset, descent time, hold and recovery. The fitted arm length and stance determine how far the pelvis lowers. Clearance uses the fitted fingers’ extent beyond the hand landmark. These efforts are recorded in `fast_human_motion.actors[].floor_motion`. The existing `prompt_sampling.floor` weight controls their frequency and also permits two-handed pickups near loose balls.

In fast mode, the fitted skin and clothing follow the pelvis, waist and rib cage through their own bone weights. The collarbones follow the chest as the arms move, and the base of the neck follows the upper spine. For a low reach, a person with a narrow standing pose can plant the shoes farther apart. Both soles stay fixed through the descent and recovery. The solver tests the fitted thighs against the clothed rib cage and shortens the reach when the person cannot get closer to the floor. A clearance retry reduces the extent of the same movement. The elbows bend relative to the shoulders and the head turns within a limited range toward the working hand. Long rear locks are fitted to the dressed back when the body is built. Roots follow the scalp and the nape blends into the torso using the same stored weights in procedural and learned playback.

Seated people can nod, glance down at a desk, explain with their hands or indicate to one side. The probabilities depend on whether the person is working, talking or listening. The fitted elbow constrains the reach, and supported palms stay planted. Enabling chair motion lets a seated person travel with a rolling chair.

At shared tables, a participant can rest either hand or both hands over their thighs. In an animated meeting, a sitter can turn toward someone at the same table or glance down, hold their gaze, then turn back. The head leads a small turn from the waist when there is space. A planted palm, a tightly folded sleeve or a close chair back can limit the turn to the neck. The room records the fitted movement in `supported_activities[].table_attention` on the same seekable clock as the arms. If a full reach is blocked, the sitter can gesture from a fixed elbow or switch to the free hand. Each alternative goes through the same clearance checks.

Mat users can reach overhead, bend sideways, turn the trunk, lower into a chair pose, hinge at the hips or transfer weight between their feet. The last three movements include a hold and recovery, sized to the fitted leg lengths and stance. Both shoes stay planted. The room records the choice in `supported_activities[].mat_flow`.

Cyclists transfer weight through the shoulders in time with the actual crank stroke. The saddle, both grips and the feet on the pedals stay fitted. A short rocking stroke produces a smaller lean. Treadmill walkers swing the arm opposite the advancing foot and flex the fitted elbow, including on inclined belts. The seeded effort affects cadence and upper-body excursion. A rider or walker can look ahead, down or to one side and hold that sightline across strides. The manifest records effort and attention in `supported_activities[].cardio_form`. When an obstacle blocks the upper body, admission retries the fitted station movement and records the motion that cleared.

Each selected chair, mat, bike or treadmill user starts at a seeded point in their movement cycle. Even a single-instant capture can sample a person mid-gesture or mid-stride. In the room manifest, `supported_activities[].start_cycle` is a fraction in `[0,1)`. Person and equipment use the same clock at the first exposure and after a seek. Earlier recipes with no `start_cycle` begin at the fitted pose.

Fast-mode chair occupants can use either one seated action (`seated_gesture`) or a pair of gestures with a pause between them (`seated_phrases`). Speakers might beckon with curling fingers and then count or indicate a width. A listener can raise a hand to ask a question. The second gesture can pass to the other hand when it is free. A small, separately sampled head turn and nod continue through the pause while the hands rest. A palm fitted to a desk keeps its contact, and a tight space can limit movement to a wrist and fingers. The paired gestures have a seeded period of 4.5–7.2 seconds. They are more frequent for speakers than for people working at a desk, and their selection responds to `prompt_sampling.gesture`. Standing people can also raise a hand, and both standing people and walkers can beckon.

At shared tables the furnishing-motion sampler also draws from the seated role repertoire. When fast human motion is enabled, these additional sitters use the same source duration as the fast cast. A long take contains more gestures at the sampled cadence. The planner can admit a shorter full-arm stroke before trying an elbow or wrist gesture. A headrest can hold the head still while the free arm continues. Each realized movement is tested against the chair, table and nearby occupants.

Starting with generator 461, an exerciser chosen by furnishing motion in a fast take uses the same cadence, starting phase, effort and movement as a member of the fast cast. A longer recording contains more repetitions. The two settings still select people independently, and both respect the fitted station and its clearance.

With generator 436, procedural standing and walking actors and animated chair occupants record a seeded `facial_motion` program. It layers blinks, independent left and right brow movement, and brief changes of expression on the fitted face. Conversational roles can open the jaw and round or spread their lips in short syllabic bursts with pauses. The eyelids rotate about the individual’s eye centres, and lip colour and facial hair follow their underlying skin. Eye globes and spectacle frames move with the head. Facial deformation shares the body’s playback, clearance and skinned surfaces, so seeking a time recovers the same RGB, depth and body pose. Static people retain their sampled resting expressions.

In fast takes from generator 461, seated people and exercisers have a separate, seeded expression timeline. An arm gesture or pedal revolution can repeat while the eyes, brows and mouth continue through the take. A seeded lead-in lets the first exposure catch an expression in progress. Mat, bike and treadmill users breathe with subtle lip movement. Higher cardio effort increases its rate and range. Exercise does not generate speech.

For replay, use the room’s normalized trajectory progress and the full source duration `(fast_human_motion.frames - 1) / 20` seconds. On seated actors `facial_motion.seconds` still records the gesture period. On exercise actors it records the source duration. Gaze can anticipate a head turn across a cycle boundary. A headrest can hold the head still while the eyes move. If facial clearance fails, the planner can retry without facial motion. Older recordings and scenes without a fast take keep the previous clocks. See the [timing, clearance and replay checks](qualification/fast_human_attention.md#full-take-timing-for-supported-people).

Starting with generator 462, free actors in fast mode can enter or leave the recording mid-blink, mid-expression or mid-glance. Speakers can be partway through a nod. A standing look can already include a small shoulder turn. People working at a surface keep their arms in place during a look. The sampler advances a few seconds of seeded events before the first pose and lets phrases finish beyond the last exposure. It still stores exactly the requested number of body keys. Walking and pickup contacts stay on the original route and object clocks. During a look with both wrists fixed, the eyes can compensate for the head turning away from a near work point. See the [motion and replay measurements](qualification/fast_human_attention.md#attention-at-the-boundaries-of-free-motion).

Generator 437 adds upper and lower incisors, canines and first premolars fitted behind each wearer’s lips. The upper arch follows the skull. The lower arch and tongue follow the jaw, with a separate lift at the tongue tip. New speech tracks blend closed lips, rounded and spread vowels, and tongue-tip gestures between pauses. The shapes are procedural and have no associated audio. Enamel, gum, tongue and lining use distinct regions of the existing lip colour and roughness maps. The portrait records the oral appearance under `complexion.pigment.lips.oral` and the motion records `facial_motion.articulated`.

The nominal upper central incisor, lateral incisor and canine widths are 8.5, 6.7 and 7.5 mm before fitting to the wearer. The sampler varies individual crown proportions, arch curvature, overjet and the amount of upper incisor visible at the lip seam. The nominal widths lie within reported adult measurements. [Maxillary anterior tooth measurements](https://doi.org/10.2147/CCIDE.S551820)

### Where a person looks

Generator 458 can turn standing people toward a nearby conversation partner after furnishing the room. They may stand at an angle to each other and turn their heads the rest of the way. A seated listener keeps their fitted pose. The planner checks the sightline against the room boundary, structural obstacles, furniture and other people. A free stance facing nearby bare wall space can turn back into the room. Windows, displays and task poses can still attract attention.

Fast motion chooses listeners after staging walkers. A partner from the initial layout may leave to walk, so a conversation pose does not guarantee a recorded listener. Fast speakers can emphasize individual remarks with a nod, a lift or a slight side tilt. These movements share the facial expression clock and go through fitted skin clearance before capture.

Starting with generator 457, the fast solver uses the existing `prompt_sampling.idle` weight for standing looks. A person turns toward a succession of directions and pauses for different lengths of time. On free stances the shoulders can follow the neck by 90–200 ms. Reading, preparation, surface contacts and shortened clearance fallbacks keep the hands planted. The fitted movement goes through the same dressed-body clearance checks as other actions.

For people with animated faces and fitted eye charts, the accepted `facial_motion` clock drives short shifts in fixation. Both eyes converge on one point. The eyes can lead the next head turn by 100–180 ms, with smaller excursions for close work. The saved action, actor and source time determine the gaze across cameras and seeks. Eye shifts use the motion clock. They do not independently select an object to look at.

Eye movement changes the iris texture coordinates on the existing eye mesh. Depth and surface flow still describe geometry, so iris pigment can move relative to that flow. Static people, held heads and older room manifests retain their fitted fixation. Use `capture-v501` for generator 460, `capture-v500` for 459, `capture-v499` for 458 and `capture-v498` for 457 when comparing these frames to older datasets. See the [eye and shoulder checks](qualification/fast_human_attention.md) and [standing conversation and shared aisle tests](qualification/standing_conversations.md).

### Replaying motion in a furnished room

Run `cargo test --lib <test_name> -- --ignored --nocapture` on a native Vulkan adapter. Set the corresponding environment variable to an output PNG path to save a chronological strip of RGB exposures. The tests also check the rendered and annotated pose after seeking.

| Room | Test name | RGB output variable |
| --- | --- | --- |
| Cafeteria 94301, blocked walker | `waiting_hand_rewinds_rgb_depth_flow_and_projected_pose` | `ZEROVERSE_FAST_PNG` |
| Gallery 94300, speaker and listener | `standing_conversation_rewinds_rgb_depth_flow_and_listener_pose` | `ZEROVERSE_FAST_PNG` |
| Open office 93003, standing turn and shoulder follow | `standing_look_rewinds_rgb_depth_flow_and_projected_pose` | `ZEROVERSE_FAST_PNG` |
| Hallway 93002, stop and restart | `walking_restart_rewinds_rgb_depth_flow_and_projected_pose` | `ZEROVERSE_FAST_STRIDE_PNG` |
| Gallery 93006, two passing walkers | `moving_greeting_rewinds_both_walkers_and_their_sightline` | `ZEROVERSE_FAST_PNG` |
| Cafeteria 93001, looking at a moving hand | `walking_hand_rewinds_rgb_depth_flow_and_projected_pose` | `ZEROVERSE_FAST_PNG` |
| Cafeteria 93013, passing open-palm greeting | `passing_greeting_rewinds_rgb_depth_flow_pose_and_social_sightline` | `ZEROVERSE_FAST_PNG` |
| Conference room 93006, moving eyes above a fixed-gaze control | `seated_gaze_changes_only_color` | `ZEROVERSE_FACIAL_PNG` |
| Conference room 93006, facial motion and matched held-face control | `seated_expressions_change_first_surface_rgb_and_depth` | `ZEROVERSE_FACIAL_PNG` |
| Conference room 93006, seated exchange | `seated_exchange_skin_and_pose_seek_together` | `ZEROVERSE_SEATED_STRIP` |
| Conference room 93001, two participants at the same table | `meeting_participants_move_and_rewind_at_the_same_exposures` | `ZEROVERSE_MEETING_STRIP` |

The facial portrait compares neutral, blink and speech exposures with a matched held-face control. These columns show expression peaks and can occur in any time order. For the facial portrait, set `ZEROVERSE_PORTRAIT_SEED=93009` for a second verified speaker. Set `ZEROVERSE_PORTRAIT_STRIP` to a PNG path and `ZEROVERSE_PORTRAIT_CENTER=speech` to capture a 33-frame sequence around a spoken gesture. The default strip is centred on a blink. For a controlled lighting comparison, `ZEROVERSE_PORTRAIT_FILL=1` adds a fixed neutral lamp to this test.

Set `ZEROVERSE_MEETING_SEED=93009` for a speaker and listener. Each row follows one participant from a fixed camera, with both cameras exposing at the same instants.

### Configuring capture and clearance

The standard native and WebAssembly builds include this CPU solver. It prepares the fitted skin and checks motion against the furnished scene once. All cameras share the actor mesh evaluated at a given scene time. For a localized gesture, playback reuses stationary vertices and their bounds. GPU JIT capture uses its ordinary render and tensor transport, including fused WGPU and CUDA IPC workers. Set `GenConfig.human_motion` or `CaptureSpec.scene.human_motion` to the same JSON. Request multiple distinct capture instants with `playback_steps` and `playback_step` to observe motion.

- `fraction` and `max_actors` select the cast. With a metric room duration, fast motion samples the nearest supported 20 Hz source length. Four seconds selects 80 poses and eight seconds selects 160. Walking routes, gestures and exercise cadence use this length. Poses interpolate between source frames at capture time.
- `human_motion.frames` sets an authored source length. Supplying it opts out of automatic fitting unless `fit_room_duration = true` is also supplied. With no metric duration the default is 160 poses. The supported counts are multiples of four from 40 to 1,200, spanning 1.95 to 59.95 seconds at native speed. Outside that range the nearest supported take is retimed across the room. For a short observation of real-time movement, use a temporal clip within a longer room timeline.
- `locomotion_fraction` sets how often eligible standing actors try a walk. `travel_distance_m` bounds total travel, `sequence_fraction` controls mid-route pauses, and `energetic_fraction` varies stride length and the share of higher-effort cardio participants. Under `prompt_sampling`, the gesture, exercise, dance, floor and idle weights control standing actions.
- In courtyards the fast sampler also considers the fitted seat. At intermediate walking shares a diner is more likely to stay at the table than a visitor resting on a bench. Tablemates can leave individually. People who stay are eligible for gestures. Setting the effective walking share to 1 requests a route for every selected visitor who can walk, and 0 keeps everyone in place.
- Clearance can shorten a gesture or replace a walk with a standing action. With `strict: true` the generator rejects rooms where a selected person has no admissible movement. The manifest records realized actions, routes, support IDs and pickups in `fast_human_motion` and `supported_activities`. The human motion report lists admitted actor IDs and rejections. RGB, depth, semantics and the 21-landmark pose export use the same playback instant.

## ARDY text-conditioned motion

The ARDY mode uses the registry releases of `burn_ardy`, `burn_llama`,
`burn_human_inference` and `burn_human_motion` (0.2.0). ARDY and Llama use
digest-pinned model loaders. The studio UI in the companion Bevy plugin is optional.
The [batch-fix upgrade review](human_motion_registry_upgrade.md) records the new
version requirements, serial/batch checks and registry transition validation.

```sh
cargo run --features human_motion --bin bevy_zeroverse -- \
  --scene-type procedural_indoor --indoor-seed 13 \
  --indoor-density 0.35 --indoor-human-density 0.7 --num-cameras 2 \
  --playback-mode ping-pong --playback-speed 0.167 \
  --human-motion '{"fraction":0.7,"max_actors":4,"frames":120,"batch_size":2}'
```

Outside the dynamic preset, an explicit policy that omits the engine field selects ARDY. Within the preset, specify `"engine":"ardy"` to select it. Authored text prompts and explicit actor waypoints use this engine. A positive ARDY policy requires the optional `human_motion` Cargo feature. A zero fraction with no trajectories requests no inference. The Studio controls expose
the moving fraction, navigation fraction, actor limit and **ARDY generation
parameters** in feature-enabled builds: diffusion steps (1–10), clip frames
(40–1,200 at 20 Hz), history frames (0–160, multiples of four), text and trajectory
guidance (0–10), dense path conditioning, batch size and retry limit.
Defaults remain 10 steps, 80 history frames, text guidance 2 and trajectory guidance 3.
Ten steps is the published model's maximum; increasing guidance is not a general
motion-quality improvement. Clip duration and viewer trajectory traversal time
are separate. Once plays a clip forward and holds the last frame. Ping-pong,
Sine and the easing presets play the clip in both directions.
**Play once at model speed (20 Hz)** restarts the active generated clip with a linear
forward timeline lasting `(frames - 1) / 20` seconds. Dynamic Studio previews
use linear ping-pong playback, one full path per room duration. With no metric
duration, a default take plays in eight seconds per leg. Kiosk uses smoothstep
over the same leg duration. An explicit viewer speed overrides both defaults.
The dataset sampler seeks directly to each requested time.
Generation settings apply only with **Regenerate / R**. Editing a motion-policy slider leaves the current
scene and inference job intact. Camera gizmos and bounding boxes have independent
checkboxes; rejected motion requests expose their reasons in the inspector.

The JSON policy also works in native/Python config and as a percent-encoded
`human_motion` browser query parameter. Build the WebGPU viewer with
`--target wasm32-unknown-unknown --no-default-features --features web,human_motion`.
Motion inference requires WebGPU; it does not run on WebGL2. Use HTTPS or
localhost. Model residency requires a capable GPU, as documented by burn_human.

## Planning and time

`human_motion::planning` is independent of rendering and model initialization.
The requested fraction is a deterministic quota of eligible people, capped by `max_actors`
(1–16). With the default prompt weights, `locomotion_fraction` (0.85) assigns
that share of selected actors to walking. The room seed resolves fractional
counts, including rooms with one walker candidate. The same assignment stages
the walker in free space after furnishing and gives them a walking route.
Other people can gesture, exercise or use their original seat. Explicit actor
paths keep their original placement. Fitted cyclists, treadmill walkers and mat users retain their station contacts. The people policy can animate exercises within its remaining actor budget. With furnishing motion enabled, `supported_person_fraction` controls support-bound clips. Learned trajectories take priority for their selected actors. An explicit walking path targeting an installed exercise participant returns a placement error. Cameras are placed against the staged people.

**Longer walks.** In Studio, choose **People → Human motion**, set the clip
length under **Motion model & quality**, then set the minimum and maximum walking
distance. The native equivalent for a 24-second clip with 8–15 m of travel is

```sh
--human-motion '{"frames":480,"fraction":1,"locomotion_fraction":1,"travel_distance_m":[8,15]}'
```

`travel_distance_m` measures horizontal distance along the whole route, including
turns. The default upper limit is **15 m**. The 1.2 m lower limit allows a
two-second take to fit a few steps. The planner ordinarily chooses a walking
pace of 0.65–1.05 m/s. When the recording could accommodate more travel than
requested, it samples a distance within the configured interval. If spreading
that distance across the entire take would bring the pace below 0.55 m/s,
it places a walking bout between stationary endpoint holds. When those holds
occupy at least half the take and one lasts four seconds or more, the sampler
keeps an ordinary walking prompt or replaces a specialised gait with a short
walk-or-jog prompt that describes the standing phases. The motion report
records their actual positions and times. Explicit distance overrides support
up to 75 m for longer-route experiments. Automatic walks allocate time for
corners, limiting changes of facing while traveling to 150 degrees per second.
Pauses for gestures keep their scheduled frames. In tight space the planner
tries shorter trips within the configured interval. An infeasible walk has a reason
in the motion report. The maximum supported mean travel speed is 1.25 m/s and
clips cover up to 1,200 frames (60 seconds) at 20 Hz. Longer clips use more
inference windows and retain more poses for playback. Actors with admitted ARDY clips and occupied supports can move during playback. To observe their movement in a dataset,
capture at least two distinct timesteps.

Routes reserve simultaneous occupancy instead of blocking the AABB of an entire
path. Camera trajectories are checked before inference as well as during admission.
Ordinary walks condition standing pelvis height. Dense jog and skip requests
observe that height at 1.2-second intervals so the model can raise and lower
the pelvis between observations. Timed actions keep their authored height
curves. Sparse automatic requests use their existing waypoint times.
The planner samples people deterministically from the scene seed, keeping unselected
people static. Behaviors include doorway entry/exit, room traversal, sitting,
standing up, gestures, stretching, balance, squats, knee raises, lunges, marching,
dancing, and crouching. Prompts combine actions with manner and posture cues;
paths, occupancy, dimensions, actor identity, and seeds vary independently.
Behavior availability depends on the actual free space and supporting furniture.

Prompt program 4 composes concrete actions with handedness, direction, repetition
and amplitude, plus at most one optional posture, arm or gaze modifier. The default
modifier probability is 0.35. It avoids stacked posture instructions such as
folded arms plus a stiff gait; the core action and navigation program retain
independent seeded choices. Its 40 action primitives span gestures,
exercise, dance, floor activities and idle motion. Travel additionally samples
walking, tiptoeing, shuffling, marching, backward walking, sideways steps, skipping
and jogging. Gaits are filtered by planned travel speed and headroom; backward
and sideways travel condition the corresponding body heading. Arm/gaze modifiers
are restricted to travel so they cannot contradict an action such as clapping.

`sequence_fraction` (default 0.45) proposes travel/action/travel programs, with up
to two distinct stops. Text describes the intervening travel. Action times,
repetition cycles, pelvis heights and clearances are sampled together; route
vertices survive frame rounding. Two distinct stops share one prompt only when
they fit the model context available from the first stop's generation window.
Short walks can include sideways and backward steps. These gaits fade out by
5 m. Shuffling and tiptoeing fade out by 10 m, marching and skipping by 16 m.
`energetic_fraction` (default 0.15) proposes skipping or jogging where speed
and space permit. The room and pose checks determine which proposals are admitted.
Pick-up actions do not attach props.

`prompt_sampling` controls relative family weights and optional modifiers:

```json
{
  "prompt_sampling": {
    "locomotion": 4.0,
    "gesture": 1.0,
    "exercise": 0.8,
    "dance": 0.5,
    "floor": 0.35,
    "idle": 0.5,
    "style_fraction": 0.35,
    "max_sequence_actions": 2
  }
}
```

Zero excludes a family, including its actions inside sequences. At least one
weight must remain positive. At intermediate navigation fractions, changing
the odds of locomotion relative to the five in-place families changes the odds
of assigning room travel by the same factor. A zero navigation fraction keeps
people at their original support, where a chair transition can still occur.
At a navigation fraction of one, every automatically selected person is assigned
a walk if locomotion has positive weight. Actors assigned to an in-place action
can try another enabled action if their first choice lacks clearance.

Each automatic `MotionPlan` exports a `prompt_recipe`: version, family, gait,
travel speed, modifiers and action phases with frame ranges, repetition counts,
amplitude, template bindings and clearance. Explicit user prompts are unchanged
and have no generated recipe. Sampled intent is distinct from measured action
fidelity in the generated clip.

Motion noise is sampled independently of appearance and prompt choice. A
dedicated ChaCha stream derives each ARDY request's full 64-bit seed from the
scene seed and actor ID. **Regenerate / R** advances the indoor scene seed, so
repeated prompts receive fresh noise even for a reused person. Replaying the
same scene seed and actor ID intentionally reproduces the request; batch size,
actor ordering and previous jobs do not advance a shared motion RNG. Explicit
trajectories use the same seed rule. Rejected-clip retries advance the request
seed deterministically, and accepted metadata exports the actual retry seed.
Only text embeddings are cached by prompt; generated clips are never cached by
prompt. Different noise can change motion without changing its requested
behavior or constrained route. See [seed validation](human_motion_randomness.md)
for real-weight comparisons and platform limits.

The [prompt grammar evaluation](motion_prompt_grammar.md) records text/token,
room-distribution and real-model checks. Use the [camera guide](multiview_cameras.md)
for primary-room trajectory and overlap controls.

Room walks grow along swept-clear segments and round turns where there is room.
Doorway trips use A* around objects, columns, solid or glass partitions, door
frames, the open door leaf and other people. Moving paths
reserve space against subsequent requests. The main doorway connects the
existing furnished neighboring room; walls are never treated as traversable
just because they are transparent. Explicit paths outside the generated floor
or through blocked space are errors.

Every clip is sampled from `Playback.mode.map_progress(Playback.progress)`.
Progress zero selects the first frame and one selects the last. This uses the
same easing and capture clock as camera trajectories. No accumulated animation
delta is used: pausing, jumping backward, and repeated capture times are stable.
`frames` sets source duration at 20 Hz. In Studio, **View & playback → Timeline
& playback** controls cameras, people and moving objects together. **Loop**
restarts at the beginning. **Ping-pong** retraces the path at constant timeline
speed. **Ease in / out** and **Cubic in / out** slow to a stop at each turnaround.
**Smootherstep** also brings acceleration to zero there. The one-sided eases
turn gently at one end and sharply at the other. At playback speed 0.2, each
leg takes five seconds, except for **Sine**, which completes the whole round
trip in five seconds. Space pauses and resumes the selected curve. Scrubbing
selects the displayed trajectory position. Headless captures sample their
explicitly requested normalized positions directly.

Headless captures hold their render cameras inactive until scene construction,
required assets, indirect lighting and the applied motion policy are complete.
A motion report must be `Ready` for the current scene seed; completion of the
previous room cannot release a new capture. Render warmup then waits for mesh
and texture uploads, material preparation and shaders before issuing readback.
The sampler owns normalized time from the first frame (zero), so model loading
time never advances the recorded camera or human trajectories. Exported
`capture_readiness` records the scene seed and number of blocked updates.
Policies with no selected motion still require no motion models.

For a fixed-camera motion sequence, set `indoor_camera` to
`{"motion_fraction":0}` (Studio: Moving cameras = 0%). This freezes both camera position
and orientation while people continue to follow the shared playback clock.

Explicit trajectories use stable manifest human IDs, scene-local metres, +Y
up, and frame-indexed waypoints. Dense conditioning holds the first position
until its specified time and holds the last position through the end of the clip.
Sparse conditioning supplies only the authored keys. Collision checks reserve
the endpoint positions during these intervals in either mode.
World rotation augmentation applies afterward.

```json
{
  "fraction": 0,
  "frames": 120,
  "strict": true,
  "trajectories": [{
    "actor_id": 42,
    "prompt": "A person walks forward calmly with a natural arm swing.",
    "waypoints": [
      {"frame": 0, "position": [0, 0, 0], "heading": 0},
      {"frame": 119, "position": [0, 0, 2], "heading": 0}
    ]
  }]
}
```

Replace IDs/positions with free space from the generated manifest. Root height
is unconstrained unless `constrain_height` is true. Custom prompts must fit
the upstream encoder's 64-token limit, including its prompt header.
For custom sit/stand prompts, the actor's assigned chair is treated as contact
furniture. `support_chair` can select another manifest chair ID; the generated
chair surface remains subject to penetration checks.

## Inference, cancellation, and geometry

One worker reuses ARDY, the text encoder, and a bounded 128-entry embedding LRU.
Native inference runs off the ECS thread. Browser inference yields between
model loading stages, text layers, and diffusion steps. Both wrap Bevy's
existing GPU device/queue. No separate graphics adapter is initialized.
Requests are conditioned in person-centred coordinates and rigidly transformed
back into the scene. With dense conditioning, ARDY receives horizontal position
and sampled heading for each covered frame. It generates 40 frames per step.
Once the default 80-frame history is full, the model has room for up to 120
frames of current and upcoming route in its 200-frame context. Each step reads
the next part of the same room-space path. Each actor uses one text embedding
throughout the take. Sparse conditioning observes only the explicit waypoint frames.
Playback and pose annotations use the generated skeleton. Admission measures
the model's deviations from the route.
`batch_size` (1–8) groups complete autoregressive clips with independent prompts,
noise, and waypoints. Histories remain on the GPU and are bounded to 160 frames.
The dataset CLI defaults to one model-owning process when motion is requested;
an explicit `--workers` still controls concurrency. Batch actors within that
process before increasing process count, since processes cannot share model
weights. ARDY pins its WGPU matmul, attention and reduction strategies to
address batch-dependent FSQ drift. Serial/batch equivalence is checked during
dependency upgrades; retain backend and model identities for seeded comparisons
across devices. Model downloads use upstream disk/CacheStorage caching and integrity checks;
`model_root` optionally points at a mirror with the same pinned bundle layout.

Regeneration supersedes queued work. The active job checks cancellation between
motion windows and actors; stale results cannot attach to a replacement scene.
An in-progress model download may finish populating its cache before cancellation
is observed. Models remain resident for reuse until the app exits.

Moving people retain Anny phenotype geometry, clothes, hair, eyes, and accessories.
Preparation creates an Anny rest surface, transfers its four strongest normalized
skin weights to garment seams/details, and retargets Core27 onto the full Anny rig.
Loose strands and ponytails bind in the same grounded rest frame as the scalp.
Interactive rendering updates bones instead of regenerating meshes. Dataset and
O-voxel capture use the identical deformation on CPU to supply baked geometry to
the existing annotation pipelines. Changed meshes invalidate capture/voxel caches;
the 21 indoor annotation joints and person bounds update at the same time.
Motion candidates are omitted from static indirect-light bakes to avoid leaving
occlusion at their old positions. They still receive indirect lighting and cast
live direct shadows where the rendering profile supports them. A rejected
candidate stays out of that bake too; other static people remain included.

## Admission and evidence

Waypoint conditioning is approximate. Generated clips are checked before use:
finite coordinates, corridor deviation, floor/ceiling and obstacle intersections,
penetration of the actual generated support-chair mesh (12 mm contact tolerance),
camera contact, and overlap with other accepted actors. During an automatic
gait, ten consecutive frames (0.5 s) with the torso tilted more than 60°
or both feet elevated more than 12 cm at 1.75 m stature trigger a retry.
Scheduled actions have a short approach and recovery margin. Intermediate
poses also receive collision checks. Foot-contact flags permit a small
vertical alignment adjustment.

Rejected clips receive at most `max_attempts` independent deterministic samples
(default 2, allowed 1–3). Retries reuse the models and prompt embeddings, and their
actual seeds appear in accepted request metadata. No root-path snapping is applied.
Rejected actors retain their staged static mesh. `strict:true` fails capture
instead. The capture metadata contains `human_motion` with accepted requests,
rejection reasons, batch count, embedding-cache hits, model-load count and pinned
model artifact hashes.
`HumanMotionClips` retains accepted source clips for explicit export.
These fields distinguish planned behavior from motion actually admitted.
The manifest retains the placement recipe. Read timestep pose tensors for moving
people's actual positions; manifest human positions and pose families describe
their original static placement.

With seeds 120–143 across hallways, offices, courtyards, mixed rooms, conference
rooms and galleries, the planner selected 44 actors per duration. The sample
uses two cameras, up to two actors and the default travel distance and share.

| Take length | Walking plans | Median path | Observed range |
| --- | ---: | ---: | ---: |
| 4 s | 39 | 3.28 m | 1.81–4.11 m |
| 8 s | 38 | 6.62 m | 4.76–8.27 m |
| 24 s | 37 | 11.75 m | 7.49–14.88 m |
| 60 s | 37 | 11.96 m | 7.75–14.88 m |

These are planned horizontal distances. With the pinned model on CPU, the
walking portions of 60-second takes in rooms 143 and 137 produced 11.78 m and
14.98 m of horizontal pelvis travel. Both dressed characters passed room
collision checks across all 1,200 poses and their interpolated transitions.

In a separate matched stress test,
the pinned ARDY model followed a 50.65 m route with the same text, horizontal
trajectory, facing and noise. With unconstrained pelvis height, the hips-to-head
axis leaned up to 94.9° from upright and both toe joints were more than 12 cm
above the floor for 7.9 consecutive seconds. Periodic height observations
reduced the peak lean to 36.9° and brought at least one toe within 12 cm of
the floor in every frame. These measurements use the model's source skeleton.

The optional test below deliberately overrides the default cap. It compares
two generated walks with the same seed and text, including one with a mid-clip
stop, and checks dressed geometry and joint annotations.

```sh
cargo test --lib measure_human_routes_by_clip_duration -- --ignored --nocapture
# With a local pinned model bundle and its matching walk prompt embedding:
ZEROVERSE_ARDY_MODEL_ROOT=/path/to/model \
ZEROVERSE_WALK_EMBEDDING=/path/to/walk.json ZEROVERSE_MOTION_SEED=122 \
ZEROVERSE_MOTION_FRAMES=1200 \
cargo test --features human_motion --lib generated_root_follows_a_long_route -- --ignored --nocapture
```

For a CPU replay of the model test, enable `human_motion,burn/flex` and set
`BURN_DEVICE=flex`. The viewer uses its Bevy WebGPU device.

```sh
# CPU manifest/navigation coverage, without model initialization
cargo run --features human_motion --example motion_validate -- --seeds 128
# Also validate prompts with a local copy of the upstream Llama tokenizer
# (reads tokenizer metadata only; no model weights or GPU initialization):
cargo run --features human_motion --example motion_validate -- --seeds 128 \
  --tokenizer /path/to/tokenizer.json --output out/motion_prompt_audit
# Real inference, five time samples, RGB/depth/normal/semantic and pose artifacts
cargo run --features human_motion --example motion_validate -- \
  --seeds 0 --render-seeds 4 --output out/human_motion_render
# Verify the same native path with motion disabled
cargo run --features human_motion --example motion_validate -- \
  --seeds 0 --render-seeds 1 --static-only --output out/human_motion_static
# Dataset generator; allow initial model loading time
cargo run -p bevy_zeroverse_burn --features human_motion --bin zeroverse_gen -- \
  --output out/motion_dataset --scene-type procedural_indoor \
  --samples 10 --workers 1 --timeout-secs 900 \
  --human-motion '{"fraction":0.4,"frames":160,"batch_size":2}'
```

Collision checks are conservative admission filters, not a guarantee of continuous
triangle-level contact correctness. Dense workstation layouts can reject many
sit/stand requests. Clothing uses skinning rather than cloth simulation; ARDY can
produce imperfect foot contacts or fail an action prompt. Photographic realism
and 10M-sample downstream learning utility are separate, unproven claims.

O-voxel export retains the existing dataset contract: one volume at the final
capture timestep; RGB/depth/normal/semantic and pose records cover every selected
time. Native capture is required for dataset readback. Browser support covers
planning, model loading, inference, dressed skinning, playback and regeneration.

See [measured integration validation](human_motion_validation.md) for artifacts,
coverage, admission rates and platform limits.

`motion_validate` writes `prompt_distribution.json` alongside its planning
report: family/action/gait frequencies, unique text and action-program counts,
sequence sizes, examples and optional token-length histograms. Action-program
counts deliberately omit wording, handedness, amplitude and timing. These counts
measure planned coverage, not rendered embedding diversity or model fidelity.

For signed per-pixel motion supervision, see [optical flow and motion vectors](optical_flow.md).
