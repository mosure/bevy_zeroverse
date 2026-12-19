# Procedural human clothing, appearance and motion

Indoor people retain the skinned `burn_human` Anny body and rig. Continuous garment
cuts, trouser silhouettes, constructed footwear, local cloth creases, facial
dimensions and groom parameters expand the appearance space. Motion samples
obstacle-aware travel programs after furnishing placement and admits the actual
dressed render geometry. This is a local
construction and annotation qualification, not a claim of photographic humans.
The [receipt](https://github.com/mosure/bevy_zeroverse/blob/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/human_quality/receipt.json) binds all evidence to the
renderer, package versions, source and model artifacts used.

The [long-hair review](hair_quality.md) separately qualifies the expanded cut
programs with current front/rear galleries, construction audits and motion checks.
The cohort and receipt below retain their own source identity.

To prepare a crowd, Zeroverse evaluates Anny's fitted vertices and bone
origins directly from the phenotype weights. It skips zero contributions
and keeps the original accumulation order at every coordinate. The motion
model also requests the full rest frames. Each path then applies the
scene pose once. The test
`fitted_templates_match_full_forward_for_every_vertex_and_bone` compares
the fitted data with Anny's complete forward pass.

## Portraits and clothing in generator 497

The same person keeps their facial proportions, hair cut and clothing cut
across cameras and exposures. A separate portrait stream chooses skin chroma,
brow sweep, iris contrast, scleral tint and lip colour and contour. Combed
parts vary in width along the scalp. The field that separates their two banks
also steers the root texture. Loose sections sweep back at each temple
according to the fitted hairline, then forward beside the cheek. The colour,
normal and roughness maps for longer fibres are shared across people.
Clipped and longer cuts can both have ash, muted brown, warm or silver tones.

Tight curls and locs have a separate finish per wearer. The material varies
the width and strength of the highlights independently of the hair dye.
For grouped curls, nearby tufts screen the light between fibre turns. This
shading is baked into the existing room-wide colour, occlusion and roughness
maps. The normals, texture dimensions and number of maps stay the same.
The four views in `coiled_groom_renders_from_multiple_directions` compare
the captured depth and person labels with the projected hair surface.

Beards use a curved pigment chart around the cheek. Each edge where the
mesh changes from skin to beard supplies both texture coordinates. The
generator blends in the wearer's cheek colour along that edge before
filtering the mip chain. The beard stays opaque. Animated and still views
share the same cut, without a second shell over the cheek.

Tops and trousers can carry a print independently. A solid still uses the
fabric's weave or knit in the lighting. Pale shirts, light trousers, denim and
coordinated suits expand the palette. A full tuck can expose a folded
waistband. Short sleeves follow the upper arm. A pushed-up sleeve can sit
higher on one side, and some tees and polos reach the wrist. Turned cuffs
and waistbands replace strips of cloth and share the skin weights at their
edges. Contrast trim follows the fitted opening across sloping shoulders.

The outer top, underlayer and trousers can each have their own sheen.
Sewn panels keep the grain and finish of the surrounding fabric even when
they change colour. Matching suits can share dye, grain and sheen across
jacket and trousers while the shirt catches light differently. This uses
the existing fabric maps. The manifest stores optional portrait detail,
dye and yarn choices, sleeve finish and waistband width. Omitted fields
keep their earlier interpretation.

The upper and lower teeth fit separate arches. The mouth lining narrows behind
the last visible teeth. During speech the lips can round and the tongue can
lift in advance of the next jaw position. A long remark can use a full phrase
of targets without repeating the first six. Playback uses the source clock
and supports seeking in either direction.

In fast motion a seated person looking at a tablemate can respond to that
person's timing. The generator pairs admitted participants once after fitting.
Two speakers defer some overlapping remarks and can still interrupt each
other. A silent listener can respond to emphasis with a brow movement or
smile. The two people keep separate blink tracks and their original hand
contacts. Different pairs at a busy table can speak at the same time. These
are visual cues without audio or a transcript.

Shared lecture desks place books and computers before the occupants settle.
Once the students and their chairs have cleared the desk, each raised hand
can try to rest on the desk or over the thigh. Shoulder and wrist positions
limit how far the elbow can turn around a chair arm. If a desk is too
far away and the armrest blocks a reach to the thigh, a student can lower
a forearm over the armrest and turn the wrist inward. This hand remains
free to gesture. Existing desk contacts stay planted. At a linked
seat without a worktop the solver can also move a wrist over the knee
to give a turned listener elbow room. In fast motion it samples the
outermost points on the fitted sleeves, forearms, palms and fingers and
checks clearance against the clothed torso at every key. The same points
are reused when trying a more compact gesture. This is a sampled clearance
test. It cannot rule out every small intersection between keys.

For a hand resting on the lap, the fingers bend progressively from the
index to the little finger. The thumb relaxes alongside the index. At a
desk the same spread acts in the plane of the surface, leaving contact
height fixed. The two hands share a tendency to open but can take different
shapes. When one hand reaches for a nearby desk edge the opposite hand
still fits against the dressed thigh. Older poses without `resting_spread`
retain their original finger shape.

On a lecture chair with its own writing tablet, the free hand no longer
tries to use a neighbouring student's desk. The surface can sit on either
side. Its inward turn and cutout leave space for the waist. The student
can rest a forearm across the pad, turn a palm upward to speak, or keep
the arm clear of the pad. When the arm uses the tablet, the pose records
the side, writing height and footprint in the person's local frame.
Shoulder and hip fitting preserve that reach. Only the opposite hand can
also settle on the lap.

Seated students can look down at their own pad or open book. The initial
fixation favours a nearby block of writing or a diagram. The outer box of
a tall chair can enclose a seated person's eyes. When a seated person's
sightline reaches a chair, the solver checks the same local seat, back,
armrest and tablet bounds used for furniture clearance. It reuses those
bounds across eyes and targets. If a hand, sleeve or other obstacle blocks
one eye, a second point on the same sheet can still be visible. The student
can abandon the look without moving the prop. A blank sheet can still
draw a glance. Changing the appearance seed after generation
leaves the pose fixed even when the new sheet has different ink. In classrooms
and lecture halls, other listeners can follow the writing on the board or
look at a presenter. The room and the person each influence this choice.
The target must belong to the same teaching area. A raised arm, equipment
or another student can obstruct the view. The sampler uses the actual
tilt and hinge of each writing surface before placing any cameras.

The pose stores `study_target_m` as `page`, `board` or `presenter` with
a point in the seated person's local frame, in metres. The solver shares
the turn between the neck and eyes, then uses the fitted eye positions
to compensate for small changes in head position and floor height. During
playback the eyes compensate for small nods over books and boards, releasing
on a larger glance. Targets describe the initial pose. Eyes can drift from
a presenter, and do not track a book or board that subsequently moves.

To repeat the focused checks, run these from the repository root.

```sh
cargo test --locked -p bevy_zeroverse --lib --features human_motion -- humans:: materials::human::
cargo test --locked -p bevy_zeroverse --lib --features human_motion -- --ignored --test-threads=1 \
  fitted_lip_population survey_open_mouth_depth measure_resting_mouth \
  measure_near_and_far_attention benchmark_paired_portraits measure_exchanges \
  inspect_study_pages motion_study_pages study_hands_population \
  inspect_group_readers lecture_page_clearance_survey classroom_table_pose_survey tablet_pose_survey \
  dressed_student_census lecture_motion_fitted_population teaching_surface_survey \
  dressed_seated_mixed_room_census measure_seated_sweeps fitted_beard_edge_survey
```

The lip sweep checks triangle orientation and self-intersection at 30 jaw,
lip and asymmetric smile settings on each of 128 fitted heads. The mouth
survey uses projected first surfaces. The paired CPU benchmark measures mesh
construction and material preparation, excluding optical draws and training.
For two native views of a student and a page, run the ignored test
`seated_reader_and_page_keep_both_views` with `ZEROVERSE_READER_PNG` set to
an output path. For an angled classroom table use
`angled_reader_and_book_keep_both_views` with `ZEROVERSE_GROUP_PNG`.
For a reader in a narrow chair use `seated_reader_between_armrests`
with `ZEROVERSE_ARMREST_PNG`.
The tests compare the depth and semantic label of the paper in each view.
For the writing chairs, use `seated_tablets_meet_the_rendered_chair_and_clear_the_wearer`
with `ZEROVERSE_TABLET_PNG`. The separate `tablet_pose_survey` checks
the dressed mesh against the installed chair above the cushion at rest
and at 21 points in the motion of each animated occupant.

For native RGB, depth, semantic and pose replay, see the ignored tests in
[`fast/tests/capture`](../src/scene/procedural_indoor/humans/activity/fast/tests/capture).
On a native renderer, set `ZEROVERSE_DIALOGUE_STRIP` to a PNG path and run
the ignored `tablemates_take_turns_and_rewind_on_the_same_camera_clock` test.
Each column shows one exposure from both cameras. The test chooses the time
window from the participants' jaw motion before rendering.

## Fitted portraits and seated activity

Generator 494 uses a per-person eyelid and lip fit. Blinks close against the
wearer's fitted eye, and broad smiles can raise the lower eyelid. Both eyes
share a fixation. When the person is reading or working with their hands, the
neck takes some of the turn. A seated worker can also face an unobstructed
monitor or laptop belonging to the desk. Some speakers and listeners turn
towards someone at the same table. Their gaze can land on the eyes, cheek
or mouth. The saved distance determines binocular convergence, while the
task determines the extent of subsequent eye movements. When a worker has a
screen target, the eyes compensate for small nods independently of wrist
gestures. A larger head turn releases that fixation. Choosing a camera never
assigns an actor's attention.

A chair can restrict the elbow even when the wrist is clear. The final seating
pass fits free arms around the worktop, chair pads and clothed torso, allowing
for the thumb and gathered sleeve when a forearm folds up. In tight seats the
hand can settle beside the thigh, clear the tabletop or lift toward the chin.
A supported shoulder can stay against the cushion as the elbow moves forward.
Planted hands stay in place. If the chair needs to move back, the proposed
position has to clear installed cable runs and plugs.

The fitted elbow contributes to placement and camera clearance checks.
During motion, a reduced seated gesture checks the fingers as well as the
wrist. A two-handed pickup follows a curved approach and returns to the
specified grip for the lift.

For a standing stretch or sway, the raised arms can span a wide arc.
If a corner of the rotated motion bounds meets a neighbour or furniture,
the solver checks the same interval in room coordinates. It can keep the
original gesture when the two bounds together prove clearance. A blocked
gesture still has to pass the collision checks at a smaller amplitude.

Upright sitters adjust to the height and depth of the installed seat. A
shorter person can sit forward on a deep pad or raise their heels on a
tall one. The seat anchor still drives chair motion. The solver checks
leg and shoe clearance with the new pose before admitting the occupant.
At a desk an outstretched hand can rest on the near edge while the free
arm gestures. A seat may stay empty if those reaches or the lap pose
would collide. These decisions can change which people fit in a room.
A high backrest can also bring the torso forward to leave room for
a long haircut. During a turn, the lower locks follow the shoulders
more closely than the roots. The projected skeleton, hair surface
and optical capture all use the same fitted posture.

The skin chart includes fitted forehead roots on full cuts and pigment on
the existing nail surfaces. Receding cuts use a common density field for
the scalp colour, height, parting and normals. The temples can recede by
different amounts. Thinning on the crown follows a seeded direction, with
the transition into thicker hair wider on one side. The hairline fits the
resting eye line and crown. Bangs can hang below it, with separate
clearance for the brows and glasses. Each connected set of locks limits
the sweep of its own tips to prevent folds. On swept and side-parted cuts
the same curved line guides the exposed scalp, hair volume and fibre
direction. Clusters of roots vary the width of the opening along its length.
Where a part narrows to a point, the two sides join at the surface of
the adjacent uncut hair. Small faces close the tip down to the scalp so
an overhead camera cannot see through the part to the room.

Hair can keep its pigment or include a mix of warm or cool silver fibres.
The adult shape anchor shifts the odds of greying without selecting a cut
or changing the underlying hair colour. Brows retain some of their original
pigment. A beard can grey more strongly. Short cuts with their own density
chart can have more silver near the temples. These are synthetic appearance
priors. The shape anchor has no interpretation in years.

Fine folds vary independently around the eyes, forehead and cheeks. Each
wearer keeps the same lines through expressions, with colour and skin
normals sampled from the same pattern. Close-cropped sides fade into the
actual edge of the fitted scalp. On longer cuts, fine pale and dark hairs
blend with the wearer's skin in linear light.

Beard pigment follows the fitted cheek around to the ear and underneath the
chin. The coverage of short fibres varies between the cheeks, corners of
the mouth and centre of the chin. Highlights fade into bare skin as the
fibres thin out. Eyebrows taper near the bridge of the nose.

The wardrobe samples cuff and neck widths separately and eases loose
fabric into the openings. Each top carries its own tension. The front hangs
between supports, with less freedom to move at the neck, hem and side
seams. Cloth thickness tapers in the fold between the torso and the
sleeve. Fold depth around the lower shirt front responds to the seated
pose. Hem detail uses a raised strip with the same endpoint
skinning as the garment. Turned shirt collars have a folded edge. The strip
under the buttons spans narrow creases, and tucking a shirt hides the lower
buttons. One finish per garment keeps the set consistent, with shell, horn,
brass, dyed and fabric-covered options.

See the [seeded fit checks](qualification/portrait_fit.md) for reproduction
commands, recorded measurements and limits. The older galleries below describe
their original generator revisions.

![Standing wardrobe and body coverage](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/human_quality/final_standing_bodys.jpg)
![Seated wardrobe and body coverage](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/human_quality/final_seated_bodys.jpg)

## Clothing construction and PBR

The wardrobe includes tees, polos, shirts, knitwear, cardigans and blazers.
Within each, sewn programs independently vary neckline width/depth/roundness,
sleeve and trouser coverage, ease, torso drape, collar/placket dimensions and
pocket dimensions/presence. Leg straightness and hem width continuously vary
calf taper and the knee-to-ankle silhouette. Their parameters are serialized with
the person; legacy appearance records decode with defaults.

Garment cuts split triangles along the neckline, sleeve and trouser hems while
sharing interpolated positions and UVs across material boundaries. Bare hands
remain skin and receive no garment displacement. Torso contours bridge small
anatomical depressions with smooth, nearly elliptical sections and a supported
front panel. Leg sections bridge the calf contour with bounded displacement,
fading at the bare ankle and waist. Twenty localized crease fields concentrate
around hems and bending joints, with bounded relief;
there is no whole-body periodic sine displacement. Collars, lapels, pockets and
plackets project onto the dressed triangles and retain Anny skinning during motion.

Woven garments reuse bounded scene texture banks. Jersey/knit garments use a
separate stockinette loop program with correlated albedo, height, roughness and
occlusion; its one neutral atlas is shared per room and generated only when used.
Actor tint, textile scale and rotation vary independently. Normal/data maps use
linear channels and mipmaps. These are procedural aggregate PBR approximations,
not measured cloth BSDFs or a cloth dynamics simulation.

High ponytails use the sampled height within the upper rear scalp. Single ties
range from centered to side gathers, while twin braids vary their spacing and
small height differences. Three strands pass over and under each other. The distance for a strand to
reach the opposite edge varies from 4.8 to 10.4 cm.
Tie positions snap to covered scalp vertices on the individual head.

### Chest pockets and facial hair

Patch pockets come in square, rounded, clipped-corner and pointed cuts. Drop,
taper, opening angle and hem width vary independently. Woven shirts can have a
matched pair. Placement uses the fitted torso width and the front opening or
lapel. The folded hem shares an edge with the pocket body. A pocket needs
continuous support on the dressed surface across its entire pattern.

Short facial hair can cover the jaw as stubble or a boxed beard, or follow a
goatee, moustache or chinstrap cut. The boundary follows the shaped mouth and
chin in rest space. Lip and eye geometry keep their own materials. Shared follicle detail is tinted and
filtered into one small pigment map per groomed actor. Its edge blends into
the wearer's complexion. Density and greying vary per wearer. Saved appearances carry the cut and fit
parameters. Earlier manifests use their original facial-hair and pocket patterns.

## Constructed footwear

![Standing footwear](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/human_quality/final_standing_footwears.jpg)
![Natural-pose footwear](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/human_quality/final_seated_footwears.jpg)

Shoes use independent meshes for the upper, beveled rubber sole and optional
laces. A body-fitted last follows the actual ankle and foot dimensions, with
continuous toe room, toe roundness, heel width, vamp height, collar height and
sole thickness. Closed collars follow the ankle section rather than the broad
forefoot. Canvas/leather finishes and upper/sole colors vary independently of
the garment palette. Scene texture banks supply albedo, normal and roughness
maps with metric UVs; no per-person image is allocated.

For an upright sitter with raised heels the forefoot bends into the support
plane when the mesh is built. The sole, laces and upper share the bend, with
the collar anchored at the ankle. During motion each fitted shoe follows its
Anny foot bone rigidly. All parts retain the person semantic label and
participate in person bounding boxes, export and motion admission.
The largest sampled construction uses about 5,032 triangles per pair. These
stylized lasts provide construction diversity, not scanned footwear fidelity.

## Face and hair

![Portrait coverage, source seeds 0–7](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/human_quality/final_standing_portraits.jpg)
![Portrait coverage, source seeds 16–23](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/human_quality/final_seated_portraits.jpg)

Iris pigment is sampled independently of skin melanin. Brow width/thickness/arch,
lip tint, stubble density and eyewear frame tint/metallicity vary continuously.
The lip mask retains anatomical mesh ownership. Stubble splits facial triangles
across the facial bones rather than adding coincident alpha planes. Skin and hair
have separate neutral albedo/normal/roughness maps.

Opaque scalp and tied-hair geometry vary volume, hairline height, length, part,
curl and grey share. Smooth seeded clump fields change the aggregate silhouette;
warped fibre microstructure and directional rough PBR replace regular stripes.
Brow, frame and lens attachments follow the head during motion. Studio images
force eight groom styles and alternating glasses for construction coverage; they
are illustrative, not random distribution samples. The room audit below uses
unmodified sampled appearances.

### Seated clothing, fringes and lip shape

Generator 388 fits each side of a seated shirt hem to the angle of the thigh
beneath it. Sitting lifts the front of a loose shirt while its back keeps its
sewn length. A separate seeded draw selects a
loose, fully tucked or front-tucked shirt. A front tuck can sit off centre and
fades into the loose side seams. Jackets keep their outer hem. The cut follows
the existing skinned cloth, including at the trouser boundary.

Fringes can fall forward, sweep to either side or open around a part. Their
closed locks follow the curved forehead. The crown and attached locks use the
same fitted head scale as the person turns. Upper and lower lip fullness and
forward projection vary independently of mouth width and complexion. The
deformation includes the adjacent skin and uses the existing face mesh.

Among 2,048 consecutive person seeds, 1,387 wore loose tops, 426 full tucks
and 235 front tucks. Of 488 people wearing fringes, 182 had a forward fringe,
193 a swept fringe and 113 a parted fringe. The middle 90% of sampled lip
height factors covered 0.62–1.37 for the upper lip and 0.70–1.30 for the lower.
These are sampler frequencies for individual people. Room occupancy and
camera placement determine which details appear in a captured image.

On 16 shaped adults, the smallest measured changes between the two extreme
lip profiles were 6.36 mm in lip height and 6.02 mm in forward projection.
The expression and shape checks kept the original triangle winding. Sitting,
mat exercise, pedaling, treadmill walking, free walking and picking up a ball
are covered by dressed-mesh contact tests.

The matched CPU mesh benchmark alternated the previous and updated appearance
settings on the same eight people. Across eight timed batches, median uncached
construction took 102.5 and 102.3 ms per person, respectively. The eight meshes
totalled 630,275 and 631,784 triangles. These timings cover avatar construction
only.

### Coiled hair, eyelid posture and wardrobe selection

Generator 389 fits short curls and Afros to the shaped head. Root placement
samples scalp area so dense regions of the reference mesh do not get more
curls per square metre. Cut length tapers above the ears. The crown,
temples and sides have independently variable fullness. Curved groups change
the outline of the opaque scalp mesh and follow the head through movement.
Below mesh resolution, periodic fibre arcs vary the colour, normal direction
and roughness together. At a distance, unresolved normal variation increases
roughness. Wearers share the room's texture set and can use different fibre
scales.

A 2,048-person sample contained 114 short curled cuts and 120 Afros. The
middle 90% of their nominal curl radii spanned 4.89–11.15 mm. The area
sampler placed 1,199 and 1,198 roots on two equal patches with a fourfold
difference in mesh density. These counts measure the groom distribution
before occlusion or camera selection.

Eyelids follow gaze and vary from relaxed narrowing to wider attention.
The inner and outer brows move separately, with a signed emphasis on either
side. In 1,024 seated-working samples, 233 had narrowed eyes and 202 had
wider eyes. For 1,024 standing-conversation samples the counts were 121 and
285, using the same opening thresholds of −0.35 and +0.50. At the fitted
statures of 16 adults, ray tests on all 32 eyes measured 3.85–4.74 mm of visible
opening between the extreme settings. The eyes remained in their sockets
and the tested facial triangles retained their winding. These controls set
resting expression. Blinking over time is a separate capability.

Woven and knit cloth are selected per worn panel. In room 207, actor 104's
shirt previously fell back to a different plaid when unused room materials
were skipped. The wardrobe regression compares the full PBR texture contents
in the complete and demand-built palettes.

A paired CPU benchmark constructed the same eight adults eight times per
setting. Median batch time per person rose from 97.8 to 105.0 ms (+7.3%).
Four of the eight deliberately wore coiled cuts. Meshes totalled
616,984 and 644,990 triangles (+4.5%). Across 16 seeds, median preparation
time for the room's shared curl texture set was 9.13 ms, up from 8.38 ms.
Each set used 262,140 bytes including all mips. These measurements cover cold
avatar and texture construction, outside the renderer and training loop.

The ignored `coiled_groom_renders_from_multiple_directions` capture writes
four optical views to `ZEROVERSE_GROOM_PNG` when that environment variable
contains an output path. The portraits use room 543 and its sampled people.
Native software Vulkan also replayed a walking capture in room 93002, with
identical RGB, depth, person labels and joint positions after seeking back.
The WASM viewer passed a compile check. Capture throughput on a discrete
GPU and downstream training speed were outside this measurement.

### Skin, combed fringes and shirt fronts

Generator 390 uses separate controls for facial pigmentation and the way skin
reflects light. Broad warm patches, finer mottling and occasional isolated
marks are sampled in the actor's fitted face coordinates. The left and right
eyebrows have separate fibre patterns within the existing opaque colour atlas.
Hair colour and overall brow density still match across the two brows.

The optional facial film uses Bevy's dielectric clearcoat. Its strength is
highest across the nose and central forehead, lower on the chin and cheeks,
and zero on the body. A populated room shares one 64 × 64 linear mask among
its wearers. The CPU builds the seven mip levels once per process on first use.
The texture occupies 21,844 bytes. An empty room or a
group sampled entirely with dry skin skips this allocation. Colour variation
fits within the existing 128 × 128 actor atlas. All maps follow the rest head
through pose changes. The seeded controls describe the sampling frequencies used for generated people.

Combed bangs can separate into unequal, curved tips. Each tip has its own
length, width and outward drift. Its root sits inside the fitted crown, and
its trajectory follows the actual forehead towards the temple. The two
narrow sections together use 264 triangles per fully emitted group. The
earlier single pointed section used 304. Short clipped and tightly curled
cuts keep their own groom construction.

A shirt now hangs from the anterior support of its wearer's actual torso.
Fabric eases forward and downward over a recess and gradually returns to
the waistband. The outer thickness follows the hanging fabric in that area.
This operates on the existing skinned cloth vertices, including the visible
shirt inside an open jacket. The sampled front fall, facial film and fringe
graduation are recorded in appearance metrics. Saved appearance programs
without these optional fields retain the previous cuts and surface response.

Across 2,048 seeded actors, 435 had dry skin and 890 had isolated marks.
Of these, 197 had both. Diffuse variation and the film are sampled independently
of the camera. In a paired mesh audit of four seated coworkers and six standing
adults, the area-weighted measure of steep downward-facing cloth on the front
torso fell from 14.73 to 11.77 cm². The measure integrates the excess downward
normal component beyond 0.35 over forward-facing triangles between the waist
and upper chest, excluding the sleeves. Both meshes had identical torso
triangle counts, eye positions and skeletal landmarks. In the separate
692-frame seated, mat, cycling, treadmill, walking and pickup regression,
the deepest tested forearm and thigh contacts were 11.88 and 5.77 mm during
a floor pickup. The five other activities had zero measured intrusion at the
tested rib-cage points.

Nine paired batches of eight uncached adults gave median mesh preparation of
104.84 ms/person for generator 389 and 105.12 ms/person for 390. The same
actors used 644,990 and 644,790 triangles respectively. Face colour atlas
preparation, timed separately across 32 builds, rose from 2.10 to 3.78 ms
median per person (P95 2.31 to 4.14 ms). These CPU measurements used the
same two cores and test binary with the main crate at optimization level zero.
End-to-end GPU capture and training throughput were outside this benchmark.

### Mouth surfaces and shirt collars

Generator 391 fits lip pigment to fixed landmarks on the neutral Anny mesh. The
outer colour fades through the wearer's skin tone around the Cupid's bow and
lower lip. Width, fullness and expression carry the mapping with the face.
Upper-lip shade, lower-lip flush and border softness have separate seeded
controls. Moisture changes the filtered roughness over the lips and leaves the
rim drier. The connected interior of the mouth uses an oral pigment. Both
surfaces share the existing mouth draw. The two opaque maps occupy 27,304 bytes
per person including their mips (64 × 64 sRGB colour and 32 × 32 linear
metallic-roughness). They are built during scene preparation.

An independent flood fill of the installed body found 452 oral quads inside the
48-edge inner loop. At 1,782 samples along the exterior's 54 edges, the analytic
vermilion coverage fell to zero. Matched builds also checked every drawn outer
lip triangle's positions and normals against the previous mapping on seated and
standing bodies, both posed and in motion rest. This tests where the pigment
lands. Lighting and texture filtering still influence the final optical colour.

Shirts and polos sample point, spread, open camp or standing band collars.
The turned styles vary the tip spacing, fall and roll. Their wings follow the
two sides of the fitted neckline. The band follows the neck as part of the
garment mesh. The placket and its top button finish below the sampled opening.
The saved collar and pigment fields are optional for replaying older manifests.

| Sampled outfit | Point | Spread | Camp | Band |
| --- | ---: | ---: | ---: | ---: |
| 2,048 shirts | 725 | 728 | 292 | 303 |
| 2,048 polos | 680 | 686 | 523 | 159 |

Across these patterns the smallest clearance from a top button's rim to the
bare neckline was 6.8 mm in rest-body coordinates. The native capture
`naturally_sampled_collars_render_in_an_occupied_room` shows all four cuts
in room 550 on its naturally sampled wearers. Set `ZEROVERSE_COLLARS_PNG`
to save the colour sheet. The same run checks person labels and metric depth.

On two CPU cores, matched builds of the same eight adults took a median
105.34 ms per uncached mesh with the previous construction and 105.07 ms with
this construction over nine timed batches. The eight meshes contained 644,790
and 643,776 triangles respectively. The new mouth map pair took an additional
0.523 ms per wearer (P95 0.553 ms over 32 builds). The main crate used test
optimization level zero. These figures cover preparation only.

Native software Vulkan rendered the four room-543 faces at approximately 0.50 m
and the same occupants at 1.16–1.94 m. In the walking fixture, room 93002,
seeking back reproduced lossless RGB, depth, person labels and joints. The
walking captures contained 20,701 changed silhouette pixels between the sampled
poses. The room-550 collar portraits span 0.92–1.23 m. The focused native suite passed
170 tests, alongside four optical fixtures, a motion-enabled WASM compile and
strict Clippy. Hair still reads as a single mass on some cuts, and a raised
hand can show the limits of the finger rig.

### Seated hands and gathered hair

Generator 392 samples thumb opposition and knuckle spread for each free hand.
Pointing blends continuously from the curled index. A desk-supported palm uses
its contact fit. Model-driven motion starts from the anatomical rest mesh. In
fast motion, the posed fingers travel with the hand.

A free seated wrist whose fingers project into a thigh moves onto the lap
during placement. The mesh builder fits the palm height against the wearer's
skinned leg and trouser ease. A second fit can move the wrist or elbow by at
most 36 mm, which placement reserves on the affected arm. During seated
gestures, the shoulder can lift an extending arm clear of the thigh while
preserving the elbow bend and wrist rotation.

Tied hairstyles comb toward the sampled gather on the fitted head. Twin braids
divide at a narrow scalp part, and single gathers can have an uninterrupted
crown or a shorter part. Fibre direction and relief share the same chart.
Closed opaque geometry carries the division into depth and person annotations.

For 24 seated listeners, an independent check projected the actual skinned hand
vertices onto the finished trousers during four different gestures, at 16
phases each. The smallest vertical gap was 10 mm. Across six shaped bodies
and both hands, going from an open to an opposed thumb moved its pad centre
at least 42 mm closer to the index pad centre. The smallest remaining
pad-centre distance was 32 mm. These measurements describe the tested poses.

Across 128 seeds for each of five tied styles, all 128 twin braids divided at
the crown. Of 512 single gathers, 164 had a visible part programmed. The
sampler used all 16 section counts from 17 to 32. A three-style clip test
checked that both crown banks followed the moving head, including across the
part seam.

In a paired CPU check, eight seated listeners (four with gathered hair) took
94.18 ms per person to assemble with the previous hand and hair programs and
98.75 ms with the new programs. These are median uncached assembly times over
eight alternating batches in a test build. The eight meshes totalled 608,830
and 609,602 triangles respectively. Re-skinning only vertices influenced by a
corrected arm reproduced all 409,600 RGB pixels of the full second skinning
pass in four native Vulkan close-ups.

### Shorts, tights and socks

Generator 393 fits a hem above the knee on the wearer's hip-to-knee segment.
Below the knee it follows the shin. The old sampler measured every hem toward
the ankle, including the shortest exercise clothes. The lower wardrobe now
includes full trousers, cropped trousers, walking shorts, training shorts and
stretch tights. Cycling shorts fit close around the thigh. Court shorts have
more ease and can reach just below the knee. Some woven hems turn back by
16–41 mm. These folds replace a strip of cloth on the skinned surface.

Ankle and crew socks can cover 9–59% of the fitted shin above the ankle.
Exposed skin, socks and the lower garment divide one continuous mesh and
share the same skinning weights on each cut edge. Socks, tights and training
shorts reuse the room's knit normal and roughness maps. Their dyes come from
the wearer's wardrobe. Garments share the person's instance and semantic
labels. Rendered proportions follow the individual body shape.

Athletic shoes have a separate dye stream. Textile uppers range from charcoal
and off-white to navy, sage, berry, violet and clay. Molded soles can be
dark, light or gum rubber, with tonal or contrasting cords. Colour sampling
preserves the fitted last, pedal contact and foot pose.
In 2,048 seeded shoe programs, 653 uppers were dark, 483 light and 912
coloured. All nine upper and sole colour-family combinations appeared.

| Conditional wardrobe sample | Hems above the knee | Fraction |
|---|---:|---:|
| Blazer, ordinary activity | 44 / 2,048 | 2.1% |
| Tee, ordinary activity | 443 / 2,048 | 21.6% |
| Cycling | 1,149 / 2,048 | 56.1% |
| Treadmill | 978 / 2,048 | 47.8% |
| Mat exercise | 383 / 2,048 | 18.7% |
| Court practice | 1,302 / 2,048 | 63.6% |

Each row uses the same 2,048 seeds with the indicated wardrobe context fixed.
Room layout, attendance and activity sampling determine how often each context
appears in a dataset. The diversity audit exports `human_lower_garment`,
`human_turnup_width_rest_m` and `human_sock_shin_fraction`.

An independent mesh check used two actual occupants apiece from cycling
studios, mat studios, fitness rooms and seated workplaces.
Across nine playback positions including a seek, all 646 sock-edge and 660
trouser-edge vertices checked on both materials stayed within 0.01 mm of
their partners. One sock travelled 307 mm. Removing the socks preserved the
covered skin's surface area to within one part in a million in all eight cases.

During bends and floor reaches the solver fits the ribs and both thighs from
the wearer's mesh. It partitions each thigh into small regions, discards
regions outside the chest bounds, and checks the remaining surface vertices
against the local front and back of the ribs. A low reach can shift weight
onto the opposite planted foot and bring the reaching shoulder over the near
shoe. This fit runs during clip construction. Captures replay the resulting
joint poses.

A regression with a clothed person bending forward exposed 51 mm of thigh
penetration between the old solver's probes. Across 5,136 poses on 12 dressed
avatars, including the same person in trousers and in shorts, the revised
solver kept the tested face, forearm and thigh vertices outside the measured
rib region. This includes every frame of the bends and floor
reaches. In a separate set of 40 floor reaches from 20 people, the median
hand descent was 40 cm and both shoes stayed planted. Software Vulkan
captures of both a walk and a floor reach reproduced RGB, depth,
segmentation and joint positions when rewound to the first exposure.

For the same eight seated listeners, generator 392 produced 609,602 triangles
and generator 393 produced 559,890. Median uncached construction time was
94.21 and 91.82 ms per person respectively over eight alternating timed
batches in one test executable. The new hems use the garment surface itself,
which avoids building separate cylinders around the cuffs. These timings
measure CPU mesh construction for this seated panel.

On one standing body across 42 seeded bend or floor-reach clips per length,
the median CPU time to construct an eight-second, 160-frame clip rose from
3.49 to 6.12 ms when replacing the sparse thigh probes. For a 60-second,
1,200-frame clip it rose from 14.35 to 17.57 ms. Both runs used the new
wardrobe. The more detailed fit adds about 3 ms once per clip on this body.

## Nose and ear profiles

Generator 394 samples the bridge and tip separately from overall nose projection
and width. The bridge can move up to 4.6 mm forward or back and the tip up to
4.2 mm vertically at reference scale. The outer ear can flare or fold by up to
6.5 mm. Earlobe length and a smaller left–right difference vary independently.
Each ear fits to three landmarks on its wearer's cartilage. Haircuts use the
head dimensions measured before this fit. Old appearance records can omit
`form.profile` and replay the earlier head shape.

Each nostril moves inward along its own opening by a sampled 2.5–5.6 mm at
reference scale. Narrow openings limit that travel to preserve the surface.
The lining uses the projected opening area and fitted depth to approximate
ambient visibility at each vertex. The 70 source quads stay in the skin mesh.
Textured people share one 32 × 32 mipmapped occlusion map per room.

Across 2,048 seeded people, the largest absolute correlation among the six new
controls and the previous nose and cheek projection controls was 0.0464.
Four combinations of extreme settings on 16 fitted adults kept all 162,612
tested triangles outward-facing relative to their starting orientation. Moving
between the configured depth limits produced 2.50–2.97 mm of additional
nostril depth after fitting the sampled statures. On eight seated people,
median uncached CPU construction took 92.21 ms per person with the prior
profiles and 92.04 ms with the new profiles over eight timed batches. Their
combined dressed meshes contained 559,890 and 559,941 triangles respectively.

In four close-ups of two occupants of coworking room 543, replacing the
occlusion map with white made 100–160 person pixels per view measurably
brighter. The test used a threshold of 0.0001 in the linear red channel.
Calibration, depth and segmentation matched exactly at the same exposure.
A separate walking capture reproduced RGB, depth, segmentation and joint
positions when rewound. Both fixtures ran on software Vulkan.

## Short hair and exposed scalp

Generator 395 lets a short cut recede at the forehead and temples, open at the
crown, or do both. The width and depth of the recession, central forelock,
offset and aspect of the crown, and width of the transition vary by wearer.
Some openings meet across the top while retaining hair above the ears and at
the nape. Buzz, side-parted, swept, tightly curled and pixie cuts can use this
profile when worn without a fringe. `hair_program.coverage` records the sampled
parameters. An omitted field replays the earlier cut.

The fitted hair mesh exposes the underlying head. Its edges taper into the
wearer's skin. A head-relative texture blends skin and fibre pigment through
the thinning region and has continuous coordinates across the crown and nape.
Each affected person uses one opaque 128 × 128 color map with eight mip levels
(87,380 bytes). The hair uses its existing material slot and head binding.

Across 4,096 seeded adults, 109 had frontal recession alone, 77 had a crown
opening alone, and 110 had both. Of the latter, 23 had a continuous band of
exposed skin from forehead to crown. Another 200 sampled a bare scalp and 3,600
retained their existing cuts. These frequencies describe the generator's sample.
The metrics export records all five counts under `human_scalp_coverage`.
The front and crown size distributions count only the people who wear each
feature.

Four calibrated 320 × 320 views of two seated occupants of coworking room 550
tested the visible surface. At 377 pixel centers, the full cut had covered the
scalp by at least 1 mm and the new cut exposed it. Each pixel kept the person
label. The 95th-percentile difference between exported depth and an independent
projection of the underlying head mesh was 0.001 mm on software Vulkan.
On nine matched adults, skeletal joints and every non-hair mesh matched the
full-cut control. Their hair meshes contained 83,560 triangles combined,
down from 113,731.

For eight affected adults in seven alternating warm batches, median uncached
CPU mesh construction was 105.14 ms per person with the full cuts and 101.62 ms
with partial coverage. A separate eight-wearer panel took 4.58 ms per person
to generate the color map including its mips. These are local test-build
measurements with two assigned CPU cores. GPU training throughput was outside
this measurement.

## Eye sockets, eyelids and gaze

Generator 396 samples eye spacing, the tilt between the inner and outer
corners, a smaller difference between the two sides, and fullness above and
below the mobile lids. The shape is fitted after the wearer's gaze and eyelid
expression. Each globe translates with its socket. Iris projection, brows and
spectacles use the fitted eye centres. The camera-facing surfaces, depth and
moving-person skinning all use the same mesh.

Among 4,096 sampled adults, the 5th to 95th percentile range for the change
in distance between the eyes was −4.40 to +4.32 mm at reference scale. The
outer-corner tilt spanned −5.42° to +5.33° over those percentiles. The
corresponding ranges for added upper and lower lid fullness were 0.16–3.23 mm
and 0.13–2.47 mm. These describe variation added to the existing fitted
heads. The largest absolute pairwise correlation among the five shape controls,
the two lid pigments, resting eyelid angle, stature, skin pigmentation,
shirt green channel and iris radius was 0.035 in this sample.

The lash roots follow the existing upper and lower lid edges. Each has a
separately sampled pigment strength that fades towards the tear duct and the
surrounding skin. The color uses a filtered strip in the wearer's existing
opaque skin atlas. Saved people can omit `appearance.form.orbits` and
`appearance.face.complexion.pigment.lid_margins` to replay the earlier shape
and color. Population metrics report all seven controls.

Four calibrated close-ups of two seated people in coworking room 543 compared
captured depth with an independent projection at 643 pixels affected by the
fit. At 23 of those pixels the visible surface switched between skin and globe.
All kept the person label. The 95th-percentile depth difference was 0.001 mm.
At a fixed exposure, removing just the lash-root tint brightened 196–361
person pixels in each 320 × 320 view. Depth and semantic images matched
byte-for-byte. A separate walking fixture reproduced its RGB, depth,
segmentation and joints on rewind. Both fixtures used software Vulkan.

The same eight dressed adults took a median 98.81 ms per person to construct
under generator 395 and 98.07 ms under generator 396 in nine interleaved,
uncached CPU batches. The new controls use the existing skin mesh and atlas.

## Measured appearance space

A consecutive 256-room audit at furniture density 0.65 and human density 0.7
sampled 1,367 people. Every room passed layout and clearance validation, and actual
mesh construction was audited for all seeds. Sampled outfits were polo 246,
cardigan 234, knitwear 230, shirt 229, blazer 219 and tee 209. Each of eight groom
selectors appeared 154–180 times; dimensions and fields vary within selectors.
Full categories, scalar histograms and placement heatmaps are in
[metrics.json](https://github.com/mosure/bevy_zeroverse/blob/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/human_quality/metrics.json).

| Continuous control | P05 | Median | P95 |
|---|---:|---:|---:|
| Neckline depth, m | 0.0129 | 0.0615 | 0.1100 |
| Garment ease, m | 0.0087 | 0.0163 | 0.0241 |
| Trouser ease, m | 0.0059 | 0.0140 | 0.0222 |
| Knee-to-ankle trouser coverage | 0.256 | 0.891 | 0.983 |
| Leg straightness | 0.187 | 0.538 | 0.931 |
| Hem width factor | 0.734 | 1.029 | 1.314 |
| Torso drape | 0.213 | 0.544 | 0.880 |
| Local fold amplitude, m | 0.00098 | 0.00240 | 0.00388 |
| Shoe toe room, m | 0.0055 | 0.0104 | 0.0154 |
| Shoe sole height, m | 0.0107 | 0.0180 | 0.0252 |
| Shoe collar raise, m | 0.0020 | 0.0247 | 0.0475 |
| Shoe toe roundness | 2.388 | 3.287 | 4.122 |
| Hair volume factor | 0.606 | 1.091 | 1.597 |
| Brow width, m | 0.0348 | 0.0420 | 0.0492 |

These are sampled controls, not perceptual distances. For collared outfits the
effective neckline depth is reduced during construction. Clothing remains a
body-derived shell: the audit contains 937 person faces below its area tolerance
across 143,679,225 total triangles. Architecture and furnishings had no such
faces. [Per-seed topology](https://github.com/mosure/bevy_zeroverse/blob/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/human_quality/geometry_audit.json) retains
these counts; this qualification does not assert universally nondegenerate people.

## Motion programs and admission

Motion remains optional: absent policy creates no worker, device or model load.
Enabled generation uses the existing cached ARDY/Llama loaders, batched requests
and independent per-scene/per-actor noise. Static people remain in mixed scenes.
Travel programs sample lateral bends, partial returns and corner radii in metres.
Routing considers placed furniture and room boundaries. A fillet is accepted only
when its swept segments remain clear; otherwise the original corner is retained.
Return routes reserve a physical semicircular turnaround with offset outgoing
and incoming lanes, avoiding a zero-tangent cusp and instantaneous heading reversal.
Waypoints and headings follow the resulting route. Short return prompts explicitly
ask the actor to turn around and come back.

Locomotion admission measures maximum root excursion, allowing return walks
whose endpoint lies near their start. Stationary headings use the Anny/ARDY facing
conversion. Validation includes skinned hair, garment and face attachments at
generated and interpolated poses, with a conservative broad phase. Playback
retains bone uploads rather than performing CPU cloth simulation every frame.

Across 256 consecutive planning rooms, 414 feasible requests produced 222 distinct
texts and 82 action-program signatures. The audit observed eight gaits, 33 action
types, and locomotion, gesture, exercise, dance, floor and idle programs. Travel
recipes included 105 bends, 35 direct paths and 12 returns. Continuous speed,
amplitude, repetition timing, path shape and action ordering also vary. The pinned
tokenizer measured a maximum of 45 of 64 tokens including the header. Counts are
planning coverage, not proof the model performs every requested behavior.
See [prompt distributions and examples](https://github.com/mosure/bevy_zeroverse/blob/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/human_quality/prompt_distribution.json).

Four consecutive rooms were actually generated with the real models, two actor
slots per room, 120 frames, batch size two, ten diffusion steps and at most two
attempts. Models loaded once across the run; four generation batches and one
text-embedding cache hit were recorded. Five clips passed admission. One slot
per room in rooms 0–2 could not find a collision-free plan. These three people
retained static poses; the rooms were still captured. All five feasible model
requests passed admission, including a return march in room 0. This small run
does not establish an unrestricted model success rate.

| Room / admitted behavior | Horizontal root path, m | Waypoint error P95, m |
|---|---:|---:|
| 0 / return march | 2.648 | 0.061 |
| 1 / tiptoe | 1.333 | 0.038 |
| 2 / shuffle | 1.918 | 0.125 |
| 3 / calf raises | 0.287 | 0.054 |
| 3 / tiptoe | 2.427 | 0.087 |

Raw clips use 20 fps and 5.95 seconds. Diagnostics record root velocity,
acceleration and joint angular-speed distributions in physical units, separately
from normalized capture progress. They are not perceptual quality thresholds.
Clip joint-speed P95 ranged from 0.585 to 1.706 rad/s; longer and human-rated motion
qualification remains necessary. [Summary](https://github.com/mosure/bevy_zeroverse/blob/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/human_quality/summary.json)
links the numbers to per-clip records and all rejection reasons.

![Room 0, two views at five progress values](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/human_quality/motion_0.jpg)
![Room 1, two views at five progress values](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/human_quality/motion_1.jpg)
![Room 2, two views at five progress values](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/human_quality/motion_2.jpg)
![Room 3, two views at five progress values](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/human_quality/motion_3.jpg)

The motion gallery retains every room. Moving people were visible in room 1,
with 26,913 moving-person flow pixels summed across intervals/views. Rooms 0, 2
and 3 had no moving-person flow pixels in these views. Their hidden actors still
passed geometry admission, but those RGB captures do not establish visible
performance of the return march, shuffle, calf-raise or room-3 tiptoe behaviors.

![All five admitted clips, saved joint and trajectory replay](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/human_quality/motion_pose_replay.jpg)

The [focused replay records](https://github.com/mosure/bevy_zeroverse/blob/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/human_quality/motion_pose_replay.json)
show every admitted actor's saved Anny pose annotations
at five physical times and overlays its generated root trajectory on the timed
navigation route. It reuses the captured records without loading a model or
rendering a new mesh. This establishes pose/path inspection for hidden actors;
it cannot establish their clothing appearance in RGB.

## Production room captures and annotations

![All sixteen consecutive rooms, camera zero](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/human_quality/rooms_0_15.jpg)
![Room zero, three views and aligned annotation channels](https://raw.githubusercontent.com/mosure/bevy_zeroverse/6cc9ee235004b0e71b7eeb69bc5990375f77d48c/docs/evidence/human_quality/annotations_0.jpg)

Sixteen consecutive rooms were captured at three 512×512 views with native Auto
quality, shadows, SSAO, bloom, specular transmission and baked diffuse GI retained.
Fifteen of sixteen rooms showed people in at least one semantic view. Room 10's
people were hidden in all three views; visibility of every person is not ensured.
Each of 48 views had 6–16 semantic classes. RGB, depth, normals, position,
semantics and co-visibility passed aligned checks.
The largest per-view reprojection P99 was 0.002470 pixels, depth/position P99 was
0.000002861 m, and normal-length error was 0.000000239. Camera-pose error was zero.
Geometric attachments used direct float32 targets. Median directed peer visibility
was 56.5%; median visibility shared with any peer was 77.4%.

The four motion rooms additionally produced 40 views across five timesteps with
depth/normal/semantic and forward optical-flow/motion-vector checks. All expected
static-flow validity pixels were present; the largest static reprojection P99 was
0.002423 pixels. Flow measures displacement over the captured interval, not viewer
FPS. Final-timestep vectors and validity are zero. Capture metadata records readiness,
model admission and the policy that planned moving people are omitted from static
indirect transport while retaining live direct shadows.

## Qualification limits and reproduction

Hair remains an aggregate sculpted surface; faces, eyewear, snug cloth and
stylized footwear remain visibly synthetic. Some trousers retain overly glossy
or anatomical contours despite the sampled cut. Garments do not simulate
gravity/contact during playback. The galleries are deliberately unretouched and
retain dark views, occlusion and admission failures. No photographic accuracy
against a path tracer, broad motion success rate, unlimited-run memory stability
or ten-million-sample learning utility is established by this audit.

The final source passed 236 core tests, workspace/all-target Clippy with warnings
denied, and motion-enabled WebGPU viewer compilation. Three large qualification
tests remained explicitly ignored; browser runtime was not rerun. Native captures
used the root manifest's existing local WGPU patches, included in the source hash,
so this is not registry-only qualification. GPU activity was shared with downstream
training and these timings are not a controlled throughput benchmark. Work remains
local and unpublished.

```sh
cargo test --lib --features human_motion
cargo clippy --workspace --all-targets --features human_motion -- -D warnings
cargo check --target wasm32-unknown-unknown --no-default-features \
  --features web,human_motion --bin bevy_zeroverse
cargo run --release --example review_humans --features human_motion -- \
  out/human_review/standing --standing
cargo run --release --example review_humans --features human_motion -- \
  out/human_review/seated --seed 16
cargo run --release --example indoor_validate -- \
  --seed 0 --audit-seeds 256 --audit-geometry --cameras 3 \
  --width 512 --height 512 --renders 16 --human-density 0.7 \
  --labels --co-visibility --no-raw --asset-root "$PWD" \
  --output out/human_review/rooms
cargo run --release --example motion_validate --features human_motion -- \
  --seed 0 --seeds 256 --render-seeds 4 --flow \
  --tokenizer out/human_quality/tokenizer.json \
  --policy '{"fraction":0.8,"max_actors":2,"frames":120,"batch_size":2,"max_attempts":2}' \
  --output out/human_review/motion
```

`--tokenizer` is an optional audit input downloaded from the official ARDY text
manifest; model inference itself uses the cached model loaders. Its hash is in
the receipt. The Rust tools generate the distributions, metadata, raw diagnostics
and captures. Full records are retained locally under `out/wardrobe_quality/final_*`.
