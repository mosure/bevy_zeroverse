# Room composition and variation

A caller asking for a conference room should get somewhere people can meet. Today `Mixed` also chooses a named profile up front. For mixed datasets, a name could instead express a preference, such as sampling workplaces more often, or describe a space after it has been furnished. A sample can be recognizably single-purpose, serve several uses, or simply be the stretch of space between them. [Current Mixed sampler](../src/scene/procedural_indoor/layout/prior.rs)

## Where does the room name carry useful information?

Some boundaries are already soft. In the 0.85.1 census, café seed `910544` and classroom seed `910750` both have floor spans of about 8.8 × 10.4 m. A change intended to diversify those rooms might yield more from the placement of windows, the arrangement of furniture or the way people use the space than from widening their size ranges. [Seed pair and census](qualification/room_composition_0851.json)

In generator 429, every lecture hall drew its shell height from 5.5–6.2 m before building the seating tiers. Generator 430 samples headroom above the upper tier and derives shell height from the seating program. The aisle, seating banks and stepped floor use the same route. [Room sizing and seating tiers](../src/scene/procedural_indoor/layout/functional/architecture.rs)

## Directions worth exploring

Imagine an upstairs workshop converted to a studio. The deep window reveals, exposed pipes and worn floor could survive the conversion. At the start of a class, stools might be pulled around a demonstration bench. At closing time, the same room might have stacked stools and open floor. Those are different training scenes even with the same inventory of objects. In a purpose-built gym, court dimensions and overhead clearance can shape the building itself.

A change can follow whichever of these relationships looks weak in the images. For architecture, that might mean reusing a shell across several uses. For materials and lighting, an adjoining space could inherit the same floor and window light while a refurbished corner has newer finishes and a task light. For furnishings and motion, an existing group of chairs can face a speaker, gather around a table or sit empty. The current activity weights, placement relationships and lighting controls give us places to try those ideas individually. [Activity sampling](../src/scene/procedural_indoor/program/activity.rs) · [Placement relationships](../src/scene/procedural_indoor/program/relationships.rs) · [Lighting](../src/scene/procedural_indoor/domain.rs)

## Choosing the next change

Start with a side-by-side review of captured views. Compare rooms with the same name that look different, and rooms with different names that look alike. Pick a repetition that matters in the images and trace it to the sampler. For example, chairs facing a board give a reconstruction model a sensible clue. If ceiling finish seems to give away the hidden seat layout, swap finishes between matched rooms. Keep geometry and camera poses fixed in each pair and check whether the model moves a predicted seat when only the finish changed.

Judge each prototype on what it changes. A layout edit calls for checking support, clear routes and camera overlap. An appearance edit calls for checking the same surfaces across calibrated views. Reuse the room’s existing clearance and placement data where possible, and include failed fits when timing slow seeds. Keep the world and motion reproducible as camera settings change.

For a promising training change, compare reconstruction on real rooms, completed capture throughput and committed training images/s at matched queue inventory. The existing Stage 4.1 production target is 32 committed images/s. [Production workload and measurement context](qualification/room_composition_0851.json)

## Measured results

A matched seed census and calibrated captures measure which furnishings appeared and which surfaces the cameras actually shared. The latest comparison covers 24 hallways, four stockrooms, checkout lighting at matched exposure, circulation in dining and teaching rooms, workshop floor finishes and the topology exported with a sample. [Local room use and cross-view visibility](qualification/local_room_use.md#fitted-service-rooms-aisles-and-working-finishes)
