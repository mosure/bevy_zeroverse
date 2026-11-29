# Metric scale in furnished indoor rooms

The generator samples dimensions in metres before fitting furnishings, placing people and admitting cameras. A floor-standing cabinet reserves its installed footprint, including an open door when present. A seated person's instantaneous height is measured separately from standing stature. Each object has a local frame, so turning a sofa in the room does not change its reported width.

## Sampling choices

- **Room envelopes.** Kitchenettes and full kitchens have separate floor plans and ceiling-height distributions. The kitchenette's central width, depth and height are 5.75 × 5.40 × 2.88 m. Full kitchens centre on 7.65 × 7.10 × 3.15 m. Ordinary offices, classrooms, cafés and restaurants have more probability near single-storey heights. Large offices can still have a high bay. Gymnasiums, stair halls and tiered lecture halls keep purpose-built sections. Compare the shell height with the lower clear height under a soffit or a pitched ceiling when using it as a scale reference. A US government lease template gives a 9–12 ft (2.74–3.66 m) clear-height range for its office areas. [GSA warehouse and office lease template, office ceilings](https://www.gsa.gov/system/files/Warehouse%20Lease%20Template%20L201WH%20%28Oct.%202023%29%20C.pdf)
- **Adults.** Requested standing stature has a median of 1.70 m, fifth and 95th percentiles of 1.55 and 1.86 m, and continuous tails to 1.50 and 1.95 m. Build, segment proportions, clothing and pose still vary. These are adult training-data priors. Measured stature percentiles from the US anthropometric survey provide a reference for the central mass. [NCHS anthropometric reference data, tables 9 and 11](https://www.cdc.gov/nchs/data/series/sr_03/sr03-046-508.pdf)
- **Furnishings.** The available lounge wall constrains the sofa width distribution before a product is selected. Larger lounges can contain a loveseat, a three-seater or a sectional. Chaise returns have a separate depth distribution. The appliance sampler fits compact and full-size undercounter dishwashers, and couples wide refrigerator cabinets to sufficiently tall bodies. Open-door clearance is accounted for separately. [IKEA upholstered seating dimensions](https://www.ikea.com/us/en/files/pdf/67/40/674097b2/kivik_july_2023_np.pdf) · [Bosch compact dishwasher](https://www.bosch-home.com/us/en/product/SPV68C73UC) · [Bosch full-size dishwasher](https://www.bosch-home.com/us/en/product/SHE53C85N)
- **Tabletop products.** Cans come in short, slim, standard and tall formats. Each format samples compatible diameter and height. A standard 330 ml production can measures 66 × 115.2 mm. The visible shell occupies at least 98% of the newly sampled envelope on each axis. Bottles have compact, everyday and large formats. Mug dimensions allow for the handle as well as the cup. [Crown 330 ml can dimensions](https://www.crowncork.com/beverage-packaging/products/beverage-cans/113oz-330ml-standard)
- **Seat height and posture.** Task and conference chairs have independently adjustable seat heights from 39.0 to 53.6 cm. Fixed dining and guest frames span 41.5–49.9 cm, with matching stock often sharing the same frame. Lecture and rehearsal chairs follow the proportions of the installed frame. Seat height drives the position of the cushion, arms, back attachments, clearance geometry and the occupant's pelvis. The foot or stool-rail support anchors the legs. The adult Virco 9018 has an 18-inch seat, while the Aeron product family offers different cylinders and frame sizes. These products informed the sampling ranges. [Virco 9000 Series](https://virco.com/product/9000-series-4-leg-stack-chair/) · [Aeron product dimensions](https://www.hermanmiller.com/content/dam/hermanmiller/documents/product_literature/product_sheets/aeron_chairs_product_sheet.pdf)
- **Door openings and leaves.** Single pedestrian swing doors concentrate near a one-metre jamb opening. A partition swing opening of at least 1.30 m takes a pair of leaves. Sliding installations use the available wall pocket. The measurements below distinguish the opening from the material leaf after allowing for frame and clearance. [Steel Door Institute standard opening sizes, table 1](https://steeldoor.org/ansi-250-8/)
- **Handsets.** Width and aspect ratio are coupled. Body thickness has its own distribution so a wider device can still be thin, and bulky cases remain possible. The audit measures the constructed phone including its case. Two physical references are 138.4 × 67.3 × 7.3 mm and 163.0 × 77.6 × 8.25 mm. [Apple iPhone SE dimensions](https://support.apple.com/en-us/111866) · [Apple iPhone 16 Pro Max dimensions](https://support.apple.com/en-us/121032)
- **Laptops.** Width and bezel stock determine the active display and closed lid. Five manufactured panel formats are available. The keyboard base extends 2–28 mm beyond the lid height. Opening the hinge determines the remaining tabletop clearance. Width and base depth on two commercial 13-inch models are 304.1 × 215 mm and 312 × 217.2 mm. [Apple MacBook Air specifications](https://support.apple.com/en-us/118551) · [Lenovo ThinkPad X13 specifications](https://psref.lenovo.com/Product/ThinkPad/ThinkPad_X13_Gen_1_Intel)
- **Wall controls and sockets.** The room selects an electrical convention and plate stock. Single, double and triple bays fit that stock, with separate device centers and plug-pin positions. Several British-style light switches can share one square plate. Switch centers use the local finished floor as their height reference. Service socket proposals can use a nearby worktop. Representative catalog parts include a 70 × 114 mm North American plate, an 81 × 152 mm European double frame and an 86 × 146 mm British double socket. [Leviton wallplates](https://leviton.com/products/residential/wallplates) · [JUNG double frame](https://www.jung-group.com/de-DE/p/Rahmen-2fach-alpinweiss/LS-982-WW) · [Honeywell MK double socket](https://prod-edam.honeywell.com/content/dam/honeywell-edam/hbt/en-us/documents/literature-and-specs/datasheets/ep-datasheets/HBT-EP-DATASHEETS-LOGIC-PLUS-USB-13A-SOCKET-OUTLETS-AC.pdf) · [US Access Board reach guidance](https://www.access-board.gov/aba/guides/chapter-3-operable-parts/)
- **Adult arm proportions.** Static poses sample an individual shoulder-to-wrist length and a separate upper-arm/forearm split. Both arms, skeletal annotations, gesture targets and worktop contact use the same lengths. At 1.75 m stature, the combined length has a triangular distribution centered on 55 cm with limits of 51.3 and 58.7 cm. This is a synthetic joint-center prior. Anthropometric observations support varying limb length at a given stature, although their fingertip landmarks differ from the skeleton's wrist centers. [ANSUR II upper-limb analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC11837467/)
- **Upholstered armchairs.** Upright lounge chairs sample cushion heights from 38.2 to 49.5 cm. Recliners sample 42.1–50.5 cm to accommodate the mechanism below the seat. The frame, cushion, armrests and footrest share the same vertical reference. Occupants fitted to an upright cushion use its installed height. As a product reference, the POÄNG chair has a 41.9 cm seat. [IKEA POÄNG dimensions](https://www.ikea.com/us/en/p/poaeng-armchair-brown-knisa-black-s89336023/)
- **Passenger elevators.** The fully open entrance has its own width and headroom. Its width distribution depends on the space behind the jambs. A compact center-opening car can use telescoping panels to recover a functional entrance. The car floor also sets the grip height. Grip diameter varies from 32 to 44 mm and the clear finger space behind it from 38 to 53 mm. Catalog examples include 0.80, 0.90 and 1.10 m entrances, as well as taller passenger and service doors. [KONE accessible car dimensions](https://www.kone.com/en-ae/tools-downloads/codes-standards/accessible-elevators---en-81-70-compliant-solutions.html) · [KONE door and car heights](https://assets.kone.com/adobe/assets/urn%3Aaaid%3Aaem%3Ac03f03cb-765c-46ac-b891-e2197156a936/renditions/original/as/KONE-TranSys-planning-guide-SOISOF-251_tcm23-145063.pdf)
- **Manual fire-alarm stations.** Pull levers use portrait cases. Resettable call points use a near-square case, with independent mounting depth. Installation measures to the operable face from the local finished floor. Lever centers span 1.067–1.218 m. Resettable points include lower accessible positions and extend to 1.46 m. For comparison, a common Apollo unit measures 90 × 90 mm and Honeywell's installation guide measures the call-point height to the frangible element. [Apollo dimensions](https://apollo-fire.co.uk/products/xp95/mcp/sa5900-908apo-intelligent-manual-call-point/) · [Honeywell manual-station reference](https://buildings.honeywell.com/ca/en/products/by-category/fire-life-safety/manual-call-points-pull-stations-and-panic-buttons/manual-call-points-pull-stations/5140mpsmanual-fire-alarm-pull-station) · [Honeywell Gent installation guide](https://buildings.honeywell.com/content/dam/hbtbt/en/documents/downloads/GEN031%20Design%20Installation%20Guide%20complete.pdf)
- **Adult leg and trunk proportions.** At 1.75 m stature the summed hip–knee and knee–ankle lengths have a triangular distribution centered on 0.86 m, with a 0.036 m tail on either side. The thigh-to-shin split varies independently. The pelvis-to-neck length compensates so changing leg proportions preserves standing stature. Seated poses use the installed seat height. These joint-center lengths are synthetic priors. Adult anthropometric observations of sitting height and leg length use different landmarks. [Adult leg length and sitting height study](https://www.tandfonline.com/doi/full/10.3109/03014460.2012.739643)
- **Desktop monitors.** The available slot sets the maximum panel width. The sampler chooses 5∶4, 4∶3, 16∶10, 16∶9 or ultrawide 43∶18 stock, with four pivoted portrait formats. Older near-square panels favor smaller desktop sizes. The side borders, lower chin, clearance under the panel and stand tilt have separate metric dimensions. A curved display’s format is measured along the glass. Two reference products have active areas of 527.04 × 296.46 mm and 799.8 × 334.8 mm. [Dell U2414H product sheet](https://i.dell.com/sites/doccontent/shared-content/data-sheets/en/Documents/NA-dell-ultrasharp-24-monitor-u2414h-brochure.pdf) · [Dell U3425WE product sheet](https://www.delltechnologies.com/asset/en-us/products/electronics-and-accessories/technical-support/dell-ultrasharp-34-curved-thunderbolt-hub-monitor-u3425we-datasheet.pdf)
- **Stair handholds.** Stair-hall and mezzanine flights have a separate round grip on the walking side of each guard. Its height follows the leading edges of the actual treads and levels out at intermediate and upper landings. The diameter and space for fingers vary independently. The US Access Board gives a top height of 34–38 inches above stair nosings, a circular diameter of 1¼–2 inches and at least 1½ inches of knuckle clearance. These dimensions inform the synthetic fixtures. [US Access Board stairway guide](https://www.access-board.gov/ada/guides/chapter-5-stairways/)
- **Adult eyes.** Iris diameter is sampled in physical metres and preserved when scaling or posing the person. Pupil size also varies with individual optics and room illuminance. The synthetic prior uses adult visible horizontal corneal diameter as a reference for the apparent iris boundary. A study of adults aged 40–64 in Shahroud, Iran, measured a mean of 11.8 mm and a two-standard-deviation interval of 10.8–12.8 mm. [Population study of adult corneal diameter](https://pubmed.ncbi.nlm.nih.gov/27239570/)

## Measurements in furnished rooms

### Desktop displays, stair handholds and adult eyes

Generator 348 placed 42,814 objects across 148 kinds and 2,508 adults in 660 furnished rooms. All 33 room programs passed. The sample included 342 desktop monitors, 34 stair installations and 2,903 chair–worktop pairs. All pairs passed the work-surface clearance check. The room shell, door opening and door leaf distributions reproduced those from generator 347 on the same seeds.

| Measurement in the generated rooms | 5th percentile | Median | 95th percentile | Instances |
|---|---:|---:|---:|---:|
| Landscape monitor image diagonal, frontal cm | 37.3 | 54.8 | 77.1 | 290 |
| Portrait monitor image diagonal, cm | 43.7 | 55.7 | 73.1 | 52 |
| Landscape monitor side border, mm | 4.4 | 8.7 | 18.2 | 290 |
| Landscape monitor clearance under the enclosure, cm | 4.9 | 10.0 | 16.7 | 290 |
| Stair grip top above the tread nosings, cm | 88.9 | 92.3 | 94.9 | 34 |
| Round grip diameter, mm | 33.0 | 37.6 | 45.4 | 34 |
| Clear flight width between both grips, m | 0.95 | 1.15 | 1.41 | 34 |
| Adult standing stature, m | 1.54 | 1.68 | 1.85 | 2,508 |
| Nominal iris diameter measured on the assembled eye, mm | 11.0 | 11.8 | 12.7 | 118 |

The prior portrait panels had width-to-height ratios of 0.66, 0.82 and 0.98 at the same three percentiles. The fitted panels measure 0.56, 0.56 and 0.80. Their widths and stand heights remain continuous. Across 256 separately assembled monitors, the active glass fit all five landscape and four portrait formats and stayed inside the reserved volume. On curved products the test measures the horizontal arc on the assembled glass. The population table gives the front-facing chord.

The stair test casts rays against both rails at every leading tread edge in 36 stair halls. It checks horizontal passage width on the finished mesh and the level handhold on elongated landings. A further 128 mezzanine fixtures check geometry, surface winding and collision bounds. Door clearance includes both jambs, the head and the swing stops. A regression compares those bounds with the assembled fixed faces on 256 hinged, paired, sliding and telescoping door programs. The central walking route is tested with the door open.

Three adult identities were each rebuilt at 1.50, 1.75 and 1.95 m. The measured iris diameter stayed within 0.07 mm of each individual's sampled diameter on the posed and animation-ready meshes. A lossless native capture of coworking room 90101 checked calibration, person semantics, pose, depth, normals, world positions and co-visibility from two viewpoints using software Vulkan. All 50,709 and 39,435 labeled person pixels respectively agreed with calibrated depth and world position under the capture test’s tolerance. The 74 targeted native checks, strict Clippy and the human-motion WASM viewer build passed.

Median CPU time to generate a furnished manifest was 9.79 ms on generator 347. Two runs of generator 348 on the same pinned CPU took 9.89 and 10.36 ms. A run between them with the same geometry and unshared monitor and door calculations took 10.33 ms. All three generator 348 runs returned identical scale measurements and admission counts. These local test-profile timings exclude camera search, mesh assembly, GPU rendering and training.

### Passenger elevators, wall stations and adult limb proportions

Generator 347 admitted 42,763 objects of 148 kinds and 2,503 adults in 660 furnished rooms. The matched generator 346 run admitted 42,761 objects and 2,508 adults. All 660 layouts passed on both runs. Each run inspected 2,723 constructed object meshes and all 2,895 chair–worktop pairs.

| Functional measurement | Previous 5th / median / 95th | Current 5th / median / 95th | Current count |
|---|---:|---:|---:|
| Fully open passenger elevator entrance, cm | 70.8 / 97.3 / 123.1 | 83.6 / 98.8 / 123.4 | 50 |
| Clear height above elevator sill, cm | 205.2 / 223.3 / 240.0 | 206.8 / 214.8 / 224.3 | 50 |
| Elevator handrail axis above car floor, cm | 86.6 / 104.0 / 119.3 | 85.4 / 88.1 / 91.3 | 50 |
| Pull-lever center above finished floor, cm | 107.3 / 121.6 / 132.4 | 107.5 / 114.2 / 120.1 | 284 |
| Resettable call-point center above finished floor, cm | 107.5 / 119.8 / 133.6 | 110.3 / 133.6 / 141.4 | 307 |
| Hip-to-ankle chain, normalized to 1.75 m stature, cm | 86.0 / 86.0 / 86.0 | 83.4 / 86.0 / 88.5 | 2,503 |
| Pelvis to neck, normalized to 1.75 m stature, cm | 55.0 / 55.0 / 55.0 | 52.5 / 55.0 / 57.6 | 2,503 |

The narrowest open elevator entrance measured 80.5 cm, up from 69.2 cm. Median casings measured 102 × 139 mm on pull levers and 91 × 92.5 mm on resettable points. The middle 90% of admitted adult statures spanned 1.54–1.85 m. Room shells, pedestrian doors, stair flights and seat-to-worktop clearances reproduced the preceding distributions on these seeds.

Mesh tests measured clear openings, fully parked leaves and grip height in 192 elevator installations. A two-camera software Vulkan capture followed one operating car through six instants at 192 × 192 pixels. Rewinding reproduced RGB, depth, normals, positions, semantics and co-visibility byte for byte. The largest door-motion reprojection error was 0.000055 pixels. A separate test placed manual alarm controls on exit landings above and below the room floor.

At fixed standing stature, 1,024 poses retained their ankle support and reproduced their segment lengths. In 46 dressed seating fixtures, signed garment-to-cushion contact ranged from −11.9 to +8.7 mm. Soles met the floor within 3 mm and measured thigh and shin lengths matched the pose within 1 mm.

A person settling at a tight worktop can draw both feet back by 8–29% of their own shin length. This posture is tried after the ordinary poses at that placement. The solver checks the table, other occupants and the chair underframe, including the space taken by the shoes, clothing and the final seat fit. Since the legs and chair move together, the chair-frame check can be reused across insertion depths. In 96 fixture combinations, six had clearance for this alternative. At the table edge, a movable occupied chair can also turn 7–17° in either direction at up to six candidate depths. The solver tries the original angle first.

Two runs of the 660-room audit reproduced all measurements apart from elapsed time. Median CPU manifest generation took 10.50 and 10.14 ms per room against 10.66 ms on the preceding generator. Both runs admitted eight people using the feet-back posture, with heel setbacks of 3.8–11.5 cm. This timing covers furnished rooms with zero cameras. Hardware rendering throughput and downstream model generalization were outside this comparison.

The separate 1,024-seed mixed-room survey measures how occupant stature relates to the position of the actual seat pan relative to the worktop. Among 33 adults whose pan extended under the top, stature had 5th, 50th and 95th percentiles of 1.51, 1.60 and 1.82 m. For the other 1,985 adults in paired chairs the same percentiles were 1.54, 1.67 and 1.85 m. The under-table sample includes tall adults and has a shorter median. This conditional difference matters when using the scenes to train a scale estimator.

The three-camera replay of the same 1,024 seeds reproduced every manifest and passed the chair, clothing and table contact checks. Of 4,720 paired chairs, 668 extended under the tabletop, including 33 occupied seats. Eight of those occupants had a hand over the table. Across the whole replay, 53 people made supported tabletop contact with 66 palms. The 46 targeted native tests also covered a fully meshed four-camera room in each of the 33 programs. Strict native Clippy and the WASM WebGPU viewer build check passed.

### Previously qualified furnishings and body dimensions

Generator 346 admitted 42,761 objects from 148 categories and 2,508 adults in 660 rooms spanning 33 programs. All layouts passed. The audit built 2,723 object meshes and checked all 2,895 chair–table or chair–desk pairings. The following measurements use identical seed and room-configuration lists for both generators. Counts can differ because a resized object or posed person must still fit.

| Measurement | Previous 5th / median / 95th | Current 5th / median / 95th | Current instances |
|---|---:|---:|---:|
| Laptop base depth as % of width | 49.0 / 78.5 / 109.9 | 61.9 / 68.8 / 76.0 | 552 |
| Laptop active display diagonal, cm | 29.3 / 36.3 / 43.3 | 30.2 / 36.4 / 44.2 | 552 |
| Shoulder-to-wrist length at 1.75 m stature, cm | 55.0 / 55.0 / 55.0 | 52.5 / 55.0 / 57.5 | 2,508 |
| Upholstered lounge chair seat, cm | 47.0 / 47.0 / 47.0 | 40.2 / 44.0 / 48.3 | 59 |
| Polarized outlet plate width, mm | 60 / 135 / 231 | 70 / 74 / 124 | 1,886 |
| Round-well outlet plate width, mm | 59 / 136 / 233 | 80 / 86 / 220 | 1,908 |
| Three-pin outlet plate width, mm | 60 / 132 / 231 | 85 / 145 / 151 | 1,792 |
| Switch center above finished floor, polarized convention, m | 1.03 / 1.24 / 1.47 | 0.98 / 1.10 / 1.25 | 389 |

The other two switch conventions had median control heights of 1.12 and 1.10 m. Across all three conventions, 1,179 switches and 5,586 wall outlets were present. The fitted plate regressions intersect the constructed faces and pin recesses in single, double and triple installations. Laptop tests measure the active screen on the mesh and check that the folded lid would cover the keyboard deck.

The room, door and stair measurements reproduced the previous sample. The median mezzanine riser and tread were 15.9 and 30.8 cm. Median shell heights were 2.81 m in kitchenettes, 3.10 m in open offices and 9.49 m in gymnasiums. The middle 90% of admitted adult statures spanned 1.54–1.85 m.

Of 668 tucked chairs in the independent 1,024-room three-camera replay, 33 were occupied. The actual meshes passed tabletop clearance and contact checks for 55 people and 69 supported palms across that replay. In 46 separate dressed-person fixtures, signed seat contact ranged from −10.0 to +9.8 mm and both shoes met their support. A 160-seed upholstered-chair test compared current and archived cushions and checked the recliner mechanism against the floor.

Median CPU time to generate the furnished manifest was 10.06 ms before tuning and 9.85 and 9.92 ms on two runs after tuning. The two current runs matched on every reported measurement apart from elapsed time. These timings cover generation with zero cameras. GPU rendering and training throughput were outside this measurement. The targeted native suite passed 111 checks, including complete camera-equipped meshes across all programs. Strict native Clippy and the WASM target check for the WebGPU viewer also passed.

### Room envelopes, furniture and access in the preceding sample

Generator 345 produced 660 valid rooms across 33 explicit programs. They contained 42,285 placed objects of 148 kinds and 2,520 adults. The audit constructed 2,711 object meshes. Each row below gives percentiles of placed instances. The shell-height rows each include 20 rooms, so their tail estimates have limited precision.

| Measurement | Instances | 5th percentile | Median | 95th percentile |
|---|---:|---:|---:|---:|
| Kitchenette shell height, m | 20 | 2.68 | 2.81 | 3.07 |
| Open-office shell height, m | 20 | 2.85 | 3.10 | 6.87 |
| Classroom shell height, m | 20 | 3.14 | 3.37 | 4.27 |
| Gymnasium shell height, m | 20 | 7.70 | 9.49 | 10.56 |
| Adult standing stature, m | 2,520 | 1.54 | 1.68 | 1.85 |
| Single swinging door, jamb width, m | 298 | 0.95 | 1.01 | 1.24 |
| Single swinging door, physical leaf width, m | 298 | 0.91 | 0.97 | 1.19 |
| Desk worktop height, cm | 1,540 | 71.3 | 75.2 | 79.6 |
| Kitchen counter height, cm | 47 | 86.3 | 89.9 | 92.7 |
| Sofa width, m | 115 | 1.38 | 1.84 | 2.87 |
| Dishwasher width, cm | 20 | 44.3 | 59.2 | 60.2 |
| Drink-can height, cm | 404 | 9.3 | 12.2 | 16.8 |
| Water-bottle height, cm | 534 | 14.8 | 21.0 | 28.3 |
| Constructed handset length, mm | 1,016 | 130 | 147 | 168 |
| Constructed handset width, mm | 1,016 | 64 | 72 | 81 |
| Constructed handset thickness, mm | 1,016 | 6.5 | 8.3 | 11.8 |

The specified handle mounting heights spanned 0.91–1.09 m above the local floor across 975 door installations. The 34 mezzanine stair flights had rises of 14.5–17.3 cm and treads of 28.2–34.4 cm. The highest standing desk reached 1.19 m. In 119 constructed human meshes, standing rest stature agreed with the sampled stature to within 0.01 mm. These distributions describe this generator configuration. Establishing real-world prevalence or a downstream training benefit would require a separate evaluation.

Outside the tuned categories, the placed envelopes covered laptops 27–43 cm wide (529 instances), waste bins 26–92 cm tall (330), and plants 8 cm–3.51 m tall (3,500). Wall displays ranged from 0.33 to 3.85 m wide (333). These measurements use complete assemblies. For example, the height of a desktop monitor includes its stand.

### Seats and working surfaces

| Installed dimension | Instances | 5th percentile | Median | 95th percentile |
|---|---:|---:|---:|---:|
| Task and conference pan height, cm | 1,106 | 40.9 | 45.9 | 50.6 |
| Fixed dining and guest pan height, cm | 1,842 | 43.1 | 45.5 | 47.9 |
| Teaching and rehearsal pan height, cm | 609 | 43.9 | 45.8 | 47.8 |
| Task and conference seat to worktop, cm | 796 | 23.0 | 29.2 | 35.4 |
| Fixed dining and guest seat to worktop, cm | 1,521 | 24.8 | 29.4 | 34.1 |
| Teaching seat to worktop, cm | 51 | 25.0 | 29.5 | 31.2 |
| Stool seat to worktop, cm | 483 | 24.3 | 27.7 | 31.1 |

In the preceding generator, all 3,568 sampled upright task, fixed-frame and teaching seats had the same nominal 47 cm pan. Older saved chair geometry retains that datum. In generator 345, the 2,895 chair–desk or chair–table pairs all passed the working-floor check. An intermediate sample exposed eight pairs across steps in seven rooms. Three had desktops below the seat. Placement now checks the installed floor elevations while assembling the workstation, so a desk can be tried at another location.

A separate test assembled 40 dressed occupants, with statures of 1.51–1.87 m and seat heights of 40.9–52.1 cm. The lowest signed gap between posterior garments and the constructed seat ranged from −10.0 to +9.8 mm. Negative values represent local overlap. The soles met the floor within 3 mm and the fitted thigh and shin lengths agreed with the pose within 1 mm. Chair placement reserves the bounded final skin-fit adjustment. A listener whose original gesture conflicts with the table can draw in their hands and feet or sit back. At most two further poses are checked, preserving the same body, seat and activity. At human density 0.65 the matched rooms admitted 2,520 adults, compared with 2,581 previously, a 2.4% decrease in realized occupancy.

For an occupied movable chair, placement can also try a small lateral offset near the table edge to clear its legs or pedestal. The search retains all 24 straight insertion depths. At most eight depths offer a left and right alternative, capped at 18 cm each. The moved chair, person, screens and nearby occupants must all clear the resulting placement.

In a separate replay of 1,024 consecutive mixed rooms with three cameras and human density 0.70, 667 of 4,720 paired chairs extended under the tabletop. Of those, 32 were occupied and 635 were empty. The occupied chairs included 18 listeners, three people gesturing in conversation and 11 working. Mesh checks found nine of these occupants with a hand above the worktop. Across the whole replay, 56 people had explicit table contact involving 70 palms. All layouts reproduced exactly from seed and passed the geometric contact checks.

Two runs on generator 345 measured 10.02 and 10.45 ms median CPU manifest time per room. The same seeds took 9.94 ms on generator 344. The two runs give a 0.8–5.1% range above that baseline. These single-machine timings exclude camera search, mesh construction, rendering and training.

The 99 targeted native checks included eight fully meshed three-camera rooms, 192 furnished kitchens, chair and door construction, human proportions, shoes, hands and clothing clearance. A separate test generated a four-camera room in each of the 33 programs through the Mixed sampler, validated the full geometry and reproduced each manifest from seed. The human-motion WebGPU viewer compiled for WASM and strict native Clippy passed.

## Reproducing the measurements

The CPU audit generates 20 furnished rooms per explicit room program, with seeds beginning at 43200, human density 0.65, and furnishing densities 0.35, 0.65 and 0.90. It measures every placed object's local envelope, every handset mesh and up to 12 constructed meshes per other observed kind.

The `installations` records include desktop monitor active width, height, frontal diagonal, bezel and stand clearance, laptop chassis and active panel dimensions, elevator clear openings and grip axes, manual alarm casings and control centers, faceplates grouped by electrical convention, and shoulder-to-wrist length on the posed joints. The socket record distinguishes the mounting root, plate center and first available electrical contact. The `people` records include normalized leg and trunk measurements. In the first room of each program, the audit also measures iris diameter from the gradient of the optical texture coordinates across the assembled eye triangles. The stair records distinguish overall flight width from the passage between installed grips. Other records cover seat-to-worktop clearance in world coordinates, door jambs and physical leaves, handle and stair dimensions, and human rest and posed heights in the first room of each program. The JSON gives counts, extrema, fifth percentiles, medians, 95th percentiles and individual anomalous workstation pairs.

The population audit times manifest generation separately from geometry inspection and uses zero cameras. A separate regression builds three-camera rigs and validates complete meshes in eight representative programs. A chair mesh regression compares intersections with the current pan against the corresponding archived chair. A dressed-body regression intersects posterior garments with the actual seat, checks the floor under the soles and verifies the lengths of both legs.

Use the `measure_occupied_worktop_scale` test filter in the command below to repeat the 1,024-seed occupant-stature survey. The `tucked_seating_and_surface_programs_cover_occupied_and_empty_cases` test uses those seeds with three cameras and checks individual garment and chair vertices against the table.

```sh
ZEROVERSE_METRIC_SCALE_REPORT=scale.json cargo test --locked -p bevy_zeroverse --features human_motion,burn/flex --lib \
  measure_furnished_room_metric_scales -- --ignored --test-threads=1
```
