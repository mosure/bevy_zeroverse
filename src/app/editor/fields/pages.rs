//! Primary controls grouped by user task.
use super::*;
pub(super) fn base(page: Page, state: &EditorState) -> Vec<Item> {
    match page {
        Page::Scene=>vec![
            section("scene.generation", "Room & generation", "Changes apply when you press Apply or Next."),
            choices("/scene_type","Scene type",&[("Procedural indoor","ProceduralIndoor"),("Zeroverse objects","Object"),("Semantic room","SemanticRoom"),("Primitive room","Room"),("Cornell cube","CornellCube"),("Human","Human"),("Custom","Custom")],"Every existing scene mode remains available."),
            text("/indoor_seed","Room seed","Exact 64-bit integer. Empty chooses a random seed on generation."),
            choices("/indoor_layout","Room program",&[("Mixed · all room types","Mixed"),("Conference","Conference"),("Open office","OpenOffice"),("Coworking","Coworking"),("Training","Training"),("Breakroom","Breakroom"),("Kitchenette","Kitchenette"),("Kitchen","Kitchen"),("Elevator landing","ElevatorLanding"),("Cafe","Cafe"),("Cafeteria","Cafeteria"),("Restaurant","Restaurant"),("Fitness room","FitnessRoom"),("Gymnasium · court sports","Gymnasium"),("Locker / changing room","LockerRoom"),("Cycling studio","CyclingStudio"),("Yoga studio","YogaStudio"),("Grocery store","GroceryStore"),("Clothing store","ClothingStore"),("Laundromat","Laundromat"),("Hallway / corridor","Hallway"),("Stair hall","StairHall"),("Courtyard","Courtyard"),("Classroom","Classroom"),("Music rehearsal","RehearsalRoom"),("Lecture hall","LectureHall"),("Showroom","Showroom"),("Gallery","Gallery"),("Public suite","PublicSuite"),("Reception","Reception"),("Workshop","Workshop"),("Lounge","Lounge"),("Library","Library"),("Studio","Studio")],"Mixed samples every room type. About one in five is an open office, conference room or coworking space. Choose a specific type to use it for every seed."),
            section("scene.automation", "Variation & automation", "World orientation and automatic scene changes."),
            toggle("/rotation_augmentation","Randomize world orientation","Dataset augmentation applied during generation."),
            num("/regenerate_ms","Next scene interval (ms)",0.,60000.,1000.,"Minimum time to display each room. The next indoor seed prepares during playback. Set to 0 to stop."),
        ],
        Page::Cameras=>vec![
            section("cameras.rig", "Placement & baseline","Spacing and overlap are constrained together."),
            num("/num_cameras","Capture views",0.,16.,1.,"0 uses only the editor view. Co-visibility supports up to 16 views."),
            toggle("@multiview","Coordinate views","Require shared geometry with a reference camera or a connected camera graph."),
            toggle("@ceiling_mount","Include ceiling cameras","Enable a per-camera ceiling probability, independent lens distribution and optional ceiling rails. Room settings stay active for the other cameras."),

        ],
        Page::Appearance=>{let mut items=vec![
            section("appearance.surfaces", "Surfaces & materials","Independent seeds preserve layout, geometry and cameras."),
            text("/indoor_appearance/material_seed","Material seed","Empty follows the room seed; set an integer to lock surfaces."),
            num("/indoor_appearance/material_detail","Material relief & contrast",0.,1.,0.01,"1 retains full procedural PBR detail."),
            section("appearance.lighting", "Lighting & exposure", "Vary illumination independently from surfaces and geometry."),
            text("/indoor_appearance/lighting_seed","Lighting seed","Empty follows the room seed; changes sun, sky and electric lighting."),
            num("/indoor_appearance/illumination_scale","Illumination multiplier",0.05,1.,0.01,"Uniformly dims sun, sky, electric and ambient lighting."),
            num("/indoor_appearance/exposure_ev100_offset","Exposure offset (EV100)",-2.,2.,0.05,"Positive values darken the image. Negative values brighten it."),
        ];
        items.extend(super::sensor::controls(state));
        items.extend([
            section("appearance.quality", "Rendering quality","Full supported effects are enabled by Auto."),
            toggle("/indoor_gpu_materials","Bake materials on GPU","Caches the same PBR recipes on the rendering device. Unsupported programs and devices use CPU synthesis."),
            choices("/indoor_quality","Quality",&[("Auto · platform supported","Auto"),("Portable · reduced effects","Portable")],"Portable omits shadows, GI, SSAO, bloom and refraction."),
            num("/indoor_gi_rays","Indirect-light rays / probe",64.,16384.,64.,"Native Auto only. More rays reduce bake noise and take longer."),
            Item::Note(if cfg!(target_arch="wasm32") {"WebGPU Auto retains shadows, bloom and glass refraction. GI and SSAO are native-only."} else {"Lighting is baked during generation. Apply to see changes."}.into()),
        ]); items },
        Page::People=>vec![section("people.population", "Population", "Body shape, skin, hair and clothing are seeded with the room."),num("/indoor_human_density","People density",0.,1.,0.01,"Mean attendance across rooms. Meeting, teaching and dining rooms can be empty or busy. At 100% every offered seat and standing place is tried.")],
        Page::View => super::view::controls(),
        Page::Advanced=>vec![
            section("advanced.capture", "Capture & export","Capture options are preserved in shared links; the viewer previews their effects."),
            num("/width","Capture width (px)",64.,2048.,16.,"Changes capture targets on Apply; does not resize the window."),
            num("/height","Capture height (px)",64.,2048.,16.,"Capture height is independent of the editor viewport."),
            field("/ssaa_factor","Capture supersampling (SSAA)","Auto uses 2× below 720p and up to 4× for fine blinds on small indoor captures. Larger images use native resolution. Apply to rebuild targets.",Kind::Choice(vec![("Auto · scene and resolution".into(),json!(0)),("Off · native resolution".into(),json!(1)),("2× · 4 RGB samples / pixel".into(),json!(2)),("3× · 9 RGB samples / pixel".into(),json!(3)),("4× · 16 RGB samples / pixel".into(),json!(4))])),
            num("/playback_steps","Capture timesteps",1.,64.,1.,"O-voxel requires one timestep."),
            num("/playback_step","Capture time increment",0.001,1.,0.001,"Normalized time between captures."),
            section("advanced.voxels", "O-voxel geometry", "Primary-room surface geometry for single-timestep captures."),
            choices("/ovoxel_mode","O-voxel",&[("Disabled","Disabled"),("CPU async","CpuAsync"),("GPU compute","GpuCompute")],"Primary-room geometry only; requires one timestep and no human or furnishing motion."),
            num("/ovoxel_resolution","Voxel resolution",16.,512.,16.,"Higher resolution increases compute and storage."),
            text("/ovoxel_max_output_voxels","Maximum output voxels","Integer buffer limit."),
            section("advanced.config", "Complete configuration","JSON editors expose the complete validated public policy, including arrays."),
            json_field("@config","Complete viewer configuration","Every public CLI/query setting. Edits are validated before Apply."),
            section("advanced.policies", "Detailed policies", "Complete typed policies, including arrays and custom trajectories."),
            json_field("/indoor_camera","Camera policy JSON","Includes overlap bands, handheld increments and capture duration."),
            json_field("/indoor_appearance","Appearance policy JSON","Material and illumination variation."),
            json_field("/indoor_clutter","Table clutter policy JSON","Per-table frequency and continuous amount distribution."),
            json_field("/indoor_motion","Furnishing motion policy JSON","Null disables articulated motion. Swept clearance is checked before the scene is ready."),
            json_field("/human_motion","Motion policy JSON","Null disables motion. Custom prompts and frame-indexed waypoints are supported."),
            section("advanced.evidence", "Qualification evidence","Read-only qualification. Imported evidence never changes the scene or starts generation."),
            Item::CapacityEvidence,
            json_field("@capacity_receipt","Import capacity receipt JSON","Paste a qualified receipt, or null to clear it. Relevant control edits mark it mismatched; receipts are kept out of shared URLs."),
        ],
    }
}
